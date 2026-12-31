"""Save ZeRO recovery state and export weights for inference."""
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import fcntl
import hashlib
import json
import os
import shutil

import torch
import torch.distributed as dist
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
from peft import get_peft_model_state_dict
from peft.tuners.lora.layer import Linear, LoraLayer, transpose
from peft.utils.integrations import gather_params_ctx
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.collective_utils import broadcast
from transformers.trainer_utils import get_last_checkpoint, rotate_checkpoints

from .config import write_json


def resolve_checkpoint(path):
    if path is not None:
        root = Path(path).resolve()
        return get_last_checkpoint(root) or str(root)


def load_state(checkpoint):
    shard = next((Path(checkpoint) / 'global_step').glob('*model_states.pt'))
    return torch.load(shard, map_location='cpu', weights_only=False)


@contextmanager
def pissa_svd_cache(model_path, adapter, targets, seed):
    source = Path(model_path)
    root = source.with_name(f'{source.name}-pissa')
    shards = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
              for p in sorted(source.glob('model*.safetensors'))]
    recipe = {key: getattr(adapter, key) for key in (
        'init_lora_weights', 'r', 'lora_alpha', 'rank_pattern', 'alpha_pattern',
        'use_rslora', 'fan_in_fan_out')}
    if adapter.init_lora_weights != 'pissa':
        recipe['seed'] = seed
    identity = json.dumps([shards, sorted(targets.values()), recipe], sort_keys=True).encode()
    cache = root / f'svd-fp32-{hashlib.sha256(identity).hexdigest()[:16]}.safetensors'
    distributed = dist.is_initialized()
    cached = broadcast(cache.is_file, pg=dist.group.WORLD) if distributed else cache.is_file()
    writer = not distributed or dist.get_rank() == 0
    factors = {}
    native_pissa_init = LoraLayer.pissa_init
    with ExitStack() as resources:
        saved = resources.enter_context(safe_open(cache, framework='pt')) if cached else None

        @torch.no_grad()
        def initialize(layer, name, method):
            base = layer.get_base_layer()
            prefix = targets[base]
            a_key, b_key = f'{prefix}.lora_A', f'{prefix}.lora_B'
            if saved is None:
                native_pissa_init(layer, name, method)
                if writer:
                    factors[a_key] = layer.lora_A[name].weight.detach().to('cpu', torch.float32, copy=True)
                    factors[b_key] = layer.lora_B[name].weight.detach().to('cpu', torch.float32, copy=True)
                return
            weight = base.weight
            a = saved.get_tensor(a_key).to(weight.device, copy=True)
            b = saved.get_tensor(b_key).to(weight.device, copy=True)
            layer.lora_A[name].weight.data = a
            layer.lora_B[name].weight.data = b
            # Match PEFT's FP32 subtraction before casting back to the base dtype.
            residual = transpose(weight.float(), layer.fan_in_fan_out) - layer.scaling[name] * b @ a
            weight.data = transpose(residual.to(weight.dtype), layer.fan_in_fan_out)

        LoraLayer.pissa_init = initialize
        resources.callback(setattr, LoraLayer, 'pissa_init', native_pissa_init)
        yield cached

    if writer and not cached:
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as directory:
            temporary = Path(directory) / cache.name
            save_file(factors, temporary, metadata={'format': 'pt'})
            temporary.replace(cache)


@torch.no_grad()
def keep_pissa_initial_weights(model, checkpoint):
    # Earlier checkpoints store the original factors in the second half of the exported adapter.
    if checkpoint and model.peft_config['default'].init_lora_weights is True:
        with safe_open(Path(checkpoint) / 'adapter_model.safetensors', framework='pt') as saved:
            for name, layer in model.named_modules():
                if isinstance(layer, Linear):
                    a, b = layer.lora_A['default'].weight, layer.lora_B['default'].weight
                    a.copy_(saved.get_slice(f'{name}.lora_A.weight')[a.size(0):])
                    b.copy_(-saved.get_slice(f'{name}.lora_B.weight')[:, b.size(1):])
                    weight = layer.get_base_layer().weight
                    with gather_params_ctx(weight):
                        weight.copy_(weight.float().addmm(b.to(weight.device, torch.float32),
                            a.to(weight.device, torch.float32), alpha=-layer.scaling['default']))
    if int(os.environ.get('RANK', 0)) == 0:
        model.pissa_initial_weights = {name: p.detach().to('cpu', copy=True)
                                       for name, p in model.base_model.named_parameters() if p.requires_grad}


@torch.no_grad()
def load_pissa_trained_weights(model, checkpoint):
    # The converted LoRA stores the trained factors first, then the initial factors.
    with safe_open(Path(checkpoint) / 'adapter_model.safetensors', framework='pt') as saved:
        for name, layer in model.named_modules():
            if isinstance(layer, Linear):
                a, b = layer.lora_A['default'].weight, layer.lora_B['default'].weight
                a.copy_(saved.get_slice(f'{name}.lora_A.weight')[:a.size(0)])
                b.copy_(saved.get_slice(f'{name}.lora_B.weight')[:, :b.size(1)])


def _save_adapter(path, model, state):
    config = model.peft_config['default']
    weights = get_peft_model_state_dict(model, state_dict=state, save_embedding_layers=False)
    weights = {name: tensor.contiguous().bfloat16() for name, tensor in weights.items()}
    if hasattr(model, 'pissa_initial_weights'):
        config.save_pretrained(path / 'pissa')
        weights = model.base_model.subtract_mutated_init(weights, 'default', {'state_dict': model.pissa_initial_weights})
        config = replace(config, init_lora_weights=True, r=2 * config.r, lora_alpha=2 * config.lora_alpha,
            rank_pattern={k: 2 * v for k, v in config.rank_pattern.items()},
            alpha_pattern={k: 2 * v for k, v in config.alpha_pattern.items()})
    replace(config, inference_mode=True, base_model_name_or_path=model.get_base_model().name_or_path).save_pretrained(path)
    save_file(weights, path / 'adapter_model.safetensors', metadata={'format': 'pt'})


def save_vocab_adapter(path, trainer, state):
    cfg = trainer.project_config
    path.mkdir()
    _save_adapter(path, trainer.model_wrapped.module, state)
    if cfg.vocab.added_tokens:
        # PEFT serializes the projections. Keep the two untied tables separately.
        rows = {name.split('.')[-2]: tensor.contiguous().bfloat16()
                for name, tensor in state.items() if name.endswith('.vocab_rows')}
        save_file(rows, path / 'vocab_rows.safetensors', metadata={'start_id': str(cfg.vocab.start_id)})
    trainer.processing_class.save_pretrained(path)


@torch.no_grad()
def load_vocab_rows(model, checkpoint):
    # Restore both tables before SFT clones trainable rows or vLLM binds ZeRO shards.
    with safe_open(Path(checkpoint) / 'vocab_rows.safetensors', framework='pt') as saved:
        start = int(saved.metadata()['start_id'])
        for key, layer in [('embed_tokens', model.get_input_embeddings()), ('lm_head', model.get_output_embeddings())]:
            rows = saved.get_tensor(key)
            with gather_params_ctx(layer.weight):
                layer.weight[start:start + len(rows)].copy_(rows)


def _gather_partition(parameter, shard):
    local = shard.to(parameter.ds_tensor.device).flatten()
    flat = local.new_empty(local.numel() * dist.get_world_size())
    dist.all_gather_into_tensor(flat, local)
    if dist.get_rank() == 0:
        return flat[:parameter.ds_numel].view(parameter.ds_shape).cpu()


def _save_full(path, model, state, source, *, sharded=False):
    from .runtime import local_model_path
    from .vision import _safetensor_header
    source = Path(local_model_path(source))
    parameters = dict(model.named_parameters(remove_duplicate=False))
    writer = not sharded or dist.get_rank() == 0
    if writer:
        path.mkdir(exist_ok=True)
        for file in source.iterdir():
            if file.suffix in ('.json', '.jinja', '.model', '.tiktoken') or file.name in ('vocab.txt', 'merges.txt'):
                shutil.copyfile(file, path / file.name)
    for shard in sorted(source.glob('model*.safetensors')):
        # Vision caches use the original tensor offsets as part of their identity.
        header, offset = _safetensor_header(shard)
        target = path / shard.name
        with target.open('wb') if writer else nullcontext() as stream, safe_open(shard, framework='pt') as original:
            if writer:
                with shard.open('rb') as file:
                    stream.write(file.read(offset))
            for name in sorted(original.keys(), key=lambda key: header[key]['data_offsets'][0]):
                if name not in parameters:
                    if writer:
                        tensor = original.get_tensor(name)
                elif sharded:
                    tensor = _gather_partition(parameters[name], state[name])
                else:
                    tensor = state[name].contiguous().to(parameters[name].dtype)
                if writer:
                    tensor = tensor.to(original.get_tensor(name).dtype)
                    stream.write(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
            if writer:
                stream.flush()
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _export_shards(trainer, path, shards):
    cfg, model = trainer.project_config, trainer.model_wrapped.module
    if cfg.finetuning_type == 'full':
        _save_full(path, model, shards, cfg.model.path, sharded=True)
        return
    state = {name: _gather_partition(p, shards[name])
             for name, p in model.named_parameters() if p.requires_grad}
    if dist.get_rank() == 0:
        save_vocab_adapter(path, trainer, state)


def _save_best(trainer, path, root):
    cfg = trainer.project_config
    best = path / 'best'
    if trainer.best_weights is None:
        # Carry the same selection across rotation without copying the model.
        if dist.get_rank() == 0:
            shutil.copytree(root / 'best', best, copy_function=os.link)
        return
    _export_shards(trainer, best, trainer.best_weights)
    if dist.get_rank() == 0:
        write_json(best / 'trainer_state.json', dict(global_step=trainer.state.best_global_step,
            best_metric=trainer.state.best_metric, metric='train/PPL' if cfg.stage == 'pt' else 'test/chrF'))
        if cfg.stage == 'sft':
            write_json(best / 'result.json', dict(trainer.best_result, checkpoint=str(root / 'best')))
            trainer.best_result = None
    trainer.best_weights = None


def _publish(path, root, limit, *, ablation=False):
    with (root / '.cpt-publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path.rename(root / path.name)
        latest = Path(get_last_checkpoint(root))
        pointer = path.parent / 'latest-checkpoint'
        pointer.symlink_to(latest.name)
        for item in latest.iterdir():
            if ablation and item.name not in ('best', 'trainer_state.json', 'cpt-state.json'):
                continue
            link = root / item.name
            if not link.is_symlink():
                if link.exists():
                    legacy = root / 'legacy-checkpoint-flat'
                    legacy.mkdir(exist_ok=True)
                    link.rename(legacy / item.name)
                link.symlink_to(Path(pointer.name) / item.name)
        pointer.replace(root / pointer.name)
        rotate_checkpoints(str(root), save_total_limit=limit)


def save_checkpoint(trainer):
    cfg, engine = trainer.project_config, trainer.model_wrapped
    root = Path(trainer.args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        temp = broadcast(lambda: stack.enter_context(TemporaryDirectory(dir=root)), pg=dist.group.WORLD)
        path = Path(temp) / f'checkpoint-{trainer.state.global_step}'
        # Publish the last selection and training history without a fresh ZeRO snapshot.
        if cfg.ablation and trainer.state.global_step == trainer.state.max_steps:
            path.mkdir(exist_ok=True)
        else:
            engine.save_checkpoint(str(path), tag='global_step', save_latest=False, exclude_frozen_parameters=True,
                client_state={'scheduler': trainer.lr_scheduler.state_dict(), 'stage': cfg.stage,
                              'finetuning_type': cfg.finetuning_type, 'evaluation_sampling': cfg.evaluation.sampling})
            trainer._save_rng_state(str(path))
            trainer.accelerator.wait_for_everyone()
        if cfg.ablation and trainer.state.best_metric is not None:
            _save_best(trainer, path, root)

        def export():
            if cfg.ablation:
                if cfg.stage == 'pt':
                    write_json(path / 'cpt-state.json', trainer.cpt_recipe)
                trainer.state.save_to_json(str(path / 'trainer_state.json'))
                return _publish(path, root, 1, ablation=True)
            state = get_fp32_state_dict_from_zero_checkpoint(str(path), tag='global_step',
                exclude_frozen_parameters=True, lazy_mode=True)
            if cfg.finetuning_type == 'full':
                _save_full(path, engine.module, state, cfg.model.path)
            else:
                _save_adapter(path, engine.module, state)
                (path / 'adapter.safetensor').symlink_to('adapter_model.safetensors')
            if cfg.stage == 'pt':
                write_json(path / 'cpt-state.json', trainer.cpt_recipe)
            else:
                write_json(path / 'evaluation.json', trainer.generation_result)
            trainer.state.save_to_json(str(path / 'trainer_state.json'))
            _publish(path, root, cfg.checkpointing.save_total_limit if cfg.stage == 'pt' else 1)

        broadcast(export, pg=dist.group.WORLD)
