import argparse
import json
import os
import sys
from contextlib import ExitStack, closing
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory, gettempdir

from qwen_lora.config import sampling_parameters
from .console import configure_logging, print_dialogue_samples

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config.dapo.json'


def training_options(config):
    options = dict(config['training'])
    options.pop('share_step_prefix', None)
    optimizer = config['optimizer']
    options.setdefault('num_generations', 12)
    options.update(steps_per_generation=None, generation_batch_size=None)
    options['warmup_steps'] = options.pop('warmup')
    options.update(sampling_parameters(config['rollout']))
    options['generation_kwargs'] = {'presence_penalty': options.pop('presence_penalty')}
    options.update(loss_type='dapo', optim='adamw_torch_fused', learning_rate=optimizer['lr'],
        adam_beta1=optimizer['betas'][0], adam_beta2=optimizer['betas'][1],
        adam_epsilon=optimizer['eps'], weight_decay=optimizer['weight_decay'],
        report_to='none', log_multimodal=False, remove_unused_columns=False, bf16=True,
        disable_tqdm=False, log_level='warning', log_level_replica='warning',
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': True},
        deepspeed={'bf16': {'enabled': 'auto'}, 'train_micro_batch_size_per_gpu': 'auto',
            'train_batch_size': 'auto', 'gradient_accumulation_steps': 'auto', 'gradient_clipping': 'auto',
            'zero_allow_untested_optimizer': True, 'communication_data_type': 'fp32',
            'zero_optimization': {'stage': 3, 'overlap_comm': True, 'contiguous_gradients': True,
                'reduce_bucket_size': 33554432, 'stage3_prefetch_bucket_size': 50_000_000,
                'stage3_param_persistence_threshold': 0, 'stage3_max_reuse_distance': 0,
                'stage3_gather_16bit_weights_on_model_save': True}})
    return options


def pin_sft(source, output):
    destination = output / 'sft'
    if not destination.exists():
        with TemporaryDirectory(dir=output) as staging:
            snapshot = Path(staging) / 'sft'
            copytree(source, snapshot, ignore=lambda path, names: set(names) - (
                {'adapter_model.safetensors', 'adapter_config.json', 'pissa'}
                if Path(path).name != 'pissa' else {'adapter_config.json'}))
            snapshot.rename(destination)
    return destination


def load_policy(base, source, device, seed):
    import torch
    from peft import LoraConfig, get_peft_model
    from peft.tuners.tuners_utils import check_target_module_exists
    from transformers import Qwen3_5ForConditionalGeneration
    from qwen_lora.checkpoints import load_pissa_trained_weights, pissa_svd_cache
    from qwen_lora.kernels import compile_lora_residual
    from .trainer import apply_dapo_liger, freeze_vision

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation='flash_attention_2', local_files_only=True)
    model.config.text_config.use_cache = False
    freeze_vision(model, device)
    apply_dapo_liger(model)
    adapter = LoraConfig.from_pretrained(source / 'pissa')
    adapter.inference_mode = False
    targets = {layer: name for name, layer in model.named_modules()
               if check_target_module_exists(adapter, name)}
    with torch.device(device), pissa_svd_cache(base, adapter, targets, seed):
        model = get_peft_model(model, adapter, autocast_adapter_dtype=False)
    load_pissa_trained_weights(model, source)
    compile_lora_residual(model, reuse_output=True)
    return model


def train(config, resume, stop_after=None):
    import swanlab
    import torch
    from deepspeed.runtime.zero import partitioned_param_coordinator
    from swanlab.sdk.internal.pkg import console
    from transformers import AutoProcessor, set_seed
    from transformers.trainer_utils import sort_checkpoints
    from trl.trainer import grpo_trainer
    from qwen_lora.runtime import configure_compile
    from .data import read_system_prompt, training_dataset
    from .reasoning import SLOT_TERMS
    from .rollout import RolloutBackend
    from .step_prefix import install_prefix_attention, install_prefix_layers
    from .trainer import DAPOConfig, DAPOStepTiming, DAPOSwanLabCallback, DAPOTrainer, install_hygon_kernels

    # Both libraries print directly to the terminal outside Python logging.
    console.info = lambda *args, **kwargs: None
    grpo_trainer.print_prompt_completions_sample = print_dialogue_samples
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    args = DAPOConfig(**training_options(config))
    set_seed(args.seed)
    output = Path(args.output_dir)
    if resume == 'latest':
        candidates = reversed(sort_checkpoints(str(output))) if output.is_dir() else ()
        resume = next((path for path in candidates if (Path(path) / 'trainer_state.json').is_file()
                       and (Path(path) / 'latest').is_file()), None)
        if resume is None:
            sys.exit(f'未在 {output} 找到可续训的检查点。')
    source = Path(config['model']['adapter_path'])
    if resume and (Path(resume).resolve().parent / 'sft').is_dir():
        source = Path(resume).resolve().parent / 'sft'
    with args.main_process_first():
        if args.process_index == 0:
            if config['monitoring'].get('mode') == 'online':
                swanlab.login(timeout=30)
            output.mkdir(parents=True, exist_ok=True)
            pin_sft(source, output)
            (output / 'config.dapo.json').write_text(json.dumps(config, ensure_ascii=False, indent=2))
    source = output / 'sft'

    install_hygon_kernels()
    configure_compile()
    data = config['data']
    if data.get('slot_terms_file'):
        SLOT_TERMS.update(json.loads(Path(data['slot_terms_file']).read_text(encoding='utf-8')))
    system = read_system_prompt(data['system_prompt_file'])
    with args.main_process_first():
        dataset = training_dataset(data['train_file'], system,
                                   thinking=data['chat_template_kwargs']['enable_thinking'])
    base = config['model']['path']
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    for templater in (processor, processor.tokenizer):
        templater.chat_template = templater.chat_template.replace("{{- '<think>\\n' }}", '')
    processor.tokenizer.padding_side = 'left'
    model = load_policy(base, source, args.device, args.seed)
    install_prefix_attention()
    install_prefix_layers(model.get_base_model().model.language_model)
    enable_checkpoints = model.gradient_checkpointing_enable

    def checkpoint_activations(*values, **options):
        options['offload'] = False
        return enable_checkpoints(*values, **options)

    model.gradient_checkpointing_enable = checkpoint_activations
    swanlab.merge_settings({'probe': {'monitor': False}})
    callbacks = []
    if config['monitoring']['mode'] != 'disabled':
        callbacks.append(DAPOSwanLabCallback(**config['monitoring'], log_dir=str(output / 'swanlab')))
    trainer = DAPOTrainer(model=model, args=args, train_dataset=dataset, processing_class=processor,
                          backend=RolloutBackend(config), callbacks=callbacks, system_prompt=system)
    trainer.add_callback(DAPOStepTiming(trainer, stop_after))
    frozen_linear = {module.weight.ds_id for module in model.modules()
                     if isinstance(module, torch.nn.Linear) and not module.weight.requires_grad
                     and hasattr(module.weight, 'ds_id')}
    retain = partitioned_param_coordinator.update_recompute_parameters

    def retain_recomputed_parameter(owner, parameter):
        # DeepSpeed's linear backward gathers frozen shards on demand.
        if parameter.ds_id not in frozen_linear:
            retain(owner, parameter)

    with closing(trainer), ExitStack() as restore:
        restore.callback(setattr, partitioned_param_coordinator, 'update_recompute_parameters', retain)
        partitioned_param_coordinator.update_recompute_parameters = retain_recomputed_parameter
        optimizer_cls, optimizer_kwargs = trainer.get_optimizer_cls_and_kwargs(args, model)
        optimizer_kwargs['amsgrad'] = config['optimizer']['amsgrad']
        trainer.optimizer_cls_and_kwargs = optimizer_cls, optimizer_kwargs
        trainer.train(resume_from_checkpoint=resume)
        trainer.backend.window.close()
        trainer.export_adapter(output / 'adapter', source)
        trainer.save_state()


def main():
    configure_logging()
    parser = argparse.ArgumentParser(description='Shared-weight DAPO training')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--resume', nargs='?', const='latest')
    parser.add_argument('--stop-after-steps', type=int)
    cli = parser.parse_args()
    config = json.loads(cli.config.read_text())
    cache = Path(__file__).resolve().parents[1] / '.cache'
    os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', str(cache / 'torchinductor'))
    os.environ.setdefault('TORCHINDUCTOR_FX_GRAPH_CACHE', '1')
    os.environ.setdefault('TRITON_CACHE_DIR', str(Path(config['training']['output_dir']).resolve() / 'triton_cache'))
    os.environ.setdefault('TRITON_CACHE_MANAGER', 'rl.kernel_cache:DAPOFileCache')
    os.environ.setdefault('TRITON_CACHE_AUTOTUNING', '1')
    launcher_cache = Path(gettempdir()) / f'nuosu-dapo-{os.getuid()}' / 'launchers'
    os.environ.setdefault('NUOSU_TRITON_LAUNCHER_CACHE', str(launcher_cache))
    if 'LOCAL_RANK' not in os.environ:
        from .memory_gate import launch
        from qwen_lora.runtime import torchrun_command

        env = dict(os.environ, TRITON_HIP_LLD_PATH='/opt/dtk/llvm/bin/ld.lld',
                   HSA_FORCE_FINE_GRAIN_PCIE='1', PATH='/opt/hyhal/bin' + os.pathsep + os.environ['PATH'])
        return launch(torchrun_command('--module', 'rl.train', *sys.argv[1:]), env)
    train(config, cli.resume, cli.stop_after_steps)


if __name__ == '__main__':
    sys.exit(main())
