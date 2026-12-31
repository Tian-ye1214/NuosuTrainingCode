"""Continued pretraining and SFT with fixed examples or token budgets."""
from collections import defaultdict
from functools import lru_cache, partial
from contextlib import ExitStack, closing, contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from weakref import ref
import json
import logging
import os
import sys
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.trainer_callback import ProgressCallback

from .datasets import (training_records, load_alpaca, PretrainingDataset, cached_dataset,
                       encoded_length, generation_prompt, generation_samples, load_image_features)
from .batching import (FixedBatchSampler, BalancedCPTSampler, TokenBudgetSampler,
                       PackedCollator, ScheduledDataset)
from .runtime import (deepspeed_config, apply_numa_affinity, generation_options,
                      configure_allocator, configure_compile, preserve_frozen_parameters)
from .metrics import (MetricAccumulator, ActivationObserver, worker_reporter,
                      gradient_distribution, generation_scores)
from .checkpoints import resolve_checkpoint, save_checkpoint, load_state
from .config import write_json
from .vision import load_processor


def prepare_model_inputs(inputs, config=None):
    values = dict(inputs)
    stats = values.pop('_batch_stats')
    mask = values.pop('_activation_mask')
    features = values.pop('_vision_features', None)
    if getattr(config, 'model_type', None) == 'qwen3_vl':
        # FlashAttention receives the packed sequence boundaries directly.
        values.pop('attention_mask')
        if features is not None:
            from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures
            pooled, *levels = features.split(config.text_config.hidden_size, dim=-1)
            values['mm_encoder_outputs'] = {'image': BaseModelOutputWithDeepstackFeatures(
                pooler_output=(pooled,), deepstack_features=[(level,) for level in levels])}
    elif features is not None:
        values['mm_encoder_outputs'] = {'image': BaseModelOutputWithPooling(pooler_output=(features,))}
    return values, stats, mask


class StepObserver(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self.progress = None
        self.stream = None

    def on_train_begin(self, args, state, control, **kwargs):
        trainer = self.trainer
        state.compute_steps(args, state.max_steps)
        monitoring = trainer.project_config.monitoring
        if monitoring.tracks('train/activation_norm') and monitoring.activation_layers:
            trainer.observer = ActivationObserver(trainer.model, monitoring.activation_layers)
        if trainer.reset_evaluation_best:
            state.best_metric = state.best_global_step = state.best_model_checkpoint = None
        if trainer.is_world_process_zero() and not trainer.project_config.ablation:
            if 'NUOSU_PROGRESS_LOG' in os.environ:
                self.stream = open(os.environ['NUOSU_PROGRESS_LOG'], 'a', buffering=1)
            self.progress = tqdm(total=state.max_steps, initial=state.global_step, desc='Training',
                                 file=self.stream or sys.stderr, dynamic_ncols=True)
        with torch.random.fork_rng(devices=[args.device]):
            trainer.warmup()
        if trainer.project_config.ablation:
            trainer.progress_start = state.global_step, time.perf_counter()
        if self.progress is not None:
            self.progress.unpause()

    def on_step_begin(self, args, state, control, optimizer, **kwargs):
        self.trainer.lr_used = float(optimizer.param_groups[0]['lr'])
        self.trainer.step_started_at = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        cfg = self.trainer.project_config
        if cfg.stage == 'sft' and cfg.evaluation.eval_count:
            # Cross one of N equal fractions of the full run, including the final step.
            step, total, count = state.global_step, state.max_steps, cfg.evaluation.eval_count
            control.should_evaluate = step * count // total > (step - 1) * count // total
        if self.progress is not None:
            self.progress.update(state.global_step - self.progress.n)

    def on_train_end(self, args, state, control, **kwargs):
        if self.progress is not None:
            self.progress.close()
        if self.stream is not None:
            self.stream.close()


class PipelineWeightLayout:
    """Materialize each rollout stage or replica from the live ZeRO shards."""

    def __init__(self, tp, rank, tp_group, parameters):
        self.tp, self.rank, self.tp_group = tp, rank, tp_group
        self.parameters = {p.ds_id: p for p in parameters if hasattr(p, 'ds_id')}
        self.stage = {}
        self.binding = []

    def partition(self, source):
        if source.ds_id not in self.stage:
            size = (source.ds_numel + self.tp - 1) // self.tp
            tensor = source.ds_tensor.new_empty(size)
            self.stage[source.ds_id] = SimpleNamespace(
                ds_tensor=tensor, ds_shape=source.ds_shape, ds_numel=source.ds_numel,
                allocation_bytes=tensor.nbytes, full_weight=None)
            self.binding.append(self.stage[source.ds_id])
        return self.stage[source.ds_id]

    def defer_allocations(self):
        # Each vLLM module now owns views with their final shape and strides.
        # Allocate their backing bytes as the matching ZeRO shards are consumed.
        for param in self.binding:
            param.ds_tensor.untyped_storage().resize_(0)
            if param.full_weight is not None:
                param.full_weight.untyped_storage().resize_(0)
        self.binding.clear()

    def pack(self, parameters, *, replicated=False):
        sizes = [param.ds_numel if replicated else param.ds_tensor.numel() for param in parameters]
        buffer = parameters[0].ds_tensor.new_empty(sum(sizes))
        for param, view in zip(parameters, buffer.split(sizes)):
            if replicated:
                param.full_weight = view.view(param.ds_shape)
            else:
                param.ds_tensor = view
            param.allocation_bytes = buffer.nbytes
        return buffer

    def bind(self):
        # Only standalone frozen shards may give their allocation back to the allocator.
        free = {k for k, p in self.parameters.items() if not p.requires_grad
                and p.ds_tensor.untyped_storage().nbytes() == p.ds_tensor.nbytes}
        placements = [None] * dist.get_world_size()
        dist.all_gather_object(placements, ({k: v.full_weight is not None for k, v in self.stage.items()}, free))
        self.released = set.intersection(*(keys for _, keys in placements))
        self.routes = {}
        last_use = {}
        # Large vocab matrices go first, while the allocator has the largest free blocks.
        for key, p in sorted(self.parameters.items(), key=lambda pair: -pair[1].ds_numel):
            ranks = [i for i, (layout, _) in enumerate(placements) if key in layout]
            if not ranks:
                continue
            full = placements[ranks[0]][0][key]
            width = p.ds_numel if full else (p.ds_numel + self.tp - 1) // self.tp
            self.routes[key] = [(i, 0 if full else i % self.tp * width, width) for i in ranks]
            if key in self.stage:
                stage = self.stage[key]
                stage.restore_shard = key in self.released and self.rank // self.tp == ranks[0] // self.tp
                last_use.setdefault(stage.ds_tensor.untyped_storage(), None)
                target = stage.full_weight if full else stage.ds_tensor
                storage = target.untyped_storage()
                last_use.setdefault(storage, None)
                if stage.restore_shard:
                    last_use[storage] = key
        self.release_at = {}
        for storage, key in last_use.items():
            self.release_at.setdefault(key, []).append(storage)

    def exchange(self, key, entering):
        # Intersect each ZeRO interval with the receiving TP intervals. RCCL writes
        # directly into their final storage, including when a PP stage owns no rows.
        param = self.parameters[key]
        zero = param.ds_tensor
        stage = self.stage.get(key)
        if stage is not None:
            target = stage.full_weight if stage.full_weight is not None else stage.ds_tensor
            target = target.view(-1)
        routes = self.routes[key]
        if not entering:
            routes = routes[:1 if routes[0][2] == param.ds_numel else self.tp]
        ops = []
        chunk = (256 << 20) // zero.element_size()
        for dst, start, width in routes:
            stop = min(start + width, param.ds_numel)
            for src in range(start // zero.numel(), (stop + zero.numel() - 1) // zero.numel()):
                if self.rank not in (src, dst):
                    continue
                base = src * zero.numel()
                end = min(stop, base + zero.numel())
                for offset in range(max(start, base), end, chunk):
                    size = min(chunk, end - offset)
                    if self.rank == src:
                        a = zero.narrow(0, offset - base, size)
                    if self.rank == dst:
                        b = target.narrow(0, offset - start, size)
                    if src == dst:
                        if entering:
                            b.copy_(a)
                        else:
                            a.copy_(b)
                    elif self.rank == src:
                        ops.append(dist.P2POp(dist.isend if entering else dist.irecv, a, dst))
                    else:
                        ops.append(dist.P2POp(dist.irecv if entering else dist.isend, b, src))
        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()

    def enter(self):
        for key in self.routes:
            if key in self.stage:
                stage = self.stage[key]
                target = stage.full_weight if stage.full_weight is not None else stage.ds_tensor
                target.untyped_storage().resize_(stage.allocation_bytes)
                if stage.full_weight is None:
                    valid = stage.ds_numel - self.rank % self.tp * stage.ds_tensor.numel()
                    if valid < stage.ds_tensor.numel():
                        stage.ds_tensor[max(0, valid):].zero_()
            self.exchange(key, True)
            if key in self.released:
                self.parameters[key].ds_tensor.untyped_storage().resize_(0)

    def exit(self, undo_tp_transforms):
        for storage in self.release_at.get(None, ()):
            storage.resize_(0)
        undo_tp_transforms()
        for key in self.routes:
            if key in self.released:
                target = self.parameters[key].ds_tensor
                target.untyped_storage().resize_(target.nbytes)
                valid = self.parameters[key].ds_numel - self.rank * target.numel()
                if valid < target.numel():
                    target[max(0, valid):].zero_()
                self.exchange(key, False)
                for storage in self.release_at.get(key, ()):
                    storage.resize_(0)


class SharedWeights:
    def __init__(self, model, release_fused_storage=False, pipeline_size=1, data_parallel_size=1,
                 reuse_inference_parameters=False, cache_lora_factors=False, cache_vectors=False):
        self.release_fused_storage = release_fused_storage
        self.model = model.get_base_model() if hasattr(model, 'get_base_model') else model
        self.vocab_layers = [layer for layer in self.model.modules() if hasattr(layer, 'vocab_rows')]
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.group, self.pipeline = None, None
        self.data_parallel_size = data_parallel_size
        self.cache_lora_factors = cache_lora_factors or reuse_inference_parameters or data_parallel_size > 1
        self.cache_vectors = cache_vectors or reuse_inference_parameters
        self.repartition = pipeline_size > 1 or data_parallel_size > 1
        self.fused_copies, self.phase_vectors = [], []
        self.transforms, self.active = [], False

    def gather(self, tensor):
        if self.world == 1:
            return tensor.flatten()
        output = torch.empty(tensor.numel() * self.world, device=tensor.device, dtype=tensor.dtype)
        dist.all_gather_into_tensor(output, tensor.contiguous().flatten(), group=self.group)
        return output

    def groups(self, name, parameter):
        if name.endswith(('in_proj_qkv', 'conv1d')):
            text = self.model.config.text_config
            key = text.linear_num_key_heads * text.linear_key_head_dim
            return [key, key, text.linear_num_value_heads * text.linear_value_head_dim]
        return [parameter.ds_shape[0]]

    def kv_replicas(self, name):
        if name.rsplit('.', 1)[-1] in ('k_proj', 'v_proj'):
            return max(1, self.world // self.model.config.text_config.num_key_value_heads)
        return 1

    def inference_storage(self, parameters, replicas):
        shards = [p.ds_tensor for p in parameters]
        if len(shards) == 1 and replicas[0] == 1:
            return shards[0]
        size = sum(shard.numel() * copies for shard, copies in zip(shards, replicas))
        if all(n == 1 for n in replicas) and all(
            a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
            and a.storage_offset() + a.numel() == b.storage_offset()
            for a, b in zip(shards, shards[1:])
        ):
            return shards[0].as_strided((size,), (1,))
        if self.pipeline is not None and len(shards) > 1 and all(n == 1 for n in replicas):
            return self.pipeline.pack(parameters)
        if all(n == 1 for n in replicas) and all(not p.requires_grad for p in parameters):
            # Repack just one projection group. Keep ZeRO's tensor metadata and
            # never move a trainable optimizer view.
            buffer = torch.cat(shards)
            for shard, view in zip(shards, buffer.split([s.numel() for s in shards])):
                shard.data = view
            return buffer
        buffer = shards[0].new_empty((size,))
        self.fused_copies.append((buffer, parameters, replicas))
        return buffer

    def replicated_parameter(self, parameter):
        if self.pipeline is not None:
            # Route the distributed slices into a single replicated destination.
            if parameter.full_weight is None:
                parameter.full_weight = parameter.ds_tensor.new_empty(parameter.ds_shape)
                parameter.allocation_bytes = parameter.full_weight.nbytes
            return parameter.full_weight
        buffer = self.inference_storage([parameter], [self.world])
        return buffer[:parameter.ds_numel].view(parameter.ds_shape)

    def transform_shards(self, inference):
        for parameter, groups, axis in self.transforms:
            if not inference and self.pipeline is not None and (
                    not parameter.restore_shard or parameter.full_weight is not None):
                continue
            shard, shape = parameter.ds_tensor, tuple(parameter.ds_shape)
            if self.world == 1:
                continue
            if axis == 1:
                # Transpose the row/column partition with one local-shard workspace.
                rows, cols = shape[0] // self.world, shape[1] // self.world
                if shape[0] % self.world:
                    # Narrow adapter ranks need not be multiples of the TP size.
                    full = self.gather(shard)
                    if inference:
                        shard.view(-1, cols).copy_(full.view(shape).chunk(self.world, dim=1)[self.rank])
                    else:
                        restored = full.view(self.world, -1, cols).transpose(0, 1).reshape(-1)
                        shard.copy_(restored.chunk(self.world)[self.rank])
                    continue
                if inference:
                    source = shard.view(rows, self.world, cols).transpose(0, 1).contiguous()
                    dist.all_to_all_single(shard, source.view(-1), group=self.group)
                else:
                    source = torch.empty_like(shard)
                    dist.all_to_all_single(source, shard, group=self.group)
                    shard.view(rows, self.world, cols).copy_(source.view(self.world, rows, cols).transpose(0, 1))
                del source
                continue
            # Only the narrow GDN groups have multiple non-contiguous row ranges.
            values = self.gather(shard)
            if inference:
                parts = values.view(shape).split(groups)
                torch.cat([part.chunk(self.world)[self.rank] for part in parts], out=shard.view(-1, *shape[1:]))
            else:
                parts = values.view(self.world, shape[0] // self.world, *shape[1:])
                full = torch.cat([part.reshape(-1, *shape[1:]) for part in
                    parts.split([size // self.world for size in groups], dim=1)])
                shard.copy_(full.flatten().chunk(self.world)[self.rank])

    def sync_vectors(self):
        buckets = defaultdict(list)
        for vector, parameter in self.phase_vectors:
            shard = parameter.ds_tensor
            if self.world == 1 or vector.shape != parameter.ds_shape:
                vector.copy_(shard[:vector.numel()])
            else:
                buckets[shard.dtype].append((vector, shard))
        for bucket in buckets.values():
            local = torch.cat([shard for _, shard in bucket])
            gathered = self.gather(local).view(self.world, -1)
            widths = [shard.numel() for _, shard in bucket]
            for (vector, _), columns in zip(bucket, gathered.split(widths, dim=1)):
                vector.copy_(columns.flatten()[:vector.numel()])

    def sync_vocab_rows(self):
        # LoRA trains separate row parameters. Overlay just their IDs before ZeRO -> TP.
        for layer in self.vocab_layers:
            shard = layer.weight.ds_tensor
            local = layer.vocab_rows.ds_tensor
            rows = local.new_empty(local.numel() * dist.get_world_size())
            dist.all_gather_into_tensor(rows, local.contiguous())
            start = layer.vocab_start * layer.weight.ds_shape[1] - dist.get_rank() * shard.numel()
            left = max(0, start)
            right = min(shard.numel(), start + layer.vocab_rows.ds_numel)
            if left < right:
                shard[left:right].copy_(rows[left - start:right - start])

    @torch.no_grad()
    def switch(self, inference):
        if self.active == inference:
            return
        if inference:
            self.sync_vocab_rows()
            if self.pipeline is not None:
                self.pipeline.enter()
            self.transform_shards(True)
            self.sync_vectors()
            for buffer, parameters, replicas in self.fused_copies:
                if self.release_fused_storage:
                    buffer.untyped_storage().resize_(buffer.numel() * buffer.element_size())
                parts = []
                for p, copies in zip(parameters, replicas):
                    shard = p.ds_tensor
                    if copies > 1:
                        # Adjacent TP ranks share one KV head when there are fewer heads than ranks.
                        width = shard.numel() * copies
                        start = (self.rank // copies) * width
                        shard = self.gather(shard).narrow(0, start, width)
                    parts.append(shard)
                torch.cat(parts, out=buffer)
        else:
            if self.release_fused_storage:
                # These scratch buffers have their own storage, separate from the source shards.
                for buffer, _, _ in self.fused_copies:
                    buffer.untyped_storage().resize_(0)
            if self.pipeline is None:
                self.transform_shards(False)
            else:
                self.pipeline.exit(lambda: self.transform_shards(False))
        self.active = inference

    def lora_forward(self, native, sources, names, row):
        active = [(i, source, name) for i, (source, name) in enumerate(zip(sources, names))
                  if hasattr(source, 'lora_A')]
        widths = None
        if len(active) < len(sources):
            widths = [getattr(source, 'base_layer', source).weight.ds_shape[0] * self.kv_replicas(name) // self.world
                      for source, name in zip(sources, names)]
        partition = self.pipeline.partition if self.pipeline else lambda parameter: parameter
        weights = [(partition(s.lora_A['default'].weight), partition(s.lora_B['default'].weight), s.scaling['default'])
                   for _, s, _ in active]
        for (a, b, _), (_, source, name) in zip(weights, active):
            if row:
                self.transforms.append((a, [a.ds_shape[0]], 1))
            groups = self.groups(name, source.base_layer.weight)
            if len(groups) > 1:
                self.transforms.append((b, groups, 0))
        # Recover the replicated LoRA factors once per generation phase.
        cache_factors = self.cache_lora_factors and self.world > 1
        b_shards = [self.replicated_parameter(b) if row and cache_factors
                    else self.inference_storage([b], [self.kv_replicas(name)])
                    for (_, b, _), (_, _, name) in zip(weights, active)]
        ranks = {a.ds_shape[0] for a, _, _ in weights}
        # The batched all-gather needs equal, evenly partitioned LoRA ranks.
        projections = []
        if not row and self.world > 1 and (cache_factors or len(ranks) > 1 or weights[0][0].ds_shape[0] % self.world):
            # Share the existing replicated A storage for projections of equal rank.
            by_rank = defaultdict(list)
            for i, (a, _, _) in enumerate(weights):
                by_rank[a.ds_shape[0]].append(i)
            for rank, indices in by_rank.items():
                group = [weights[i][0] for i in indices]
                if self.pipeline:
                    buffer = self.pipeline.pack(group, replicated=True)
                else:
                    buffer = self.inference_storage(group, [self.world] * len(group))
                projections.append((indices, buffer.view(-1, group[0].ds_shape[1]), rank))
        def forward(x, *args, **kwargs):
            output, bias = native(x, *args, **kwargs)
            if self.world == 1:
                lows = [torch._C._nn.linear(x, a.ds_tensor.view(a.ds_shape)) for a, _, _ in weights]
            elif row:
                a = weights[0][0]
                matrix = a.ds_tensor.view(a.ds_shape[0], a.ds_shape[1] // self.world).t()
                partial = torch.mm(x.reshape(-1, x.shape[-1]), matrix, out_dtype=torch.float32) if x.dtype == torch.bfloat16 else torch.mm(x.reshape(-1, x.shape[-1]), matrix)
                dist.all_reduce(partial, group=self.group)
                lows = [partial.to(x.dtype).view(*x.shape[:-1], a.ds_shape[0])]
            elif projections:
                lows = [None] * len(weights)
                for indices, matrix, rank in projections:
                    for index, low in zip(indices, torch._C._nn.linear(x, matrix).split(rank, dim=-1)):
                        lows[index] = low
            else:
                local = torch.stack([torch._C._nn.linear(x, a.ds_tensor.view(a.ds_shape[0] // self.world,
                    a.ds_shape[1])).movedim(-1, 0) for a, _, _ in weights])
                lows = self.gather(local).view(self.world, *local.shape).transpose(0, 1).flatten(1, 2).movedim(1, -1)
            deltas = []
            for low, (_, b, scale), shard in zip(lows, weights, b_shards):
                delta = torch._C._nn.linear(low, shard.view(-1, b.ds_shape[1]))
                if row and self.world > 1 and not cache_factors:
                    delta = self.gather(delta.movedim(-1, 0).contiguous()).view(
                        b.ds_shape[0], *delta.shape[:-1]).movedim(0, -1)
                deltas.append(delta.mul_(scale))
            if widths is not None:
                parts = list(output.split(widths, dim=-1))
                for (index, _, _), delta in zip(active, deltas):
                    parts[index] = parts[index] + delta
                return torch.cat(parts, dim=-1), bias
            update = deltas[0] if len(deltas) == 1 else torch.cat(deltas, dim=-1)
            return output + update, bias
        return forward

    def temporary_forward(self, module, parameters):
        native, placeholders = module.forward, {name: module._parameters[name] for name, _, _, _ in parameters}
        def forward(*args, **kwargs):
            for name, source, shape, dtype in parameters:
                value = self.gather(source.ds_tensor)[:source.ds_numel] if tuple(source.ds_shape) == shape else source.ds_tensor
                module._parameters[name] = torch.nn.Parameter(value.view(shape).to(dtype), requires_grad=False)
            result = native(*args, **kwargs)
            module._parameters.update(placeholders)
            return result
        return forward

    @torch.no_grad()
    def bind(self, inference, max_length):
        from vllm.model_executor.layers.linear import RowParallelLinear, LinearBase
        from vllm_hcu.platforms import envs as henvs

        if self.repartition:
            from vllm.distributed.parallel_state import get_tp_group
            group = get_tp_group()
            self.pipeline = PipelineWeightLayout(group.world_size, dist.get_rank(), group.device_group,
                                                 self.model.parameters())
            self.rank, self.world, self.group = group.rank_in_group, group.world_size, group.device_group
        partition = self.pipeline.partition if self.pipeline else lambda parameter: parameter
        fused = {'qkv_proj': ['q_proj', 'k_proj', 'v_proj'], 'gate_up_proj': ['gate_proj', 'up_proj'],
                 'in_proj_qkvz': ['in_proj_qkv', 'in_proj_z'], 'in_proj_ba': ['in_proj_b', 'in_proj_a']}
        for name, module in inference.named_modules():
            if not name.startswith('language_model.'):
                continue
            original = name.replace('language_model.model.', 'model.language_model.', 1)
            if original == 'language_model.lm_head':
                original = 'lm_head'
            names = [original.rsplit('.', 1)[0] + '.' + item for item in fused[name.rsplit('.', 1)[-1]]] if name.rsplit('.', 1)[-1] in fused else [original]
            if not list(module.named_parameters(recurse=False)):
                continue
            sources = [self.model.get_submodule(item) for item in names]
            temporary = []
            for field, target in list(module.named_parameters(recurse=False)):
                parameters = [partition(getattr(getattr(source, 'base_layer', source), field)) for source in sources]
                if self.cache_vectors and len(parameters) == 1 and target.ndim == 1:
                    # Norms and GDN vectors may have a different dtype in vLLM.
                    vector = torch.empty_like(target, device=parameters[0].ds_tensor.device)
                    self.phase_vectors.append((vector, parameters[0]))
                    module._parameters[field] = torch.nn.Parameter(vector, requires_grad=False)
                    continue
                if (self.data_parallel_size > 1 and self.world > 1 and len(parameters) == 1 and target.ndim == 1
                        and target.shape == parameters[0].ds_shape and target.dtype == parameters[0].ds_tensor.dtype):
                    vector = self.replicated_parameter(parameters[0])
                    module._parameters[field] = torch.nn.Parameter(vector, requires_grad=False)
                    continue
                storage = self.inference_storage(parameters, [self.kv_replicas(n) for n in names])
                if storage.numel() != target.numel() or storage.dtype != target.dtype:
                    temporary.append((field, parameters[0], tuple(target.shape), target.dtype))
                    module._parameters[field] = torch.nn.Parameter(storage, requires_grad=False)
                    continue
                view = storage.view(tuple(reversed(target.shape))).transpose(0, target.ndim - 1) if (
                    isinstance(module, LinearBase) and henvs.VLLM_USE_NN) else storage.view(target.shape)
                module._parameters[field] = torch.nn.Parameter(view, requires_grad=False)
                for p, source_name in zip(parameters, names):
                    groups = self.groups(source_name, p) if len(p.ds_shape) > 1 else [p.ds_numel]
                    axis = int(isinstance(module, RowParallelLinear))
                    if axis or len(groups) > 1:
                        self.transforms.append((p, groups, axis))
            if temporary:
                module.forward = self.temporary_forward(module, temporary)
            if any(hasattr(source, 'lora_A') for source in sources):
                module.forward = self.lora_forward(module.forward, sources, names, isinstance(module, RowParallelLinear))
            if self.pipeline is not None:
                self.pipeline.defer_allocations()
        if self.pipeline is not None:
            self.pipeline.bind()
        # vLLM creates these buffers on meta when the frozen vision tower is skipped.
        if getattr(inference, 'deepstack_input_embeds', None):
            inference.deepstack_input_embeds = [
                torch.zeros_like(buffer, device='cuda') for buffer in inference.deepstack_input_embeds]
        tables = {}
        for module in inference.modules():
            if not hasattr(module, '_compute_cos_sin_cache'):
                continue
            # Images use compressed MRoPE positions within the expanded token count.
            with torch.device('cuda'):
                if getattr(module, 'scaling_factor', None) is not None:
                    module.cos_sin_cache = module._compute_cos_sin_cache().to(module.dtype)
                    continue
                key = (type(module), module.rotary_dim, module.base, module.dtype)
                if key not in tables:
                    freq = module._compute_inv_freq(module.base)
                    table = torch.empty(max_length, 2 * freq.numel(), dtype=module.dtype)
                    for start in range(0, max_length, 4096):
                        end = min(max_length, start + 4096)
                        angles = torch.outer(torch.arange(start, end, dtype=torch.float32), freq)
                        cos, sin = table[start:end].chunk(2, dim=-1)
                        cos.copy_(angles.cos())
                        sin.copy_(angles.sin())
                    tables[key] = table
                module.cos_sin_cache = tables[key]


def register_shared_loader(owner):
    from vllm.model_executor.model_loader import register_model_loader, BaseModelLoader
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.utils.torch_utils import set_default_torch_dtype

    owner_ref = ref(owner)

    @register_model_loader('training_shared')
    class Loader(BaseModelLoader):
        def download_model(self, model_config):
            pass

        def load_weights(self, model, model_config):
            pass

        def load_model(self, vllm_config, model_config, prefix=''):
            with set_default_torch_dtype(model_config.dtype), torch.device('meta'):
                model = initialize_model(vllm_config=vllm_config, model_config=model_config, prefix=prefix)
            weights = owner_ref()
            weights.bind(model, model_config.max_model_len)
            weights.switch(True)
            if weights.repartition:
                # HCU measures the change in free VRAM to size the KV cache.
                # Release the temporary ZeRO/TP packing buffers before that measurement.
                torch.cuda.empty_cache()
            return model.eval()


def pipeline_cache_configs(native, config, specs, memory):
    from vllm.distributed.parallel_state import get_world_group

    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, (specs[0], memory[0]), group=get_world_group().cpu_group)
    stage_specs, stage_memory = zip(*gathered)
    return [native(config, list(stage_specs), list(stage_memory))[dist.get_rank()]]


def resize_phase_kv_cache(core, specs, available_bytes):
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import (generate_scheduler_kv_cache_config, get_kv_cache_configs,
                                             resolve_kv_cache_block_sizes)
    config = core.vllm_config
    if config.parallel_config.pipeline_parallel_size > 1:
        worker_configs = pipeline_cache_configs(get_kv_cache_configs, config, specs, [available_bytes])
    else:
        worker_configs = get_kv_cache_configs(config, specs, [available_bytes])
    worker_config = worker_configs[0]
    scheduler = core.scheduler
    core.available_gpu_memory_for_kv_cache = available_bytes
    if worker_config.num_blocks != scheduler.kv_cache_config.num_blocks:
        cache = generate_scheduler_kv_cache_config(worker_configs)
        _, hash_block_size = resolve_kv_cache_block_sizes(cache, config)
        scheduler.kv_cache_config = cache
        config.cache_config.num_gpu_blocks = cache.num_blocks
        scheduler.kv_cache_manager = KVCacheManager(
            kv_cache_config=cache, max_model_len=scheduler.max_model_len, hash_block_size=hash_block_size,
            max_num_batched_tokens=scheduler.scheduler_config.max_num_batched_tokens,
            enable_caching=scheduler.cache_config.enable_prefix_caching, use_eagle=scheduler.use_eagle,
            log_stats=scheduler.log_stats, enable_kv_cache_events=scheduler.enable_kv_cache_events,
            dcp_world_size=scheduler.dcp_world_size, pcp_world_size=scheduler.pcp_world_size,
            metrics_collector=scheduler.kv_metrics_collector)
    return worker_config


class K100PagedAttention:
    """Keep vLLM's KV reduction order and tune only the 2D query grid."""

    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        if len(grid) != 2:
            return self.kernel[grid]

        def launch(**args):
            tokens = args['query_ptr'].shape[0]
            n = args['num_seqs']
            if tokens >= 16 * n:
                block_q = 64 // args['num_queries_per_kv']
                args.update(BLOCK_M=64, BLOCK_Q=block_q, num_warps=2)
                return self.kernel[(tokens // block_q + n, grid[1])](**args)
            return self.kernel[grid](num_warps=1, **args)

        return launch


def shared_generation_phase(training, options, *, kv_cache_target_gib, memory_reserve_gib,
                            release_fused_storage=False, reuse_inference_parameters=False,
                            cache_lora_factors=False, cache_vectors=False, tune_attention=False):
    """Bind a resident TP engine to ZeRO shards; own KV storage only inside a generation phase."""
    from vllm import LLM
    from vllm.distributed.parallel_state import get_tp_group
    from vllm_hcu.v1 import worker as hcu_worker
    from torch.utils._pytree import tree_leaves

    kv_limit = torch.cuda.mem_get_info()[1] if kv_cache_target_gib == float('inf') else int(kv_cache_target_gib * 2**30)
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    training.optimizer.empty_partition_cache()
    pipeline_size = options.get('pipeline_parallel_size', 1)
    dp_size = options.get('data_parallel_size', 1)
    owner = SharedWeights(training.module, release_fused_storage=release_fused_storage, pipeline_size=pipeline_size,
                          data_parallel_size=dp_size, reuse_inference_parameters=reuse_inference_parameters,
                          cache_lora_factors=cache_lora_factors, cache_vectors=cache_vectors)
    register_shared_loader(owner)
    graphs = os.environ.get('NUOSU_VLLM_CUDAGRAPH', '1') == '1'
    options['enforce_eager'] = not graphs
    if graphs:
        from vllm.compilation.cuda_graph import CUDAGraphWrapper
    if graphs and 'compilation_config' not in options:
        options['compilation_config'] = dict(mode=0, cudagraph_mode='FULL_DECODE_ONLY',
            cudagraph_capture_sizes=[n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256)
                                     if n < options['max_num_seqs']] + [options['max_num_seqs']])

    if graphs:
        from vllm.distributed.parallel_state import GraphCaptureContext, get_pp_group
        from vllm_hcu.v1 import hcu_model_runner
        # KV addresses change between tests. Reuse one stream and its BLAS workspace for recapture.
        capture = GraphCaptureContext(torch.cuda.Stream())

        @contextmanager
        def graph_capture(device):
            with get_tp_group().graph_capture(capture), get_pp_group().graph_capture(capture):
                yield capture

    def use_capture_stream(restore):
        if graphs:
            restore.callback(setattr, hcu_model_runner, 'graph_capture', hcu_model_runner.graph_capture)
            hcu_model_runner.graph_capture = graph_capture

    def generation_kernels(restore):
        restore.callback(setattr, torch.nn.functional, 'linear', torch.nn.functional.linear)
        torch.nn.functional.linear = torch._C._nn.linear
        if tune_attention and options.get('attention_config', {}).get('backend') == 'TRITON_ATTN':
            from vllm.v1.attention.ops import triton_unified_attention as ops
            restore.callback(setattr, ops, 'kernel_unified_attention', ops.kernel_unified_attention)
            ops.kernel_unified_attention = K100PagedAttention(ops.kernel_unified_attention)

    def isolated(native):
        def call(*args, **kwargs):
            with torch.cuda.use_mem_pool(torch.cuda.MemPool(no_split=True)):
                return native(*args, **kwargs)
        return call

    def tp_budget(free_bytes):
        smallest = torch.tensor(free_bytes, device='cpu', dtype=torch.int64)
        dist.all_reduce(smallest, op=dist.ReduceOp.MIN, group=get_tp_group().cpu_group)
        return smallest.item()

    torch.cuda.empty_cache()
    with ExitStack() as restore:
        use_capture_stream(restore)
        generation_kernels(restore)
        restore.callback(setattr, hcu_worker, 'request_memory', hcu_worker.request_memory)
        hcu_worker.request_memory = lambda snapshot, config: snapshot.free_memory - int(memory_reserve_gib * 2**30)
        profile = hcu_worker.HcuGPUWorker.determine_available_memory
        restore.callback(setattr, hcu_worker.HcuGPUWorker, 'determine_available_memory', profile)
        hcu_worker.HcuGPUWorker.determine_available_memory = lambda worker: min(profile(worker), kv_limit)
        if owner.repartition:
            from vllm.v1.executor.uniproc_executor import ExecutorWithExternalLauncher, UniProcExecutor
            restore.callback(setattr, ExecutorWithExternalLauncher, 'determine_available_memory',
                             ExecutorWithExternalLauncher.determine_available_memory)
            if pipeline_size > 1:
                from vllm.v1.engine import core as engine_core
                restore.callback(setattr, engine_core, 'get_kv_cache_configs', engine_core.get_kv_cache_configs)
                engine_core.get_kv_cache_configs = partial(pipeline_cache_configs, engine_core.get_kv_cache_configs)
                ExecutorWithExternalLauncher.determine_available_memory = UniProcExecutor.determine_available_memory
            else:
                def replica_memory(executor):
                    memory, = UniProcExecutor.determine_available_memory(executor)
                    return [tp_budget(memory)]
                ExecutorWithExternalLauncher.determine_available_memory = replica_memory
        worker_operations = ('init_device', 'initialize_from_config') if owner.repartition else (
            'init_device', 'load_model', 'initialize_from_config')
        for name in worker_operations:
            native = getattr(hcu_worker.HcuGPUWorker, name)
            restore.callback(setattr, hcu_worker.HcuGPUWorker, name, native)
            setattr(hcu_worker.HcuGPUWorker, name, isolated(native))
        engine = LLM(**options)
        core = engine.llm_engine.engine_core.engine_core
        worker = core.model_executor.driver_worker.worker
        runner = worker.model_runner

    graph_bytes = 0
    activation_bytes = max(0, worker.peak_activation_memory)
    specs = core.model_executor.get_kv_cache_specs()

    def phase_budget(restore):
        from vllm.distributed.parallel_state import get_world_group
        from vllm.v1.core.kv_cache_utils import max_memory_usage_bytes

        # Agree on profiling passes across TP and PP before any rank enters one.
        required = max_memory_usage_bytes(core.vllm_config, specs[0].values())
        reserve = int(memory_reserve_gib * 2**30)
        free = torch.cuda.mem_get_info()[0] - reserve
        def fits(scratch):
            margin = torch.tensor(free - required - scratch, dtype=torch.int64, device='cpu')
            dist.all_reduce(margin, op=dist.ReduceOp.MIN, group=get_world_group().cpu_group)
            return margin.item() >= 0

        capture_graphs = graphs
        peak = activation_bytes
        if not fits(peak + graph_bytes):
            capture_graphs = False
            dispatcher = runner.cudagraph_dispatcher
            restore.callback(setattr, dispatcher, 'keys_initialized', dispatcher.keys_initialized)
            dispatcher.keys_initialized = False
            scheduler = core.scheduler
            restore.callback(setattr, scheduler, 'max_num_scheduled_tokens', scheduler.max_num_scheduled_tokens)
            # Re-profile smaller prefill chunks without shortening the prompt or answer.
            for tokens in (8192, 4096):
                if fits(peak):
                    break
                if tokens >= scheduler.max_num_scheduled_tokens:
                    continue
                scheduler.max_num_scheduled_tokens = tokens
                with ExitStack() as profile:
                    profile.callback(setattr, runner, 'max_num_tokens', runner.max_num_tokens)
                    runner.max_num_tokens = tokens
                    start = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    runner.profile_run()
                    peak = torch.cuda.max_memory_allocated() - start
                torch.cuda.empty_cache()
                free = torch.cuda.mem_get_info()[0] - reserve
        budget = free - peak - (graph_bytes if capture_graphs else 0)
        budget = min(kv_limit, budget)
        return (tp_budget(budget) if pipeline_size == 1 else budget), capture_graphs

    def release_cache():
        nonlocal graph_bytes
        torch.cuda.synchronize()
        if graphs:
            torch.cuda.empty_cache()
            free_with_graphs = torch.cuda.mem_get_info()[0]
            CUDAGraphWrapper.clear_all_graphs()
            torch.cuda.empty_cache()
            graph_bytes = max(graph_bytes, torch.cuda.mem_get_info()[0] - free_with_graphs)
        engine.reset_prefix_cache()
        engine.llm_engine.reset_encoder_cache()
        engine.llm_engine.reset_mm_cache()
        # Attention and Mamba expose several views of each phase-owned KV buffer.
        # Release its allocation before restoring any ZeRO shards.
        for storage in {t.untyped_storage() for t in tree_leaves(runner.kv_caches) if torch.is_tensor(t)}:
            storage.resize_(0)
        runner.kv_caches.clear()
        runner.cross_layers_kv_cache = None
        runner.attn_groups.clear()
        for layer in runner.compilation_config.static_forward_context.values():
            layer.kv_cache = None
        torch.cuda.empty_cache()
        owner.switch(False)
        for parameter in getattr(training.optimizer, 'cached_mlp_parameters', ()):
            parameter.all_gather()
        torch.cuda.empty_cache()

    if not owner.repartition and not reuse_inference_parameters:
        release_cache()

    @contextmanager
    def phase():
        nonlocal activation_bytes
        with ExitStack() as restore:
            generation_kernels(restore)
            if not owner.active:
                training.optimizer.empty_partition_cache()
                # A 32 MiB BLAS workspace can pin an entire training activation
                # segment. Reclaim it before rebinding weights and capturing graphs.
                if owner.repartition and torch.version.hip:
                    torch._C._cuda_clearCublasWorkspaces()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                owner.switch(True)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                budget, capture_graphs = phase_budget(restore)
                cache = resize_phase_kv_cache(core, specs, budget)
                isolated(worker.initialize_from_config)(cache)
                if capture_graphs:
                    with ExitStack() as capture_settings:
                        use_capture_stream(capture_settings)
                        runner.capture_model()
            if dp_size > 1 and get_tp_group().is_first_rank:
                replica = dist.get_rank() // owner.world
                logging.getLogger(__name__).info('vLLM replica=%d kv_blocks=%d kv_budget_GiB=%.2f',
                    replica, runner.kv_cache_config.num_blocks, core.available_gpu_memory_for_kv_cache / 2**30)
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated()
            yield engine
            activation_bytes = max(activation_bytes, torch.cuda.max_memory_allocated() - allocated)
            release_cache()
    return phase, core.shutdown


def replica_indices(samples, dp, replica, generated):
    """Balance prefill tokens and keep the original test index for each request."""
    if dp == 1:
        return list(range(len(samples)))
    loads = [0] * dp
    indices = []
    costs = [len(s['prompt_ids']) for s in samples]
    if generated:
        costs = [length + 8 * answer + 256 * len(s.get('image_cache_paths', ()))
                 for length, answer, s in zip(costs, generated, samples)]
    for i in sorted(range(len(samples)), key=costs.__getitem__, reverse=True):
        group = min(range(dp), key=loads.__getitem__)
        loads[group] += costs[i]
        if group == replica:
            indices.append(i)
    return indices


def text_sampling(ev):
    return dict(ev.sampling, temperature=1.0, top_p=1.0, top_k=40, presence_penalty=2.0)


def generation_sampling(cfg, stop, max_tokens, text_override=None):
    from vllm import SamplingParams

    ev = cfg.evaluation
    common = dict(n=1, seed=cfg.data.seed, stop_token_ids=stop, max_tokens=max_tokens,
                  logprobs=None if cfg.task_evaluation else 0, detokenize=False)
    if not cfg.split_sampling and text_override is None:
        return SamplingParams(**ev.sampling, **common)

    if cfg.split_sampling:
        from vllm.sampling_params import RepetitionDetectionParams
        common['repetition_detection'] = RepetitionDetectionParams(
            min_pattern_size=16, max_pattern_size=256, min_count=3)
    text = text_override or text_sampling(ev)
    return {True: SamplingParams(**ev.sampling, **common), False: SamplingParams(**text, **common)}


def generation_backend(training, cfg, data):
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    options = generation_options(cfg, data)
    if 'NUOSU_VLLM_BLOCK_SIZE' in os.environ:
        options['block_size'] = int(os.environ['NUOSU_VLLM_BLOCK_SIZE'])
    dp, tp = options['data_parallel_size'], options['tensor_parallel_size']
    pp = options.get('pipeline_parallel_size', 1)
    if pp > 1:
        os.environ['VLLM_DISABLE_REQUEST_ID_RANDOMIZATION'] = '1'
        from rl.pipeline import PipelineExecutor, PipelineScheduler
        options.update(distributed_executor_backend=PipelineExecutor, scheduler_cls=PipelineScheduler)
    workers = tp * pp
    replica, worker = divmod(dist.get_rank(), workers)
    kv_bytes = cfg.evaluation.kv_cache_memory_bytes
    if (cfg.fixed_sft and not cfg.vocab.added_tokens and cfg.finetuning_type == 'full' and (tp, dp) == (2, 3)
            and options.get('attention_config', {}).get('backend') == 'TRITON_ATTN'):
        # Match the original 8B cache after Adam initialization. Changing page
        # eviction order changes the prefill shapes used for seeded sampling.
        baseline_kv = 28 * 2**30
        kv_bytes = min(kv_bytes, baseline_kv) if kv_bytes is not None else baseline_kv
    phase, shutdown = shared_generation_phase(training, options,
        kv_cache_target_gib=float('inf') if kv_bytes is None else kv_bytes / 2**30,
        # In-flight pipeline batches need additional activation and P2P buffers after profiling.
        memory_reserve_gib=6 if pp > 1 else 2,
        release_fused_storage=dp > 1 or pp > 1 or cfg.task_evaluation,
        reuse_inference_parameters=cfg.evaluation.reuse_inference_parameters,
        cache_lora_factors=cfg.evaluation.cache_lora_factors, cache_vectors=cfg.evaluation.cache_vectors,
        tune_attention=cfg.evaluation.tune_attention)
    image_token_id = training.module.config.image_token_id
    eos = training.module.generation_config.eos_token_id
    stop = list(eos) if isinstance(eos, list) else [eos]
    if data['eos_token_id'] not in stop:
        stop.append(data['eos_token_id'])
    def generate(warmup, step, text_override=None):
        sampling = generation_sampling(cfg, stop, 2 if warmup else data['max_tokens'], text_override)
        indices = replica_indices(data['samples'], dp, replica, data.get('generated'))
        with phase() as engine, ExitStack() as restore:
            limit = limit_running_requests(engine, data, options['max_num_seqs'], indices)
            if warmup:
                indices = indices[:workers]
            # Dense replicas have no cross-replica model operations. Let each TP
            # group choose its own graph and finish independently of other groups.
            if dp > 1 and cfg.evaluation.independent_replicas and 'attention_config' in options:
                llm = engine.llm_engine
                runner = llm.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
                parallel = runner.parallel_config
                restore.callback(setattr, llm, 'dp_group', llm.dp_group)
                restore.callback(setattr, parallel, 'data_parallel_size', parallel.data_parallel_size)
                llm.dp_group = None
                parallel.data_parallel_size = 1
            shard = f' DP {replica + 1}/{dp}' if dp > 1 else ''
            with tqdm(total=len(indices), desc=f'test step={step}{shard} 生成', unit='sample',
                      mininterval=2, miniters=1, disable=warmup or worker != 0,
                      bar_format='{desc} {percentage:5.1f}%|{bar:18}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]') as progress:
                return stream_requests(engine, indices, data, image_token_id, sampling, limit, worker, workers, progress)

    return generate, shutdown


def limit_running_requests(engine, data, target, indices):
    scheduler = engine.llm_engine.engine_core.engine_core.scheduler
    cache = scheduler.kv_cache_config
    samples = data['samples']
    lengths = sorted((len(samples[i]['prompt_ids']) for i in indices), reverse=True)[:target]
    prefix = len(data['prefix_ids'])
    # One request may run to the generation limit. For the rest budget their
    # own prompt tails and the observed upper decile of generated lengths.
    history = data.get('generated')
    typical = sorted(history[i] for i in indices)[9 * len(indices) // 10] if history and indices else 512
    available = cache.num_blocks - 1  # vLLM reserves the null block.
    costs = [0] * len(lengths)
    for group in cache.kv_cache_groups:
        spec = group.kv_cache_spec
        if getattr(spec, 'mamba_cache_mode', None) == 'align':
            available -= 1
            costs = [c + 2 + spec.num_speculative_blocks for c in costs]
            continue
        pages, tail = divmod(prefix, spec.block_size)
        available -= pages
        for j, length in enumerate(lengths):
            budget = data['max_tokens'] if j == 0 else min(typical, data['max_tokens'])
            costs[j] += (tail + length + budget + spec.block_size - 1) // spec.block_size
    limit = 0
    for cost in costs:
        if available < cost:
            break
        available -= cost
        limit += 1
    # vLLM checks that max_model_len fits when it initializes each KV pool.
    scheduler.max_num_running_reqs = max(1, limit)
    return scheduler.max_num_running_reqs


def cache_prefix_blocks(core, prefix):
    """Reuse only complete text pages. vLLM still keys every image and tail token."""
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
    native = core.request_block_hasher
    _, size = resolve_kv_cache_block_sizes(core.scheduler.kv_cache_config, core.vllm_config)
    count = len(prefix) // size
    common = list(prefix[:count * size])
    hashes = []

    def request_blocks(request):
        # Starting the native hasher mid-request resumes from the last image.
        # Multi-image requests therefore use vLLM's full scan.
        if (not request.block_hashes and not request.cache_salt and not request.lora_request
                and request.prompt_embeds is None
                and (not request.mm_features or len(request.mm_features) == 1
                     and request.mm_features[0].mm_position.offset >= len(common))
                and request.all_token_ids[:len(common)] == common):
            if not hashes:
                blocks = native(request)
                hashes.extend(blocks[:count])
                return blocks
            request.block_hashes.extend(hashes)
        return native(request)

    if count and native:
        core.request_block_hasher = request_blocks


def stream_requests(engine, indices, data, image_token_id, sampling, limit, worker, workers, progress):
    llm = engine.llm_engine
    core = llm.engine_core.engine_core
    prefix = data['prefix_ids']
    load_image = lru_cache(maxsize=2 * limit)(load_image_features)
    window = 2 * limit
    pending, rows = {}, []
    cursor = 0

    def submit():
        nonlocal cursor
        end = min(len(indices), cursor + window - len(pending))
        if cursor == end:
            return
        prompts = [generation_prompt(prefix, data['samples'][i], image_token_id, load_image)
                   for i in indices[cursor:end]]
        params = sampling
        if isinstance(sampling, dict):
            params = [sampling[bool(data['samples'][i].get('image_cache_paths'))] for i in indices[cursor:end]]
        ids = engine.enqueue(prompts, params, use_tqdm=False)
        for pos, key in enumerate(ids, cursor):
            external = llm.output_processor.request_states[key].external_req_id
            pending[external] = pos
        cursor = end

    def refill_due():
        # Synchronized replicas would otherwise wait through each other's
        # separate submissions. Refill their individual windows on the same tick.
        due = cursor < len(indices) and len(pending) <= limit + limit // 2
        if llm.dp_group is None:
            return due
        ready = torch.tensor(int(due), device='cpu', dtype=torch.int32)
        dist.all_reduce(ready, op=dist.ReduceOp.MAX, group=llm.dp_group)
        return bool(ready)

    with ExitStack() as restore:
        restore.callback(setattr, core, 'request_block_hasher', core.request_block_hasher)
        cache_prefix_blocks(core, prefix)
        submit()
        while llm.has_unfinished_requests():
            for result in llm.step():
                if result.finished:
                    pos = pending.pop(result.request_id)
                    if pos % workers == worker:
                        output = result.outputs[0]
                        rows.append((indices[pos], list(output.token_ids), output.cumulative_logprob, output.finish_reason))
                    progress.update()
            if refill_due():
                submit()
    return rows


class ResidentGenerationEvaluation:
    def __init__(self, engine, dataset, tokenizer, cfg):
        self.engine, self.tokenizer, self.seed = engine, tokenizer, cfg.data.seed
        self.ablation = bool(cfg.ablation)
        self.report_token_cost = cfg.vocab.vocab_init in ('ppvi2_full', 'semantic')
        self.detect_repetition = cfg.split_sampling
        self.balance = cfg.evaluation.balance_replicas
        self.records = dataset.records if cfg.task_evaluation else None
        self.confusion_dir = Path(cfg.training.output_dir) / 'confusion'
        self.data = generation_samples(dataset, tokenizer, max_new_tokens=cfg.evaluation.max_new_tokens)
        self.data['eos_token_id'] = tokenizer.eos_token_id
        self.instructions = [dataset.records[sample['record']]['instruction'] for sample in self.data['samples']]
        self.group = dist.new_group(backend='gloo', timeout=timedelta(hours=24))
        self.generate, self.shutdown = generation_backend(engine, cfg, self.data)

    def run(self, step, warmup=False, *, text_override=None):
        from .runtime import zero3_evaluation_stream
        started = time.perf_counter()
        engine = self.engine
        training = engine.training
        engine.eval()
        with zero3_evaluation_stream(engine):
            rows = self.generate(warmup, step, text_override)
        engine.train(training)
        if warmup:
            return {}

        root = dist.get_rank() == 0
        gathered = [None] * dist.get_world_size() if root or self.records is None else None
        if self.records is not None:
            dist.gather_object(rows, gathered, dst=0, group=self.group)
        else:
            dist.all_gather_object(gathered, rows, group=self.group)
        scores, details = {}, {}
        if gathered is not None:
            rows = sorted(row for rank_rows in gathered for row in rank_rows)
            tokens = [r[1] for r in rows]
            if self.records is None:
                details['cumulative_logprobs'] = [r[2] for r in rows]
        if self.balance:
            generated = [[len(t) for t in tokens] if root else None]
            dist.broadcast_object_list(generated, src=0, group=self.group)
            self.data['generated'] = generated[0]
        if self.records is not None:
            from .ablation_metrics import score, tokens_per_1k_chars
            if root:
                if [r[0] for r in rows] != list(range(len(self.records))):
                    sys.exit('生成结果与样本索引不一致。')
                predictions = self.tokenizer.batch_decode(tokens, skip_special_tokens=True)
                scores, matrices = score(self.records, predictions, 'test', macro=True)
                if text_override is None:
                    write_json(self.confusion_dir / f'step-{step}.json', matrices)
                truncated = [i for i, row in enumerate(rows) if row[3] == 'length']
                scores['test/truncated'] = len(truncated)
                if self.detect_repetition:
                    repeated = [i for i, row in enumerate(rows) if row[3] == 'repetition']
                    scores['test/repetition_stopped'] = len(repeated)
                    details['repetition_stopped'] = repeated
                scores['test/checkpoint_step'] = step
                if self.report_token_cost:
                    scores['test/tokens_per_1k_chars'] = tokens_per_1k_chars(tokens, predictions)
                details.update(confusion=matrices, predictions=predictions, truncated=truncated,
                               indices=[r['index'] for r in self.records])
            shared = [scores]
            dist.broadcast_object_list(shared, src=0, group=self.group)
            scores = shared[0]
        else:
            scores = generation_scores(tokens, [s['reference_ids'] for s in self.data['samples']],
                                       self.tokenizer, self.instructions, self.data['max_tokens'])
        self.result = {}
        if gathered is not None:
            self.result = dict(backend='vllm_shared', seed=self.seed, step=step,
                               token_ids=tokens, scores=scores, total_s=time.perf_counter() - started, **details)
            if self.ablation:
                elapsed = self.result['total_s']
                print(f"test step={step} samples={len(tokens)} chrF={scores['test/chrF']:.4f} "
                      f"elapsed={elapsed:.1f}s tokens/s={sum(map(len, tokens)) / elapsed:.1f}", flush=True)
        return scores

    def close(self):
        from vllm.distributed.parallel_state import destroy_model_parallel
        self.shutdown()
        destroy_model_parallel()
        dist.destroy_process_group(self.group)


class QwenTrainer(Trainer):
    loss_is_scaled_for_ga = True

    def __init__(self, *args, project_config, reporter=None, **kwargs):
        self.project_config, self.reporter = project_config, reporter
        super().__init__(*args, **kwargs)
        self.remove_callback(ProgressCallback)
        self.model_accepts_loss_kwargs = True
        self.train_totals = MetricAccumulator(self.args.device)
        self.observer = None
        self.gradients = None
        self.generation_evaluator = None
        self.best_weights = None
        self.best_result = None
        self.reset_evaluation_best = False
        self.add_callback(StepObserver(self))
        native_prepare = self.accelerator.prepare

        def prepare(*objects, **options):
            result = native_prepare(*objects, **options)
            engine = self.accelerator.deepspeed_engine_wrapped.engine
            # A fixed tag removes DeepSpeed's redundant 'latest' pointer and helper scripts.
            engine.load_checkpoint = partial(engine.load_checkpoint, tag='global_step')
            engine._copy_recovery_script = lambda path: None
            native_step = engine.optimizer.step

            def step(*args, **kwargs):
                self.gradients = gradient_distribution(
                    [p for p in self.model.parameters() if p.requires_grad], self.args.device, partitioned=True)
                return native_step(*args, **kwargs)

            if project_config.monitoring.tracks('train/gradient_distribution'):
                engine.optimizer.step = step
            return result

        self.accelerator.prepare = prepare

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        values, stats, mask = prepare_model_inputs(inputs, self.model.config)
        denominator = num_items_in_batch
        if denominator is None:
            denominator = values['labels'][..., 1:].ne(-100).sum()
        denominator = denominator.clamp_min(1)
        with self.observer.capture(mask) if self.observer is not None else nullcontext():
            outputs = model(**values, num_items_in_batch=denominator, use_cache=False)
        self.train_totals.update(outputs.nll_sum, outputs.correct_tokens, outputs.answer_tokens, stats)
        if self.project_config.vocab.semantic_cache:
            self.semantic_stats = outputs.semantic_stats
        loss = outputs.loss
        if num_items_in_batch is not None and self.args.average_tokens_across_devices:
            loss = loss * self.accelerator.num_processes
        return (loss, outputs) if return_outputs else loss

    def close(self):
        for resource in (self.generation_evaluator, self.observer):
            if resource is not None:
                resource.close()
        if hasattr(self, 'compiler_stance'):
            self.compiler_stance.__exit__(None, None, None)

    def get_train_dataloader(self):
        cfg = self.project_config
        prefix = self.train_dataset._system_prefix_ids
        world = self.accelerator.num_processes
        budget = cfg.training.max_tokens_per_batch
        parts = world * cfg.training.gradient_accumulation_steps
        data = self.train_dataset
        if cfg.stage == 'pt':
            if data.balanced:
                self.token_sampler = BalancedCPTSampler(data, budget, parts, cfg.data.seed)
            else:
                self.token_sampler = TokenBudgetSampler(data.lengths, budget, world_size=world,
                    seed=cfg.data.seed, best_fit_only=True, windows_per_step=cfg.training.cpt_windows_per_step)
        else:
            lengths = [encoded_length(item, cfg.data.shared_system_prefix) for item in data.items]
            if cfg.fixed_sft:
                batches = json.loads(Path(cfg.vocab.batches_file).read_bytes())
                self.token_sampler = FixedBatchSampler(batches, parts, lengths)
            else:
                self.token_sampler = TokenBudgetSampler(lengths, budget, world_size=world,
                    seed=cfg.data.seed, prefix_length=len(prefix) if cfg.data.shared_system_prefix else 0)
        # Keep large activation allocations reusable without changing the global SFT batches.
        semantic_bank = None
        if cfg.vocab.semantic_cache:
            from .semantic import attach_supervision
            semantic_bank = attach_supervision(self.train_dataset, cfg.vocab.semantic_cache)
        padding = 0 if cfg.stage == 'pt' or cfg.fixed_sft else budget
        self.data_collator = PackedCollator(self.processing_class, padding,
            conv_seq_idx=cfg.stage == 'pt' and self.model.config.model_type == 'qwen3_5'
                         and cfg.optimization.fla_mode == 'fused',
            pad_to_multiple_of=2048 if cfg.fixed_sft and cfg.finetuning_type == 'lora' else None,
            system_prefix_ids=prefix, shared_system_prefix=cfg.data.shared_system_prefix,
            semantic_bank=semantic_bank)
        loader = DataLoader(ScheduledDataset(self.train_dataset, self.token_sampler), batch_sampler=self.token_sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers, pin_memory=True,
            persistent_workers=self.args.dataloader_num_workers > 0,
            prefetch_factor=cfg.training.dataloader_prefetch_factor if self.args.dataloader_num_workers else None,
            generator=torch.Generator().manual_seed(cfg.data.seed))
        return self.accelerator.prepare_data_loader(loader, device_placement=False)

    def warmup(self):
        engine = self.model_wrapped
        engine.train()
        cfg = self.project_config
        zero = engine.optimizer
        torch.cuda.reset_peak_memory_stats()
        batches = self.token_sampler.batches
        if cfg.fixed_sft:
            lengths = self.token_sampler.lengths
            largest = max(range(len(batches)), key=lambda i: sum(lengths[j] for j in batches[i] if j >= 0))
        else:
            largest = max(range(len(batches)), key=lambda i: len(batches[i]))
        choices = {min(range(len(batches)), key=lambda i: len(batches[i]))}
        if cfg.stage == 'sft':
            images = self.train_dataset.items
            image_batch = next((i for i, batch in enumerate(batches)
                                if any(j >= 0 and images[j].get('image_paths') for j in batch)), None)
            if image_batch is not None:
                choices.add(image_batch)
        dataset = ScheduledDataset(self.train_dataset)
        for batch_id in [largest, *sorted(choices - {largest})]:
            indices = batches[batch_id]
            inputs = self._prepare_inputs(self.data_collator([dataset[j] for j in indices]))
            values, _, _ = prepare_model_inputs(inputs, self.model.config)
            denominator = values['labels'][..., 1:].ne(-100).sum().clamp_min(1)
            with self.compute_loss_context_manager():
                outputs = engine(**values, num_items_in_batch=denominator, use_cache=False)
            engine.backward(outputs.loss)
            torch.cuda.synchronize()
            engine.optimizer.zero_grad(set_to_none=True)
            engine.optimizer.averaged_gradients.clear()
            engine.optimizer.grad_partitions_flat_buffer.zero_()
            del outputs, values, inputs
        engine.optimizer.empty_partition_cache()
        training_peak = torch.cuda.max_memory_reserved() if cfg.distributed.frozen_mlp_cache_mib else None
        if self.eval_dataset is not None:
            initial_live = torch.cuda.memory_allocated() if training_peak is not None else 0
            self.generation_evaluator = ResidentGenerationEvaluation(engine, self.eval_dataset,
                self.processing_class, cfg)
            self.generation_evaluator.run(self.state.global_step, warmup=True)
            if training_peak is not None:
                training_peak += max(0, torch.cuda.memory_allocated() - initial_live)
        self.cache_training_parameters(training_peak)
        if self.state.global_step:
            # Let the first resumed batch record its own ZeRO-3 prefetch order.
            coordinator = zero.parameter_offload.get_param_coordinator()
            if not coordinator.is_invalid_trace():
                coordinator._invalidate_trace()
        torch.cuda.synchronize()
        dist.barrier()
        self.compiler_stance = torch.compiler.set_stance('eager_on_recompile')
        self.compiler_stance.__enter__()

    def cache_training_parameters(self, training_peak=None):
        cap_bytes = self.project_config.distributed.frozen_mlp_cache_mib * 2**20
        if not cap_bytes or self.project_config.finetuning_type != 'lora':
            return
        free, total = torch.cuda.mem_get_info()
        reserved = torch.cuda.memory_reserved()
        native = max(0, total - free - reserved)
        peak_reserved = max(reserved, training_peak if training_peak is not None else torch.cuda.max_memory_reserved())
        zero = self.model_wrapped.optimizer
        if not zero.offload_optimizer:
            moment_buffers = 3 if self.project_config.optimizer.amsgrad else 2
            peak_reserved += sum(moment_buffers * p.numel() * p.element_size() for p in zero.fp32_partitioned_groups_flat
                                 if not zero.optimizer.state.get(p))
        headroom = max(0, total - native - peak_reserved - 2 * 2**30)
        budget = torch.tensor(min(cap_bytes, headroom),
            dtype=torch.int64, device=self.args.device)
        dist.all_reduce(budget, op=dist.ReduceOp.MIN)
        available = int(budget)
        selected, used = [], 0
        for name, parameter in self.model_wrapped.module.named_parameters():
            if (not parameter.requires_grad and not parameter.ds_persist
                    and '.mlp.' in name and name.endswith('.base_layer.weight')):
                size = parameter.ds_numel * parameter.element_size()
                if used + size <= available:
                    parameter.all_gather()
                    parameter.ds_persist = True
                    selected.append(parameter)
                    used += size
        if selected:
            zero.cached_mlp_parameters = selected
            preserve_frozen_parameters(zero, selected)

    def remember_best(self, value):
        self.state.best_metric = value
        self.state.best_global_step = self.state.global_step
        # Keep only the trainable ZeRO partitions until the next recovery save.
        if self.best_weights is None:
            self.best_weights = {name: torch.empty_like(p.ds_tensor, device='cpu')
                                 for name, p in self.model_wrapped.module.named_parameters() if p.requires_grad}
        for name, p in self.model_wrapped.module.named_parameters():
            if p.requires_grad:
                self.best_weights[name].copy_(p.ds_tensor.detach())

    def log(self, logs, *args, **kwargs):
        if 'loss' not in logs:
            return
        metrics = self.train_totals.compute('train')
        if self.project_config.vocab.semantic_cache:
            from .semantic import LOSS_WEIGHT
            total, count = self.semantic_stats.tolist()
            metrics['train/semantic_loss'] = total / max(count, 1)
            metrics['train/semantic_pairs'] = int(count)
            metrics['train/total_loss'] = metrics['train/loss'] + LOSS_WEIGHT * metrics['train/semantic_loss']
        metrics.update({'train/grad_norm': float(self.model_wrapped.get_global_grad_norm()),
            'train/lr': self.lr_used, 'train/samples': self.train_totals.samples})
        if self.observer is not None:
            metrics['train/activation_norm'] = self.observer.compute()
        if self.gradients is not None:
            metrics['train/gradient_distribution'] = self.gradients
        if self.project_config.stage == 'pt' or self.project_config.ablation:
            metrics['train/effective_tokens'] = int(self.train_totals.tokens)
            metrics['train/tokens_per_second'] = self.train_totals.tokens / (time.perf_counter() - self.step_started_at)
            if self.project_config.stage == 'pt' and self.project_config.ablation and (
                    self.state.best_metric is None or metrics['train/PPL'] < self.state.best_metric):
                self.remember_best(metrics['train/PPL'])
        if self.project_config.ablation and self.is_world_process_zero():
            initial, started = self.progress_start
            now = time.perf_counter()
            bar = tqdm.format_meter(self.state.global_step, self.state.max_steps, now - started,
                initial=initial, unit='step', bar_format='train step={n_fmt}/{total_fmt} '
                '{percentage:3.0f}%|{bar:18}| [{elapsed}<{remaining}, {rate_fmt}]')
            if self.project_config.vocab.semantic_cache:
                bar += f" semantic={metrics['train/semantic_loss']:.4f} pairs={metrics['train/semantic_pairs']}"
            print(f"{time.strftime('%F %T')} {bar} "
                  f"loss={metrics['train/loss']:.5f} PPL={metrics['train/PPL']:.4f} "
                  f"acc={metrics['train/token_acc']:.4f} lr={self.lr_used:.4g} "
                  f"grad_norm={metrics['train/grad_norm']:.4f} elapsed={now-self.step_started_at:.1f}s",
                  flush=True)
        if self.reporter is not None:
            self.reporter.log(metrics, self.state.global_step)
        super().log({key: value for key, value in metrics.items()
                     if key != 'train/gradient_distribution'}, *args, **kwargs)

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix='test'):
        torch.cuda.synchronize()
        dist.barrier()
        dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        if self.generation_evaluator is None:
            self.generation_evaluator = ResidentGenerationEvaluation(self.model_wrapped, dataset,
                self.processing_class, self.project_config)
        with torch.random.fork_rng(devices=[self.args.device]):
            metrics = self.generation_evaluator.run(self.state.global_step)
        self.generation_result = self.generation_evaluator.result
        if self.reporter is not None:
            self.reporter.log(metrics, self.state.global_step, self.generation_result.get('confusion'))
        super().log(dict(metrics))
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        torch.cuda.synchronize()
        dist.barrier()
        return metrics

    def _determine_best_metric(self, metrics, trial=None):
        if self.project_config.task_evaluation:
            value = metrics['test/chrF']
            improved = self.state.best_metric is None or value > self.state.best_metric
            if improved:
                self.remember_best(value)
                if self.is_world_process_zero():
                    self.best_result = self.generation_result
            return improved
        if metrics['test/effective_samples'] == 0:
            return False
        return super()._determine_best_metric({'eval_test/chrF++': metrics['test/chrF++']}, trial)

    def _save_checkpoint(self, model, trial):
        save_checkpoint(self)

    def _load_optimizer_and_scheduler(self, checkpoint):
        state = load_state(checkpoint)
        self.lr_scheduler.load_state_dict(state['scheduler'])
        self.reset_evaluation_best = state.get('evaluation_sampling') != self.project_config.evaluation.sampling


def build_training_arguments(cfg):
    settings = cfg.training
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    configure_allocator(cfg)
    apply_numa_affinity(local)
    configure_compile(cfg)
    os.environ['ACCELERATE_USE_DEEPSPEED'] = 'true'
    evaluate = cfg.stage == 'sft'
    return TrainingArguments(output_dir=settings.output_dir, num_train_epochs=settings.num_train_epochs,
        per_device_train_batch_size=settings.per_device_train_batch_size or 1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=settings.gradient_accumulation_steps,
        learning_rate=cfg.optimizer.lr, adam_beta1=cfg.optimizer.betas[0],
        adam_beta2=cfg.optimizer.betas[1], adam_epsilon=cfg.optimizer.eps, lr_scheduler_type=settings.lr_scheduler_type,
        warmup_steps=settings.warmup_ratio, weight_decay=cfg.optimizer.weight_decay,
        max_grad_norm=settings.max_grad_norm, max_steps=settings.max_steps,
        bf16=True, optim='adamw_torch_fused', dataloader_num_workers=settings.dataloader_num_workers,
        logging_steps=1, eval_strategy='steps' if evaluate and not cfg.evaluation.eval_count else 'no',
        eval_steps=cfg.evaluation.eval_steps,
        save_strategy='best' if evaluate and not cfg.task_evaluation else 'steps',
        save_steps=cfg.checkpointing.save_steps or sys.maxsize,
        metric_for_best_model=('test/chrF' if cfg.task_evaluation else 'test/chrF++') if evaluate else None,
        greater_is_better=True,
        disable_tqdm=False, log_level='warning', log_level_replica='error',
        average_tokens_across_devices=True, prediction_loss_only=True, report_to='none',
        accelerator_config={'even_batches':False, 'split_batches':False, 'dispatch_batches':False},
        seed=cfg.data.seed, data_seed=cfg.data.seed, remove_unused_columns=False,
        dataloader_pin_memory=True, deepspeed=deepspeed_config(cfg))


def run_training(cfg, resume_from_checkpoint=None):
    from .model_utils import prepare_training_model
    resume_from_checkpoint = resolve_checkpoint(resume_from_checkpoint)
    args = build_training_arguments(cfg)
    set_seed(cfg.data.seed)
    session = worker_reporter(cfg) if args.process_index == 0 and cfg.monitoring.mode != 'disabled' else nullcontext()
    with session as reporter:
        with args.main_process_first():
            if cfg.stage == 'pt':
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(cfg.model.path, local_files_only=cfg.model.local_files_only)
                train_data = PretrainingDataset(cfg, tokenizer)
                budget = cfg.training.max_tokens_per_batch
                recipe = dict(sampler='mixed-balanced-v2' if train_data.balanced else 'bfd-split-v1',
                    data_key=train_data.cache_key, window=budget, seed=cfg.data.seed, per_rank_tokens=budget,
                    world_size=args.world_size, accumulation=cfg.training.gradient_accumulation_steps)
                if train_data.balanced and resume_from_checkpoint:
                    assert recipe == json.loads((Path(resume_from_checkpoint) / 'cpt-state.json').read_bytes())
                eval_data = None
            else:
                processor = load_processor(cfg)
                tokenizer = processor.tokenizer
                train_records = training_records(cfg, processor)
                max_length = tokenizer.model_max_length if cfg.fixed_sft else cfg.training.max_tokens_per_batch
                train_data = cached_dataset(train_records, processor, max_length,
                    cfg.data.system_prompt, cfg.data.cache_dir, cfg=cfg)
                eval_records = load_alpaca(cfg.data.test_file, ablation=cfg.task_evaluation)
                eval_data = cached_dataset(eval_records, processor, cfg.evaluation.max_tokens_per_batch,
                    cfg.data.system_prompt, cfg.data.cache_dir, cfg=cfg, prompt_only=cfg.task_evaluation)
                if cfg.vision.mode == 'cached_frozen' and args.process_index == 0:
                    images = {path for dataset in (train_data, eval_data)
                              for item in dataset.items for path in item.get('image_paths', [])}
                    if images:
                        train_data.get_vision_cache().prepare(sorted(images), processor, args.device)
        model = prepare_training_model(cfg, resume_from_checkpoint)
        if reporter is not None and cfg.finetuning_type == 'lora':
            reporter.record_adapter(model.peft_config['default'].r)
        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(args, model)
        optimizer_kwargs["amsgrad"] = cfg.optimizer.amsgrad
        trainer = QwenTrainer(optimizer_cls_and_kwargs=(optimizer_cls, optimizer_kwargs), model=model, args=args, train_dataset=train_data, eval_dataset=eval_data,
            project_config=cfg, reporter=reporter, processing_class=tokenizer)
        if cfg.stage == 'pt':
            trainer.cpt_recipe = recipe
        with closing(trainer):
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    return trainer
