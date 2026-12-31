import logging
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
from math import ceil, isnan
from pathlib import Path
from shutil import rmtree
from time import perf_counter

import torch
from accelerate.utils import is_peft_model
from liger_kernel.chunked_loss import LigerFusedLinearGRPOLoss
from peft import get_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import save_file
from swanlab.integration.transformers import SwanLabCallback
from torch.nn.functional import linear
from transformers import TrainerCallback
from transformers.trainer_callback import ProgressCallback
from transformers.trainer_utils import sort_checkpoints
from trl import GRPOConfig, GRPOTrainer
from trl.models.utils import _ForwardRedirection
from trl.trainer.utils import entropy_from_logits, maybe_gather_lm_head_ctx

from .console import compact_reward_warning
from .rollout import rollout_reward
from .step_prefix import capture_prefix, match_prefix, suffix_hidden, suffix_layout


def install_hygon_kernels():
    import triton
    from importlib import import_module
    from fla.modules.conv import causal_conv1d
    from fla.modules.conv.triton import ops as conv
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from qwen_lora.kernels import install_llvm17_compat
    from qwen_lora.shared_prefix import install_shared_attention
    from .kernel_cache import dynamic_kernel_args, install_shared_kernel_cache
    install_llvm17_compat()
    install_shared_kernel_cache()
    install_shared_attention()

    # NB only partitions autotune results. Grid extents and masks use the live token count.
    norm = import_module('fla.modules.l2norm')
    for kernels, names in ((conv, ('causal_conv1d_fwd_kernel', 'causal_conv1d_bwd_kernel')),
                           (norm, ('l2norm_fwd_kernel', 'l2norm_bwd_kernel'))):
        for name in names:
            kernel = getattr(kernels, name)
            dynamic_kernel_args(kernel, 'T')
            setattr(kernels, name, triton.heuristics({'NB': lambda args: 1})(kernel))

    rms = import_module('liger_kernel.ops.rms_norm')
    dynamic_kernel_args(rms._rms_norm_backward_kernel, 'n_rows', 'rows_per_program')
    dynamic_kernel_args(rms._block_rms_norm_forward_kernel, 'n_rows')
    dynamic_kernel_args(rms._block_rms_norm_backward_kernel, 'n_rows')

    def convolution(x, weight, bias=None, activation=None, dapo_states=None, dapo_suffix=None, **kwargs):
        options = {}
        if dapo_suffix is not None:
            cu, cpu, bounds = dapo_suffix
            initial = dapo_states[0]
            options.update(initial_state=initial.expand(len(bounds) - 1, *initial.shape[1:]).contiguous(),
                           cu_seqlens=cu, cu_seqlens_cpu=cpu)
        capture = dapo_states is not None and dapo_suffix is None
        result, final = causal_conv1d(x.transpose(1, 2), weight, bias, activation=activation,
                                     backend='triton', output_final_state=capture, **options)
        if capture:
            dapo_states.append(final)
        return result.transpose(1, 2)

    def delta(q, k, v, g, beta, initial_state=None, output_final_state=False,
              use_qk_l2norm_in_kernel=False, dapo_states=None, dapo_suffix=None, **kwargs):
        options = {}
        if dapo_suffix is not None:
            cu, cpu, bounds = dapo_suffix
            initial = dapo_states[1]
            initial_state = initial.expand(len(bounds) - 1, *initial.shape[1:]).contiguous()
            options.update(cu_seqlens=cu, cu_seqlens_cpu=cpu)
        capture = dapo_states is not None and dapo_suffix is None
        result, final = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=initial_state,
            output_final_state=output_final_state or capture, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **options)
        if capture:
            dapo_states.append(final)
        return result, final

    qwen.causal_conv1d_fn, qwen.torch_chunk_gated_delta_rule = convolution, delta


def apply_dapo_liger(model):
    from deepspeed import zero
    from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
    from liger_kernel.transformers.monkey_patch import _patch_layer_norm_module
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from qwen_lora.kernels import rms_gate_forward

    with ExitStack() as restore:
        for name in ('Qwen3_5RMSNorm', 'Qwen3_5MLP'):
            restore.callback(setattr, qwen, name, getattr(qwen, name))
        apply_liger_kernel_to_qwen3_5(model=model, rms_norm=True, swiglu=True,
            rope=False, cross_entropy=False, fused_linear_cross_entropy=False)
    visual = model.model.visual
    for block in visual.blocks:
        _patch_layer_norm_module(block.norm1)
        _patch_layer_norm_module(block.norm2)
    _patch_layer_norm_module(visual.merger.norm)
    for module in (m for m in model.modules() if isinstance(m, qwen.Qwen3_5GatedDeltaNet)):
        zero.register_external_parameter(module, module.conv1d.weight)
        if module.head_v_dim == 128:
            module.norm.forward = partial(rms_gate_forward, module.norm)


def freeze_vision(model, device):
    visual = model.model.visual
    visual.requires_grad_(False).eval()
    if hasattr(next(visual.parameters()), 'ds_id'):
        import deepspeed
        # Text and OCR can land on different ranks. Their frozen towers run locally,
        # outside the ordered ZeRO collectives used by the trainable language model.
        with deepspeed.zero.GatheredParameters(list(visual.parameters())):
            for layer in visual.modules():
                for name, param in list(layer.named_parameters(recurse=False)):
                    setattr(layer, name, torch.nn.Parameter(param.detach().clone(), requires_grad=False))
        model.model._modules.pop('visual')
        object.__setattr__(model.model, 'visual', visual.to(device))
    projection = visual.patch_embed.proj

    def embed_patches(hidden_states):
        # Each input already contains one complete, non-overlapping 3D patch.
        weight = projection.weight.flatten(1)
        patches = hidden_states.reshape(-1, weight.shape[1]).to(weight.dtype)
        return linear(patches, weight, projection.bias)

    visual.patch_embed.forward = embed_patches


def text_only_forward(module, args, kwargs):
    grid = kwargs.get('image_grid_thw')
    if grid is not None and not len(grid):
        kwargs.pop('pixel_values')
        kwargs.pop('image_grid_thw')
    return args, kwargs


def trim_completion_padding(inputs, multiple):
    mask = inputs['completion_mask']
    longest = int(mask.sum(dim=1).max())
    width = max(1, ceil(longest / multiple)) * multiple
    if width >= mask.size(1):
        return inputs
    trimmed = dict(inputs)
    for key in ('completion_ids', 'completion_mask', 'tool_mask', 'old_per_token_logps', 'ref_per_token_logps',
                'sampling_per_token_logps'):
        if key in inputs:
            trimmed[key] = inputs[key][:, :width]
    for key in ('mm_token_type_ids', 'token_type_ids'):
        if key in inputs:
            trimmed[key] = inputs[key][:, :inputs['prompt_ids'].size(1) + width]
    return trimmed


@torch.no_grad()
def completion_entropy_sum(hidden, weight, bias, mask):
    states = hidden[mask.bool()]
    total = states.new_zeros((), dtype=torch.float32)
    for start in range(0, len(states), 32):
        logits = linear(states[start:start + 32], weight, bias)
        total.add_(entropy_from_logits(logits.float()).sum())
    return total


@dataclass
class DAPOConfig(GRPOConfig):
    liger_loss_chunk_size: int = 1

    def get_warmup_steps(self, num_training_steps: int) -> int:
        warmup = self.warmup_steps
        if isinstance(warmup, float) and warmup <= 1.0:
            return ceil(num_training_steps * warmup)
        return int(warmup)


class DAPOProgressCallback(ProgressCallback):
    def on_log(self, args, state, control, **kwargs):
        # The SwanLab callback handles scalar metrics. Keep this callback for progress bars.
        pass


class DAPOTrainer(GRPOTrainer):
    def __init__(self, *, backend, system_prompt, **kwargs):
        args = kwargs['args']
        args.use_vllm = False
        args.vllm_importance_sampling_correction = False
        args.chat_template_kwargs = backend.template_kwargs
        # The shared engine returns raw log probabilities before sampling transforms.
        args.temperature = 1.0
        super().__init__(rollout_func=backend, reward_funcs=rollout_reward, **kwargs)
        self.remove_callback(ProgressCallback)
        self.add_callback(DAPOProgressCallback)
        self.liger_loss = LigerFusedLinearGRPOLoss(
            loss_type=self.loss_type, beta=self.beta, use_ref_model=self.beta != 0,
            compiled=False,
            epsilon_low=self.epsilon_low, epsilon_high=self.epsilon_high, delta=args.delta,
            importance_sampling_level=self.importance_sampling_level, temperature=self.temperature,
            use_bias_correction_kl=args.use_bias_correction_kl, chunk_size=args.liger_loss_chunk_size)
        self.backend, self.system_prompt = backend, system_prompt
        self.prefix_tokens = None
        self.prefix_window = None
        self.step_started = None
        self.update_started = None
        self.rollout_observations = []
        self.entropy_sum = self.entropy_tokens = 0.0
        if self._is_vlm:
            self.model.register_forward_pre_hook(text_only_forward, with_kwargs=True)
        backend.bind(self)

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        with ExitStack() as stack:
            missing = next((i for i, row in enumerate(inputs)
                            if row['rollout_reward'] is None or isnan(row['rollout_reward'])), None)
            if missing is not None:
                compact_reward_warning(stack, prompts[missing], completions[missing])
            return super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)

    def _generate_and_score_completions(self, inputs):
        inputs, has_signal = self.backend.prepare(inputs)
        first_counts = [value for pair in self.backend.first_rollout.totals.values() for value in pair]
        if not has_signal:
            self.rollout_observations.append((self.backend.rollout_seconds, 0, 0, 0., 0., *first_counts))
            return {'skip_update': torch.ones(len(inputs), device=self.accelerator.device)}
        weight = self.reward_weights[0].item()
        rewards = [weight * reward for reward in self.backend.batch['rollout_reward']
                   if reward is not None and not isnan(reward)]
        # vLLM already returned the behavior-policy logprobs. TRL's scoring pass
        # can treat these samples as fresh; its outer sampler still reuses them.
        with ExitStack() as restore:
            restore.callback(setattr, self, 'num_iterations', self.num_iterations)
            self.num_iterations = 1
            batch = super()._generate_and_score_completions(inputs)
        batch['old_per_token_logps'] = batch['sampling_per_token_logps']
        mask = batch['completion_mask']
        if 'tool_mask' in batch:
            mask = torch.logical_and(mask, batch['tool_mask'])
        usable = mask.any(dim=1).sum().item()
        self.rollout_observations.append((self.backend.rollout_seconds, usable, len(rewards),
                                          sum(rewards), sum(r * r for r in rewards), *first_counts))
        return batch

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        if self.step_started is None:
            self.step_started = perf_counter()
        batches, count = super().get_batch_samples(epoch_iterator, num_batches, device)
        if batches:
            self.model.train()
            first = super()._prepare_inputs(batches[0])
            if 'skip_update' in first:
                self._step += len(batches)
                return [], count
            batches[0] = first
            torch.cuda.reset_peak_memory_stats(device)
            self.update_started = perf_counter()
            if self.args.disable_dropout and self.backend.prefix_ids:
                start = self._step % self.args.steps_per_generation
                window = self._buffered_inputs[start:start + len(batches)]
                candidate = first['prompt_ids'].new_tensor(self.backend.prefix_ids)
                local = torch.stack([match_prefix(micro['prompt_ids'], micro['prompt_mask'], candidate,
                                       micro.get('mm_token_type_ids')) for micro in window]).amin()
                local_count = local.new_tensor(sum(len(micro['prompt_ids']) for micro in window))
                stats = self.accelerator.gather(torch.stack((local, local_count))[None])
                length = int(stats[:, 0].amin())
                self.prefix_tokens = candidate[:length] if length else None
                self._metrics['train']['shared_prefix_tokens'].append(length)
                self._metrics['train']['shared_completions'].append(int(stats[:, 1].sum()) if length else 0)
                self._metrics['train']['shared_completions_min_rank'].append(int(stats[:, 1].amin()) if length else 0)
        return batches, count

    def training_step(self, model, inputs, num_items_in_batch=None):
        if self.prefix_tokens is not None and self.accelerator.sync_gradients:
            wrapper = self.accelerator.deepspeed_engine_wrapped
            backward = wrapper.backward
            policy = self.model.get_base_model() if is_peft_model(self.model) else self.model

            def finish(loss, sync_gradients=True, **kwargs):
                # Separate the two reductions so a ZeRO gradient bucket sees each parameter once.
                backward(loss, sync_gradients=False, **kwargs)
                self.prefix_window.collect()
                seed = _ForwardRedirection()(model, policy, lambda **_: self.prefix_window.backward_seed(),
                                             input_ids=self.prefix_tokens.unsqueeze(0))
                backward(seed, sync_gradients=sync_gradients, **kwargs)

            with ExitStack() as restore:
                restore.callback(setattr, wrapper, 'backward', backward)
                wrapper.backward = finish
                loss = super().training_step(model, inputs, num_items_in_batch)
            self.prefix_window = self.prefix_tokens = None
            return loss
        loss = super().training_step(model, inputs, num_items_in_batch)
        if self.prefix_window is not None:
            self.prefix_window.collect()
        return loss

    def _prepare_inputs(self, inputs):
        return inputs if 'advantages' in inputs else super()._prepare_inputs(inputs)

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep,
                                          batch_size=None, **kwargs):
        size = min(batch_size or input_ids.size(0), self.args.per_device_train_batch_size)
        return super()._get_per_token_logps_and_entropies(model, input_ids, attention_mask,
            logits_to_keep, batch_size=size, **kwargs)

    def _compute_loss(self, model, inputs):
        inputs = trim_completion_padding(inputs, self.pad_to_multiple_of or 1)
        completion = inputs['completion_ids']
        mask = inputs['completion_mask'] * inputs.get('tool_mask', 1)
        count = inputs['num_items_in_batch'].clamp(min=1)
        policy = self.model.get_base_model() if is_peft_model(self.model) else self.model
        shared = self.model.training and self.prefix_tokens is not None

        def fused_forward(labels=None, **kwargs):
            active = (*mask.nonzero(as_tuple=True), None) if self.importance_sampling_level == 'token' else (slice(None),)
            advantages = inputs['advantages'][active[0]]
            if shared:
                if self.prefix_window is None:
                    self.prefix_window = capture_prefix(policy.base_model.language_model, self.prefix_tokens)
                layout = suffix_layout(inputs['prompt_ids'], inputs['prompt_mask'], completion,
                                       inputs['completion_mask'], self.prefix_tokens.numel())
                layout.predictors = layout.predictors[active]
                hidden = suffix_hidden(policy.base_model, inputs['prompt_ids'], completion, layout,
                                       self.prefix_window.leaves,
                                       **{key: kwargs[key] for key in ('pixel_values', 'image_grid_thw',
                                                                     'mm_token_type_ids') if key in kwargs})
            else:
                hidden = policy.base_model(**kwargs).last_hidden_state[:, -completion.size(1) - 1:-1][active]
            head = policy.get_output_embeddings()
            with maybe_gather_lm_head_ctx(head.weight, head.bias), torch.autocast(hidden.device.type, enabled=False):
                hidden = hidden.to(head.weight.dtype)
                ref = inputs.get('ref_per_token_logps')
                loss, metrics = self.liger_loss(hidden, head.weight, completion[active], mask[active],
                    advantages, bias=head.bias, old_per_token_logps=inputs['old_per_token_logps'][active],
                    ref_per_token_logps=ref[active] if ref is not None else None, num_items_in_batch=count)
                return loss, metrics, completion_entropy_sum(hidden, head.weight, head.bias, mask[active])

        model_inputs = {k: inputs[k] for k in ('pixel_values', 'image_grid_thw', 'mm_token_type_ids',
                                               'token_type_ids') if k in inputs}
        with self.accelerator.autocast():
            loss, metrics, entropy = _ForwardRedirection()(model, policy, fused_forward,
                input_ids=torch.cat((inputs['prompt_ids'], completion), dim=1),
                attention_mask=torch.cat((inputs['prompt_mask'], inputs['completion_mask']), dim=1),
                use_cache=False, **model_inputs)

        mode = 'train' if self.model.training else 'eval'
        tokens = mask.sum()
        totals = torch.stack([tokens, entropy, *(m.detach() * tokens for m in metrics)])
        global_tokens, global_entropy, *metric_totals = self.accelerator.reduce(totals, reduction='sum').tolist()
        means = [total / max(global_tokens, 1) for total in metric_totals]
        if mode == 'train':
            self.entropy_sum += global_entropy
            self.entropy_tokens += global_tokens
        clip_metric = ('clip_ratio/token_mean' if self.importance_sampling_level == 'sequence'
                       else 'clip_ratio/region_mean')
        self._metrics[mode][clip_metric].append(means[-1])
        if self.beta:
            self._metrics[mode]['kl'].append(means[0])
        # Liger clamps after dividing by world size. TRL clamps the global count first.
        scale = count.clamp(min=self.accelerator.num_processes) / count
        if mode == 'train':
            scale = scale * (self.args.steps_per_generation / self.current_gradient_accumulation_steps)
        return loss * scale

    def log(self, logs, start_time=None):
        training_log = 'loss' in logs or 'train_loss' in logs
        if self.rollout_observations and training_log:
            local = torch.tensor([self.rollout_observations], dtype=torch.float64, device=self.accelerator.device)
            observations = self.accelerator.gather(local)
            # Ranks run concurrently in each rollout. Each completion belongs to one training rank.
            seconds = observations[:, :, 0].amax(dim=0).sum().item()
            totals = observations[:, :, 1:].sum(dim=(0, 1))
            usable, count, total, squares = totals[:4].tolist()
            logs['rollout_valid_samples_per_minute'] = 60 * usable / seconds
            if count:
                mean = total / count
                logs['reward_mean'] = mean
                logs['reward_variance'] = max(0., squares / count - mean ** 2)
            first_counts = totals[4:].reshape(-1, 2).tolist()
            for key, (value, count) in zip(self.backend.first_rollout.totals, first_counts, strict=True):
                if count:
                    logs[f'first_rollout/{key}'] = value / count
            self.rollout_observations.clear()
        if training_log:
            engine = self.model_wrapped
            logs['optimizer_updates'] = engine.global_steps - engine.skipped_steps
            if 'loss' in logs:
                logs['optimizer_step_skipped'] = int(not engine.was_step_applied())
        if 'loss' in logs and self.entropy_tokens:
            logs['entropy'] = self.entropy_sum / self.entropy_tokens
            self.entropy_sum = self.entropy_tokens = 0.0
        super().log(logs, start_time)

    def _evaluate(self, trial, ignore_keys_for_eval, skip_scheduler=False):
        from .evaluate import evaluate_checkpoint

        metrics = evaluate_checkpoint(self)
        score = metrics.get('test/chrF++')
        if self.control.should_save and score is not None and (
                self.state.best_metric is None or score > self.state.best_metric):
            self.state.best_global_step, self.state.best_metric = self.state.global_step, score
        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        return metrics

    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)
        self.accelerator.wait_for_everyone()
        if self.is_world_process_zero():
            root = self._get_output_dir(trial=trial)
            for path in sort_checkpoints(root)[:-3]:
                if path != self.state.best_model_checkpoint:
                    rmtree(path)
        self.accelerator.wait_for_everyone()

    def export_adapter(self, output, origin):
        state = self.model_wrapped._zero3_consolidated_16bit_state_dict(exclude_frozen_parameters=True)
        if self.is_world_process_zero():
            output = Path(output)
            output.mkdir(parents=True, exist_ok=True)
            config = self.model.peft_config['default']
            weights = get_peft_model_state_dict(self.model, state_dict=state, save_embedding_layers=False)
            with safe_open(origin / 'adapter_model.safetensors', framework='pt') as initial:
                for name, weight in weights.items():
                    axis = int('.lora_B.' in name)
                    original = initial.get_slice(name)
                    factor = original[:, weight.shape[1]:] if axis else original[weight.shape[0]:]
                    weights[name] = torch.cat((weight, factor.to(weight.dtype)), dim=axis)
            save_file(weights, output / 'adapter_model.safetensors', metadata={'format': 'pt'})
            replace(config, inference_mode=True, init_lora_weights=True, r=2 * config.r,
                lora_alpha=2 * config.lora_alpha, rank_pattern={k: 2 * v for k, v in config.rank_pattern.items()},
                alpha_pattern={k: 2 * v for k, v in config.alpha_pattern.items()}).save_pretrained(output)
            self.processing_class.save_pretrained(output)
        self.accelerator.wait_for_everyone()

    def close(self):
        self.backend.close()


class DAPOSwanLabCallback(SwanLabCallback):
    train_keys = ('loss', 'grad_norm', 'reward_mean', 'reward_variance', 'entropy', 'completions/mean_length',
                  'clip_ratio/region_mean', 'rollout_valid_samples_per_minute', 'optimizer_step_skipped',
                  'optimizer_updates')

    def on_log(self, args, state, control, model=None, logs=None, **kwargs):
        self.setup(args, state, model)
        if not logs or not self._can_log(state):
            return

        metrics = {f'train/{key}': value for key, value in logs.items()
                   if key in self.train_keys or key.startswith('first_rollout/')}
        metrics.update({key: value for key, value in logs.items() if key.startswith('test/')})
        if metrics:
            self._log(metrics, self._get_step(state))

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        # on_log already sent test/* before SwanLab's default evaluation callback adds train/.
        pass


class DAPOStepTiming(TrainerCallback):
    def __init__(self, trainer, stop_after):
        self.trainer, self.stop_after = trainer, stop_after

    def on_train_begin(self, args, state, control, **kwargs):
        self.target = state.global_step + self.stop_after if self.stop_after else None
        if state.global_step:
            # RepeatSampler resumes at the saved update. Align TRL's in-memory
            # generation counter with it so a fresh prompt batch starts on time.
            self.trainer._step = state.global_step * args.gradient_accumulation_steps

    def on_step_end(self, args, state, control, **kwargs):
        trainer = self.trainer
        torch.cuda.synchronize(args.device)
        end = perf_counter()
        stats = {'step_wall_s': end - trainer.step_started, 'rollout_prepare_s': trainer.update_started - trainer.step_started,
                 'policy_update_s': end - trainer.update_started,
                 'policy_peak_allocated_gib': torch.cuda.max_memory_allocated(args.device) / 2**30,
                 'policy_peak_reserved_gib': torch.cuda.max_memory_reserved(args.device) / 2**30}
        values = torch.tensor([list(stats.values())], device=args.device)
        for key, value in zip(stats, trainer.accelerator.gather(values).amax(dim=0).tolist()):
            trainer._metrics['train'][key].append(value)
        trainer.step_started = trainer.update_started = None
        engine = trainer.model_wrapped
        if not engine.was_step_applied():
            control.should_log = True
            if state.is_world_process_zero:
                logging.getLogger(__name__).warning('optimizer step=%d skipped due to non-finite gradients '
                                                    'skipped_total=%d', state.global_step, engine.skipped_steps)
        eval_steps = trainer.backend.config['evaluation']['steps']
        evaluate_now = (state.global_step in eval_steps if isinstance(eval_steps, list)
                        else state.global_step % eval_steps == 0)
        if evaluate_now:
            control.should_evaluate = True
        if self.target is not None:
            control.should_save = True
            if state.global_step >= self.target:
                control.should_training_stop = True
