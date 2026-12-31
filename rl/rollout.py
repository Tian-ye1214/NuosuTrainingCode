import logging
import os
import random
import sys
from collections import defaultdict
from contextlib import ExitStack
from functools import cached_property, lru_cache, partial
from time import perf_counter, perf_counter_ns

from tqdm import tqdm

from qwen_lora.config import sampling_parameters
from qwen_lora.runtime import inference_topologies
from .console import write_dialogue
from .data import MAX_DAPO_SAMPLING_ROUNDS, iter_source
from .rewards import FirstRolloutMetrics, decode_completions, score
from .rollout_queue import RolloutQueue

VISION_WORKSPACE_GIB = 2
logger = logging.getLogger(__name__)


def sampling_stratum(row):
    task, direction = row['task'], row.get('direction')
    meta = row.get('meta') or row
    if task == 'ocr':
        return task, direction, meta['mode']
    if task == 'translation':
        return task, direction, bool(meta.get('long_sentence'))
    return task, direction


def rollout_reward(completions, rollout_reward, **kwargs):
    return rollout_reward


def effective_group(answer_rewards):
    return len({value for value in answer_rewards if value is not None}) > 1


class ReplicaRequests:
    """vLLM request IDs are local to each TP rank. Only its leader scores and sends events."""

    def __init__(self, backend, engine, n, leader):
        self.backend, self.engine, self.n, self.leader = backend, engine, n, leader
        self.llm = engine.llm_engine
        self.processor = self.llm.output_processor
        self.scheduler = self.llm.engine_core.engine_core.scheduler
        self.handles, self.tickets = {}, {}
        self.awaiting_start, self.started, self.answers = {}, {}, {}
        self.peak = 0

    def submit(self, requests, params):
        if not requests:
            return
        prompts = self.backend.requests([r.row['prompt'] for r in requests],
                                        [r.row.get('images') or [] for r in requests])
        ids = self.engine.enqueue(prompts, [params[r.attempt - 1] for r in requests], use_tqdm=False)
        states = self.processor.parent_requests if self.n > 1 else self.processor.request_states
        for r, native in zip(requests, ids, strict=True):
            state = states[native]
            self.handles[r.ticket] = native, state.external_req_id
            if self.leader:
                self.tickets[state.external_req_id] = r.ticket
                if r.attempt > 1:
                    children = state.child_requests if self.n > 1 else (native,)
                    self.awaiting_start[r.ticket] = [self.scheduler.requests[k] for k in children]

    def step(self, queue):
        tick_us = perf_counter_ns() // 1000
        outputs = self.llm.step()
        events = []
        if self.leader:
            self.peak = max(self.peak, len(self.scheduler.running))
            for ticket, children in list(self.awaiting_start.items()):
                if any(child.num_computed_tokens for child in children):
                    self.started[ticket] = tick_us
                    del self.awaiting_start[ticket]
            for output in outputs:
                if output.finished:
                    ticket = self.tickets.pop(output.request_id)
                    self.answers[ticket] = self.backend.score_group(queue.requests[ticket].row, output)
                    _, _, choices, signal = self.answers[ticket]
                    events.append((ticket, int(signal), sum(len(ids) for ids, _, _ in choices),
                                   self.started.pop(ticket, tick_us), perf_counter_ns() // 1000))
        return events

    def cancel(self, requests):
        ids, partial_tokens = [], 0
        for r in requests:
            self.answers.pop(r.ticket, None)
            if r.ticket in self.handles:
                native, external = self.handles.pop(r.ticket)
                if self.leader:
                    self.tickets.pop(external)
                    self.awaiting_start.pop(r.ticket, None)
                    self.started.pop(r.ticket, None)
                    if self.n > 1:
                        parent = self.processor.parent_requests[native]
                        partial_tokens += sum(len(item.token_ids) for item in parent.output_aggregator if item is not None)
                        children = parent.child_requests
                    else:
                        children = (native,)
                    partial_tokens += sum(self.processor.request_states[c].detokenizer.num_output_tokens() for c in children)
                ids.append(native)
        if ids:
            self.llm.abort_request(ids, internal=True)
        return partial_tokens


class RolloutBackend:
    def __init__(self, config):
        self.config = config
        self.sampling = sampling_parameters(config['rollout'])
        self.data_parallel_size = config['rollout'].get('data_parallel_size', 1)
        self.template_kwargs = config['data']['chat_template_kwargs']
        self.attempted = set()
        self.first_question_ids = set()
        self.show_example = False
        self.step = None
        self.batch = None
        self.window, self.engine = ExitStack(), None

    def bind(self, trainer):
        self.trainer = trainer
        self.accelerator = trainer.accelerator
        self.encode_system = lru_cache(maxsize=16)(partial(trainer._tokenizer.encode, add_special_tokens=False))
        prefix = trainer._tokenizer.apply_chat_template([{'role': 'user', 'content': '题目'}],
            tokenize=False, add_generation_prompt=True, **self.template_kwargs)
        self.think_prefilled = prefix.rstrip().endswith('<think>')

    def main_call(self, function):
        if self.accelerator.num_processes == 1:
            return function()
        from torch.distributed import group
        from torch.distributed.collective_utils import broadcast
        return broadcast(function, pg=group.WORLD)

    @cached_property
    def shared_engine(self):
        from qwen_lora.training import shared_generation_phase

        rollout = self.config['rollout']
        text = self.trainer.model.config.text_config.to_dict()
        cards = self.accelerator.num_processes
        dp = self.data_parallel_size
        if dp < 1 or cards % dp:
            sys.exit('data_parallel_size 必须整除可见卡数。')
        layouts = inference_topologies(text, cards // dp)
        tp, pp = layouts[0]
        if 'tensor_parallel_size' in rollout:
            layout = next((shape for shape in layouts if shape[0] == rollout['tensor_parallel_size']), None)
            if layout is None:
                sys.exit('tensor_parallel_size 与当前模型和可见卡数不匹配。')
            tp, pp = layout
        if dp > 1 and pp > 1:
            sys.exit('多副本 rollout 需要每个副本使用一组完整的 TP 卡。')
        if self.accelerator.process_index == 0:
            logger.info('vLLM 共享权重使用 TP%d×DP%d×PP%d', tp, dp, pp)
        path = self.config['model']['path']
        options = dict(model=path, tokenizer=path, dtype='bfloat16', distributed_executor_backend='external_launcher',
            load_format='training_shared', tensor_parallel_size=tp, data_parallel_size=dp, pipeline_parallel_size=pp,
            attention_backend='FLASH_ATTN',
            max_num_seqs=rollout['max_num_seqs'], max_num_batched_tokens=rollout['max_num_batched_tokens'],
            max_model_len=rollout['max_model_len'], block_size=rollout['block_size'],
            gpu_memory_utilization=1.0, mamba_cache_mode='align', enable_prefix_caching=True,
            logprobs_mode='raw_logprobs', generation_config='vllm', seed=self.trainer.args.seed,
            enable_chunked_prefill=True, async_scheduling=False, limit_mm_per_prompt={'image': 0, 'video': 0},
            enable_mm_embeds=True, disable_log_stats=True)
        if pp > 1:
            # The last stage sends results keyed by IDs shared by every scheduler.
            os.environ['VLLM_DISABLE_REQUEST_ID_RANDOMIZATION'] = '1'
            from .pipeline import PipelineExecutor, PipelineScheduler

            options.update(distributed_executor_backend=PipelineExecutor, scheduler_cls=PipelineScheduler)
        return shared_generation_phase(self.trainer.model_wrapped, options, kv_cache_target_gib=float('inf'),
            memory_reserve_gib=VISION_WORKSPACE_GIB if dp > 1 else 0, release_fused_storage=True)

    def generation_phase(self):
        phase, _ = self.shared_engine
        return phase()

    @cached_property
    def prefix_ids(self):
        system, tokenizer = self.trainer.system_prompt, self.trainer._tokenizer
        if not system:
            return []
        def encode(content):
            messages = [{'role': 'system', 'content': content}, {'role': 'user', 'content': ''}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, **self.template_kwargs)
            return self.encode_system(text.rsplit('<|im_start|>user\n', 1)[0])
        ids = encode(system)
        prompts = (row['prompt'] for row in iter_source(self.config['data']['train_file']))
        if any(isinstance(p, list) and p[0]['role'] == 'system' for p in prompts):
            return os.path.commonprefix([ids, encode(system + '\n\n附加要求')])
        return ids

    def image_features(self, sources):
        import torch
        from transformers.vision_utils import (get_vision_attention_seqlens, get_vision_interpolation_indices_and_weights,
                                              get_vision_position_ids)

        visual = self.trainer.model.get_base_model().model.visual

        def encode():
            inputs = self.trainer.processing_class.image_processor(images=sources, return_tensors='pt')
            grid = inputs.image_grid_thw
            indices, weights = get_vision_interpolation_indices_and_weights(
                grid, visual.num_grid_per_side, visual.interpolation_mode, visual.interpolation_align_corners,
                visual.spatial_merge_size)
            positions = get_vision_position_ids(grid, visual.spatial_merge_size)
            cu, longest = get_vision_attention_seqlens(grid, visual.config)
            device = visual.device
            if device.type == 'cuda' and torch.cuda.mem_get_info(device)[0] < VISION_WORKSPACE_GIB * 2**30:
                torch.cuda.empty_cache()
            with torch.inference_mode():
                features = visual(inputs.pixel_values.to(device, visual.dtype), grid_thw=grid.to(device),
                    interp_indices=indices.to(device), interp_weights=weights.to(device),
                    position_ids=positions.to(device), cu_seqlens=cu.to(device), max_seqlen=longest).pooler_output
            return {'image_embeds': features.cpu(), 'image_grid_thw': grid}

        if self.data_parallel_size > 1:
            from vllm.distributed.parallel_state import get_tp_group
            group = get_tp_group()
            return group.broadcast_object(encode() if group.is_first_rank else None)
        return encode()

    def requests(self, messages, images, *, testing=False):
        from trl.data_utils import prepare_multimodal_messages

        tokenizer = self.trainer._tokenizer
        template = {'enable_thinking': False} if testing else self.template_kwargs
        requests = []
        for prompt, sources in zip(messages, images):
            if sources and all(isinstance(message['content'], str) for message in prompt):
                prompt = prepare_multimodal_messages(prompt, sources)
            text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, **template)
            # The Qwen role token starts a new tokenization segment after the shared system prompt.
            header, marker, suffix = text.partition('<|im_start|>user\n')
            if marker:
                ids = self.encode_system(header) + tokenizer.encode(marker + suffix, add_special_tokens=False)
            else:
                ids = tokenizer.encode(text, add_special_tokens=False)
            request = {'prompt_token_ids': ids}
            length = len(ids)
            if sources:
                features = self.image_features(sources)
                request['multi_modal_data'] = {'image': features}
                length += len(features['image_embeds']) - len(sources)
            if length > self.config['data']['max_prompt_length']:
                sys.exit(f'提示词长度 {length} 超过 max_prompt_length。')
            requests.append(request)
        return requests

    def sampling_params(self, *, n, seed, max_tokens, logprobs, greedy=False):
        from vllm import SamplingParams

        sampling = {'temperature': 0.0} if greedy else self.sampling
        return SamplingParams(**sampling, n=n, seed=seed, max_tokens=max_tokens,
            stop_token_ids=list(self.trainer.eos_token_ids), logprobs=0 if logprobs else None,
            detokenize=False)

    def generate(self, engine, requests, *, n, seed, max_tokens, logprobs, greedy=False):
        params = self.sampling_params(n=n, seed=seed, max_tokens=max_tokens, logprobs=logprobs, greedy=greedy)
        outputs = engine.generate(requests, params, use_tqdm=False)
        core = engine.llm_engine.engine_core.engine_core
        if core.batch_queue is not None:
            while core.batch_queue or core.scheduler.has_requests():
                core.step_fn()
        return outputs

    def generate_rows(self, engine, rows, collect, *, n, seed, max_tokens, testing=False):
        """Run whole prompt groups on each replica and return results in input order."""
        from torch import distributed as dist
        from vllm.distributed.parallel_state import get_world_group

        dp = self.data_parallel_size
        world = self.accelerator.num_processes
        replica_width = world // dp
        replica, worker = divmod(self.accelerator.process_index, replica_width)
        local_rows = rows[replica::dp]
        packed = []
        if local_rows:
            requests = self.requests([row['prompt'] for row in local_rows],
                                     [row.get('images') or [] for row in local_rows], testing=testing)
            outputs = self.generate(engine, requests, n=n, seed=seed, max_tokens=max_tokens,
                                    logprobs=True, greedy=testing)
            if worker == 0:
                packed = [collect(row, output) for row, output in zip(local_rows, outputs, strict=True)]
            del outputs, requests
        else:
            # Other replicas can still be decoding the last DAPO replacements.
            while engine.llm_engine.has_unfinished_requests():
                engine.llm_engine.step()
        if world == 1:
            return packed
        shards = [None] * world
        dist.all_gather_object(shards, packed, group=get_world_group().cpu_group)
        leaders = shards[::replica_width]
        return [leaders[i % dp][i // dp] for i in range(len(rows))]

    def score_group(self, row, output):
        trainer = self.trainer
        choices = sorted(output.outputs, key=lambda choice: choice.index)
        tokens = [list(choice.token_ids) for choice in choices]
        texts = decode_completions(trainer._tokenizer, tokens, trainer.eos_token_ids)
        if self.show_example:
            reply = '<think>\n' + texts[0] if self.think_prefilled else texts[0]
            write_dialogue(row['prompt'], reply)
            self.show_example = False
        completions, scores = [], []
        for ids, text, choice in zip(tokens, texts, choices):
            result = score(text, row['task'], row['answer'], row.get('masked_text'), choice.finish_reason,
                           direction=row.get('direction'), references=row.get('references'),
                           meta=row.get('meta'), think_prefilled=self.think_prefilled, prompt=row['prompt'])
            logprobs = [values[token].logprob for token, values in zip(ids, choice.logprobs, strict=True)]
            completions.append((ids, logprobs, result.reward))
            scores.append(result)
        if row.get('id') in self.first_question_ids:
            self.first_rollout.record(row['task'], scores)
        informative = effective_group(s.answer_reward for s in scores)
        prompt = list(output.prompt_token_ids)
        prefix_length = len(self.prefix_ids) if prompt[:len(self.prefix_ids)] == self.prefix_ids else 0
        return prefix_length, prompt[prefix_length:], completions, informative

    @cached_property
    def strata(self):
        dataset = self.trainer.train_dataset.with_format(None)
        columns = dataset.select_columns(['id', 'task', 'direction', 'mode', 'long_sentence'])
        strata = defaultdict(list)
        for index, row in enumerate(columns):
            strata[sampling_stratum(row)].append((row['id'], index))
        return strata

    def replacement_index(self, row, pools, rng):
        stratum = sampling_stratum(row)
        if stratum not in pools:
            pool = self.strata[stratum].copy()
            rng.shuffle(pool)
            pools[stratum] = iter(pool)
        return next((i for key, i in pools[stratum] if key not in self.attempted), None)

    def select_groups(self, engine, questions, n):
        trainer = self.trainer
        rng = random.Random(trainer.args.seed + trainer.state.global_step)
        pending = dict(enumerate(questions))
        selected, pools = {}, {}
        progress = tqdm(total=len(questions), desc=f'Rollout step {trainer.state.global_step}',
                        unit='题', mininterval=60, disable=self.accelerator.process_index != 0)
        for round_index in range(MAX_DAPO_SAMPLING_ROUNDS):
            self.attempted.update(row['id'] for row in pending.values())
            outputs = self.generate_rows(engine, list(pending.values()), self.score_group, n=n,
                                         seed=rng.randrange(2**31 - n), max_tokens=trainer.max_completion_length)
            replacements = {}
            for (slot, row), group in zip(pending.items(), outputs, strict=True):
                selected[slot] = (row, *group)
                if not group[-1]:
                    candidate = self.replacement_index(row, pools, rng)
                    if candidate is not None:
                        replacements[slot] = trainer.train_dataset[candidate]
            remaining = len(replacements) if round_index + 1 < MAX_DAPO_SAMPLING_ROUNDS else 0
            progress.update(len(pending) - remaining)
            pending = replacements
            if not pending:
                break
        progress.close()
        return [selected[slot] for slot in range(len(questions))]

    def distribute_groups(self, rows, results, n, rank_batch, group):
        from torch import distributed as dist

        world, rank = self.accelerator.num_processes, self.accelerator.process_index
        width = world // self.data_parallel_size
        partitions = [[] for _ in range(world)]
        for slot, result in results.items():
            first, last = slot * n // rank_batch, ((slot + 1) * n - 1) // rank_batch
            for target in range(first, last + 1):
                partitions[target].append((slot, result))
        local = {}
        for leader in range(0, world, width):
            inbox = [None]
            dist.scatter_object_list(inbox, partitions if rank == leader else None, src=leader, group=group)
            for slot, result in inbox[0]:
                local[slot] = (rows[slot], *result)
        return local

    def stream_groups(self, engine, questions, n, rank_batch):
        """Resolve each group on completion, then refill or cancel during the next scheduler tick."""
        import torch
        from torch import distributed as dist
        from vllm.distributed.parallel_state import get_world_group

        trainer = self.trainer
        dp, rank = self.data_parallel_size, self.accelerator.process_index
        replica, worker = divmod(rank, self.accelerator.num_processes // dp)
        group = get_world_group().cpu_group
        rng = random.Random(trainer.args.seed + trainer.state.global_step)
        params = [self.sampling_params(n=n, seed=rng.randrange(2**31 - n), max_tokens=trainer.max_completion_length,
                                      logprobs=True) for _ in range(MAX_DAPO_SAMPLING_ROUNDS)]
        self.attempted.update(row['id'] for row in questions)
        pools = {}

        def draw(row):
            index = self.replacement_index(row, pools, rng)
            return trainer.train_dataset[index] if index is not None else None

        config = self.config['rollout']
        queue = RolloutQueue(questions, [sampling_stratum(row) for row in questions], draw, self.attempted,
                             len(params), min(dp, config.get('tail_lookahead', 1)), config['max_num_seqs'], n)
        local = ReplicaRequests(self, engine, n, worker == 0)
        count = len(questions)
        control = torch.zeros((2, dp), dtype=torch.int32, device='cpu')
        results, finished = {}, []
        ticks = dummy = 0
        started = perf_counter()
        progress = tqdm(total=count, desc=f'Rollout step {trainer.state.global_step}',
                        unit='题', mininterval=60, disable=rank != 0)
        while queue.required:
            control.zero_()
            if worker == 0:
                control[0, replica] = local.llm.get_num_unfinished_requests()
                control[1, replica] = len(finished)
            dist.all_reduce(control, group=group)
            loads, counts = control.tolist()
            if sum(counts):
                # One packed event exchange for all groups that finished in this engine tick.
                report = torch.zeros((sum(counts), 5), dtype=torch.int64, device='cpu')
                if finished:
                    start = sum(counts[:replica])
                    report[start:start + len(finished)] = torch.tensor(finished, dtype=torch.int64, device='cpu')
                dist.all_reduce(report, group=group)
                events = report.tolist()
                for ticket, *_ in events:
                    local.handles.pop(ticket, None)
                accepted, rejected, unused = queue.complete(events)
                progress.update(len(accepted))
                for slot, ticket in accepted:
                    if ticket in local.answers:
                        results[slot] = local.answers.pop(ticket)
                for ticket in rejected:
                    local.answers.pop(ticket, None)
                partial = local.cancel(unused)
                if any(req.informative is None for req in unused):
                    # Aborting a parent removes just its remaining children; read the new per-replica loads.
                    after = torch.zeros(dp + 1, dtype=torch.int64, device='cpu')
                    if worker == 0:
                        after[replica] = local.llm.get_num_unfinished_requests()
                        after[-1] = partial
                    dist.all_reduce(after, group=group)
                    *loads, discarded_tokens = after.tolist()
                    queue.tokens += discarded_tokens
                    queue.extra_tokens += discarded_tokens
            finished = []
            outgoing = queue.dispatch(loads)
            local.submit(outgoing[replica], params)
            if queue.required:
                ticks += 1
                if loads[replica]:
                    finished = local.step(queue)
                else:
                    dummy += 1
                    local.llm.engine_core.execute_dummy_batch()
        progress.close()
        self.last_rollout_stats = queue.metrics(perf_counter() - started)
        if rank == 0:
            logger.info('rollout scheduling %s', self.last_rollout_stats)
        if worker == 0:
            logger.info('rollout step=%d replica=%d peak_running_seqs=%d dummy_steps=%d engine_steps=%d',
                        trainer.state.global_step, replica, local.peak, dummy, ticks)
        if queue.informative:
            return self.distribute_groups(queue.rows, results, n, rank_batch, group), True
        return {}, False

    def prepare(self, repeated):
        from accelerate.utils import gather_object

        step = self.trainer.state.global_step
        if self.step != step:
            self.window.close()
            self.attempted.clear()
            self.step = step
        n = self.trainer.num_generations
        start = self.accelerator.process_index * len(repeated)
        questions = gather_object(repeated[(-start) % n::n])
        self.show_example = self.accelerator.process_index == 0 and not self.trainer.log_completions
        # Replacement sampling excludes these IDs. Only the owning replica scores each initial group.
        self.first_question_ids = {row['id'] for row in questions}
        self.first_rollout = FirstRolloutMetrics(n)
        if self.engine is None:
            from .prefix_cache import share_prefix
            self.engine = self.window.enter_context(self.generation_phase())
            self.window.callback(setattr, self, 'engine', None)
            if self.prefix_ids:
                share_prefix(self.engine, self.prefix_ids, self.generate, self.window)
        started = perf_counter()
        if self.data_parallel_size > 1:
            selected, has_signal = self.stream_groups(self.engine, questions, n, len(repeated))
        else:
            selected = self.select_groups(self.engine, questions, n)
            has_signal = any(group[-1] for group in selected)
        self.rollout_seconds = perf_counter() - started
        self.first_question_ids.clear()
        if not has_signal:
            self.batch = None
            return repeated, False
        self.window.close()
        records, batch = [], defaultdict(list)
        end = start + len(repeated)
        for slot in range(start // n, (end + n - 1) // n):
            row, prefix_length, suffix, completions, informative = selected[slot]
            prompt = self.prefix_ids[:prefix_length] + suffix
            local = completions[max(0, start - slot * n):min(n, end - slot * n)]
            for ids, logprobs, reward in local:
                records.append(dict(row))
                batch['prompt_ids'].append(prompt)
                batch['completion_ids'].append(ids)
                batch['logprobs'].append(logprobs)
                batch['rollout_reward'].append(reward)
                batch['env_mask'].append([int(informative and reward is not None)] * len(ids))
        self.batch = dict(batch)
        return records, has_signal

    def __call__(self, prompts, trainer):
        batch, self.batch = self.batch, None
        return batch

    def close(self):
        self.window.__exit__(*sys.exc_info())
        engine = self.__dict__.pop('shared_engine', None)
        if engine is not None:
            engine[1]()
