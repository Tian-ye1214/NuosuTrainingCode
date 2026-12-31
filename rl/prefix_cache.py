import torch


def share_prefix(engine, prefix, generate, window):
    """Hold a hybrid vLLM prefix and fork its writable last page on each worker."""
    core = engine.llm_engine.engine_core.engine_core
    scheduler = core.scheduler
    manager = scheduler.kv_cache_manager
    runner = core.model_executor.driver_worker.worker.model_runner
    size, length = scheduler.block_size, len(prefix)
    full, tail = divmod(length, size)
    pages = []
    free = manager.free

    def retain(request):
        if request.is_finished():
            pages.extend(manager.get_blocks(request.request_id).blocks)
            window.callback(free, request)
        else:
            free(request)

    window.callback(setattr, manager, 'free', free)
    manager.free = retain
    generate(engine, [{'prompt_token_ids': prefix}], n=1, seed=0, max_tokens=1, logprobs=False, greedy=True)
    manager.free = free
    if not tail:
        return
    complete = manager.create_kv_cache_blocks(tuple(group[:full] for group in pages))
    lookup, split, update = manager.get_computed_blocks, scheduler._mamba_block_aligned_split, runner._update_states

    def match(request):
        blocks, hit = lookup(request)
        if hit < length < request.num_tokens and request.prompt_token_ids[:length] == prefix:
            return complete, length
        return blocks, hit

    def align(request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0):
        position = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
        if length <= position < (full + 1) * size:
            # Resume the 64-token Gated DeltaNet chunk grid before crossing the writable page.
            boundary = min((length + 63) // 64 * 64, (full + 1) * size)
            return min(num_new_tokens, (boundary if position < boundary else (full + 1) * size) - position)
        return split(request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)

    def restore_tail(batch):
        deferred = update(batch)
        ids = [req.req_id for req in batch.scheduled_new_reqs]
        ids.extend(batch.scheduled_cached_reqs.resumed_req_ids)
        tables = [req.block_ids for key in ids if (req := runner.requests[key]).num_computed_tokens == length]
        if tables:
            for i, group in enumerate(runner.kv_cache_config.kv_cache_groups):
                kernel = runner._init_kernel_block_sizes[i]
                ratio, count = size // kernel, (tail + kernel - 1) // kernel
                source = pages[i][full].block_id * ratio
                targets = torch.tensor([table[i][full] for table in tables], device=runner.device)
                slots = targets[:, None] * ratio + torch.arange(count, device=runner.device)
                for name in group.layer_names:
                    for state in runner.compilation_config.static_forward_context[name].kv_cache:
                        state[slots] = state[source:source + count].clone()
        return deferred

    for obj, name, original, replacement in ((manager, 'get_computed_blocks', lookup, match),
            (scheduler, '_mamba_block_aligned_split', split, align), (runner, '_update_states', update, restore_tail)):
        window.callback(setattr, obj, name, original)
        setattr(obj, name, replacement)
