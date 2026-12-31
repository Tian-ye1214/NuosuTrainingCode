"""GPU parameter sharding, fused AdamW and local CPU affinity for training."""
import ctypes
import fcntl
import hashlib
import json
import os
import shutil
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path


def visible_gpu_count():
    import torch

    return torch.cuda.device_count()


def torchrun_command(*args):
    cards = visible_gpu_count()
    print(f'使用全部 {cards} 张可见卡', flush=True)
    return [sys.executable, '-m', 'torch.distributed.run', '--standalone',
            f'--nproc-per-node={cards}', *args]


def local_model_path(path):
    """Stage model files with sequential reads before mapping them on local disk."""
    source = Path(path).resolve()
    root = Path(os.environ.get('NUOSU_MODEL_CACHE', '/tmp/nuosu-model-cache')).resolve()
    if source.is_relative_to(root):
        return str(source)
    files = sorted(p for p in source.iterdir() if p.is_file() and
        p.suffix in ('.safetensors', '.json', '.jinja', '.txt', '.model', '.tiktoken'))
    identity = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    digest = hashlib.sha256(json.dumps([str(source), identity]).encode()).hexdigest()[:16]
    destination = root / f'{source.name}-{digest}'
    destination.mkdir(parents=True, exist_ok=True)
    with (root / f'{digest}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for item in files:
            target = destination / item.name
            if target.is_file() and target.stat().st_size == item.stat().st_size:
                continue
            temporary = target.with_name(target.name + '.partial')
            shutil.copyfile(item, temporary)
            temporary.replace(target)
    return str(destination)


def generation_block_size(model_path, world_size, prefix_length):
    text = json.loads((Path(model_path) / 'config.json').read_text())['text_config']
    keys = text['linear_num_key_heads'] // world_size
    values = text['linear_num_value_heads'] // world_size
    key_dim, value_dim = text['linear_key_head_dim'], text['linear_value_head_dim']
    convolution = (2 * keys * key_dim + values * value_dim) * (text['linear_conv_kernel_dim'] - 1) * 2
    state = values * key_dim * value_dim * 4 + convolution
    attention = 2 * max(1, text['num_key_value_heads'] // world_size) * text['head_dim'] * 2
    minimum = ((state + 64 * attention - 1) // (64 * attention)) * 64
    return min(range(minimum, 2 * minimum + 1, 64), key=lambda block: (prefix_length % block, block))


def inference_topologies(text, cards):
    heads = ('num_attention_heads', 'linear_num_key_heads', 'linear_num_value_heads')
    kv = text['num_key_value_heads']
    return [(tp, cards // tp) for tp in range(cards, 0, -1)
            if cards % tp == 0 and cards // tp <= text['num_hidden_layers']
            and all(text[name] % tp == 0 for name in heads if name in text)
            and max(kv, tp) % min(kv, tp) == 0]


def qwen3_vl_8b(text):
    return (text.get('model_type') == 'qwen3_vl_text' and text['hidden_size'] == 4096
            and text['num_hidden_layers'] == 36)


def generation_options(cfg, data):
    model_path = local_model_path(cfg.model.path)
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    text = json.loads((Path(model_path) / 'config.json').read_text())['text_config']
    hybrid = 'linear_num_key_heads' in text
    tp, replicas = inference_topologies(text, world_size)[0]
    large = hybrid and text['hidden_size'] >= 5120
    pp = replicas if large or cfg.evaluation.single_replica else 1
    ev = cfg.evaluation
    options = dict(model=model_path, tokenizer=model_path, dtype='bfloat16',
        distributed_executor_backend='external_launcher', load_format='training_shared',
        tensor_parallel_size=tp, pipeline_parallel_size=pp, data_parallel_size=replicas // pp,
        max_num_seqs=min(64, ev.batch_size) if large else ev.batch_size,
        max_num_batched_tokens=min(8192, ev.max_num_batched_tokens) if large else ev.max_num_batched_tokens,
        kv_cache_memory_bytes=None, gpu_memory_utilization=0.1,
        max_model_len=len(data['prefix_ids']) + max(len(s['prompt_ids']) for s in data['samples']) + data['max_tokens'],
        generation_config='vllm', logprobs_mode='raw_logprobs', seed=cfg.data.seed, enable_prefix_caching=True,
        enable_chunked_prefill=True, enable_sleep_mode=False, enable_lora=False, async_scheduling=ev.async_scheduling and pp == 1,
        limit_mm_per_prompt=dict(image=0, video=0),
        enable_mm_embeds=any(s.get('image_cache_paths') for s in data['samples']))
    if qwen3_vl_8b(text):
        options['attention_config'] = {'backend': 'TRITON_ATTN'}
    if hybrid:
        options.update(mamba_cache_mode='align', block_size=generation_block_size(model_path, tp, len(data['prefix_ids'])))
    return options


def configure_compile(cfg=None):
    """Tune projection kernels and preserve eager BF16 rounding."""
    import torch._dynamo
    from torch._inductor import config
    table = os.environ.get('NUOSU_GEMM_TABLE')
    if table:
        # TunableOp validates the PyTorch, ROCm and BLAS versions on read.
        tunable = torch.cuda.tunable
        tunable.tuning_enable(False)
        tunable.record_untuned_enable(False)
        tunable.set_filename(table)
        tunable.enable(tunable.read_file(table))
    # Keep the vendor LLVM compatibility hook in the compiling process.
    config.compile_threads = 1
    torch._dynamo.config.recompile_limit = 64
    tune = cfg is not None and cfg.optimization.gemm_backends != 'ATEN'
    config.max_autotune = tune
    config.max_autotune_gemm = tune
    config.max_autotune_gemm_backends = cfg.optimization.gemm_backends if cfg else 'ATEN'
    config.autotune_num_choices_displayed = 0
    # Keep eager BF16 rounding at every fused operator boundary.
    config.emulate_precision_casts = True
    config.triton.cudagraphs = False


def configure_allocator(cfg):
    """Reclaim idle blocks before native GPU contexts exhaust physical VRAM."""
    import torch
    torch.cuda.memory._set_allocator_settings(
        f'max_split_size_mb:{cfg.training.allocator_max_split_size_mb},'
        'garbage_collection_threshold:0.96')
    # Leave room for native contexts so GC runs before a full allocator retry.
    torch.cuda.set_per_process_memory_fraction(0.98)


def preserve_frozen_parameters(optimizer, parameters):
    """Keep full frozen weights across the ZeRO-3 optimizer step."""
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    coordinator = optimizer.parameter_offload.get_param_coordinator()
    release_key = '_PartitionedParameterCoordinator__params_to_release'
    release_set = getattr(coordinator, release_key)
    resident_ids = frozenset(p.ds_id for p in parameters)

    # Warmup can have memoized release sets before these weights were marked persistent.
    def releasable(*args):
        return release_set(*args) - resident_ids

    setattr(coordinator, release_key, releasable)
    native_step = optimizer.step

    def step(*args, **kwargs):
        # Keep the frozen tensors alive while ZeRO partitions parameters for Adam.
        # Restore the full tensors from their saved local references after the step.
        storage = [(p, p.data) for p in parameters if p.ds_status == ZeroParamStatus.AVAILABLE]
        result = native_step(*args, **kwargs)
        for parameter, data in storage:
            if parameter.ds_status == ZeroParamStatus.NOT_AVAILABLE:
                parameter.data = data
                parameter.ds_status = ZeroParamStatus.AVAILABLE
        return result

    optimizer.step = step


def deepspeed_config(cfg):
    world_size=int(os.environ.get('WORLD_SIZE','1'))
    stage = 2 if cfg.distributed.backend == 'zero2' else 3
    bucket = cfg.distributed.bucket_mib
    if bucket is None and stage == 3 and world_size == 6 and cfg.fixed_sft and cfg.finetuning_type == 'full':
        text = json.loads((Path(cfg.model.path) / 'config.json').read_text())['text_config']
        if qwen3_vl_8b(text) and not cfg.vocab.added_tokens:
            bucket = 32
    elements = (bucket or 64) * 2**19
    hpz_size = max(n for n in range(1, min(world_size, cfg.distributed.zero_hpz_partition_size) + 1)
                   if world_size % n == 0)
    # A second shard across the same ranks duplicates storage without reducing communication.
    if hpz_size == world_size:
        hpz_size = 1
    zero = {'stage':stage,'overlap_comm':True,'contiguous_gradients':True,
            'reduce_scatter':True,'reduce_bucket_size':elements,'allgather_bucket_size':elements}
    if stage == 3:
        zero.update(zero_hpz_partition_size=hpz_size, stage3_prefetch_bucket_size=elements,
            stage3_param_persistence_threshold=0,
            stage3_max_reuse_distance=0,
            stage3_gather_16bit_weights_on_model_save=False)
        if cfg.distributed.zero3_tuned:
            zero.update(stage3_param_persistence_threshold=524288,
                stage3_model_persistence_threshold=128*2**20,
                stage3_module_granularity_threshold=0)
            if cfg.finetuning_type == 'full':
                # Reuse nearby projections between checkpoint recomputation and backward.
                zero.update(stage3_prefetch_bucket_size=2 * elements,
                            stage3_max_reuse_distance=256*2**20)
        if cfg.distributed.prefetch_mib:
            zero['stage3_prefetch_bucket_size'] = cfg.distributed.prefetch_mib * 2**19
    micro_batch = cfg.training.per_device_train_batch_size or 1
    return {'train_micro_batch_size_per_gpu':micro_batch,
        'train_batch_size':world_size*micro_batch*cfg.training.gradient_accumulation_steps,
        'gradient_accumulation_steps':cfg.training.gradient_accumulation_steps,
        'gradient_clipping':cfg.training.max_grad_norm,
        'bf16':{'enabled':True},'fp16':{'enabled':False},
        'zero_allow_untested_optimizer':True,
        'communication_data_type':'fp32',
        'zero_optimization':zero}


@contextmanager
def zero3_evaluation_stream(engine):
    """Run ZeRO-3 evaluation all-gathers on the default DTK stream."""
    if engine.zero_optimization_stage() != 3:
        yield
        return
    offload = getattr(engine.optimizer, 'parameter_offload', engine.optimizer)
    coordinator = offload.get_param_coordinator()
    key = '_PartitionedParameterCoordinator__allgather_stream'
    import torch
    previous, default = getattr(coordinator, key), torch.cuda.default_stream()
    torch.cuda.synchronize()
    with ExitStack() as restore:
        setattr(coordinator, key, default)
        restore.callback(setattr, coordinator, key, previous)
        restore.callback(torch.cuda.synchronize)
        yield


def gpu_sysfs_path(local_rank):
    library=ctypes.CDLL('/opt/dtk/lib/libamdhip64.so')
    address=ctypes.create_string_buffer(64)
    library.hipDeviceGetPCIBusId(address,len(address),int(local_rank))
    return Path('/sys/bus/pci/devices')/address.value.decode().lower()


def apply_numa_affinity(local_rank):
    path = gpu_sysfs_path(local_rank)
    node = int((path / 'numa_node').read_text())
    if node < 0:
        return {'enabled': False, 'reason': 'No NUMA node reported'}
    cpus = set()
    for group in Path(f'/sys/devices/system/node/node{node}/cpulist').read_text().strip().split(','):
        ends = [int(x) for x in group.split('-')]
        cpus.update(range(ends[0], ends[-1] + 1))
    cpus &= os.sched_getaffinity(0)
    if cpus:
        os.sched_setaffinity(0, cpus)
    return {'enabled': bool(cpus), 'numa_node': node, 'cpus': sorted(cpus)}
