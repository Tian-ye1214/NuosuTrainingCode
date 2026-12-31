from contextlib import nullcontext
from functools import lru_cache
import torch
from torch.nn.functional import linear


@lru_cache(maxsize=2)
def _compiled_ops(dynamic):
    return (torch.compile(linear, fullgraph=True, dynamic=dynamic),
            torch.compile(torch.matmul, fullgraph=True, dynamic=dynamic))


class _FrozenProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, ops):
        ctx.save_for_backward(weight)
        forward, ctx.backward_op = ops
        ctx.device_type = x.device.type
        ctx.autocast_enabled = torch.is_autocast_enabled(ctx.device_type)
        ctx.autocast_dtype = torch.get_autocast_dtype(ctx.device_type)
        # Only tensor math is compiled. The module's ZeRO/FSDP hooks have already
        # gathered the weight; do not trace communication or parameter lifetimes.
        return forward(x, weight)

    @staticmethod
    def backward(ctx, dy):
        weight, = ctx.saved_tensors
        partitioned = getattr(getattr(weight,'ds_status',None),'name',None) == 'NOT_AVAILABLE'
        gather = nullcontext()
        if partitioned:
            from deepspeed import zero
            gather = zero.GatheredParameters(weight)
        with gather, torch.autocast(device_type=ctx.device_type, enabled=ctx.autocast_enabled, dtype=ctx.autocast_dtype):
            dx = ctx.backward_op(dy, weight)
        return dx, None, None


def frozen_projection(x, weight, *, compiled=True, dynamic=False):
    ops = _compiled_ops(dynamic) if compiled else (linear, torch.matmul)
    return _FrozenProjection.apply(x, weight, ops)


def frozen_down_forward(module, x, *, dynamic=False):
    return frozen_projection(x, module.weight, dynamic=dynamic)
