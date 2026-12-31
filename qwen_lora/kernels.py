"""Qwen BF16 LoRA: compiled scale/add and verified packed training kernels."""
import inspect
import os
import re

from contextlib import ExitStack
from functools import lru_cache, partial
from pathlib import Path
from types import MethodType

import torch
import triton
import triton.language as tl
from triton.language.extra.hip import libdevice
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer
from transformers.models.qwen3_vl import modeling_qwen3_vl as vl

from .shared_prefix import boundaries_cpu, shared_conv, shared_delta, install_shared_attention

@triton.jit
def _torch_sum128(values):
    # Match HIP Reduce.cuh: four consecutive values per lane, then ascending shuffles.
    even, odd = tl.split(tl.reshape(values, (8, 32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    total = ((a + b) + c) + d
    lane = tl.arange(0, 32)[None, :]
    for shift in tl.static_range(5):
        indices = tl.broadcast_to((lane + (1 << shift)) % 32, (8, 32))
        total = total + tl.gather(total, indices, 1)
    return tl.sum(tl.where(lane == 0, total, 0.), 1)


@triton.jit(do_not_specialize=['ROWS'])
def _rms_gate_forward(X, Z, W, Y, R, ROWS, XS: tl.constexpr, XC: tl.constexpr,
                      ZS: tl.constexpr, ZC: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0) * 8 + tl.arange(0, 8)
    col = tl.arange(0, 128)[None, :]
    x = tl.load(X + row[:, None] * XS + col * XC, row[:, None] < ROWS, 0).to(tl.float32)
    z = tl.load(Z + row[:, None] * ZS + col * ZC, row[:, None] < ROWS, 0).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    # Vendor Torch resolves ::rsqrt to the double overload, then rounds to FP32.
    variance = _torch_sum128(x * x) * (1. / 128) + EPS
    r = libdevice.rsqrt(variance.to(tl.float64)).to(tl.float32)
    n = (x * r[:, None]).to(X.dtype.element_ty).to(tl.float32)
    n = (w * n).to(X.dtype.element_ty).to(tl.float32)
    gate = tl.div_rn(z, 1. + libdevice.exp(-z))
    tl.store(Y + row[:, None] * 128 + col, n * gate, row[:, None] < ROWS)
    tl.store(R + row, r, row < ROWS)


@triton.jit(do_not_specialize=['ROWS'])
def _rms_gate_backward(X, Z, W, R, DY, DX, DZ, ROWS, XS: tl.constexpr, XC: tl.constexpr,
                       ZS: tl.constexpr, ZC: tl.constexpr, DS: tl.constexpr, DC: tl.constexpr):
    row = tl.program_id(0) * 8 + tl.arange(0, 8)
    col = tl.arange(0, 128)[None, :]
    x = tl.load(X + row[:, None] * XS + col * XC, row[:, None] < ROWS, 0).to(tl.float32)
    z = tl.load(Z + row[:, None] * ZS + col * ZC, row[:, None] < ROWS, 0).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    r = tl.load(R + row, row < ROWS, 0)
    dy = tl.load(DY + row[:, None] * DS + col * DC, row[:, None] < ROWS, 0).to(tl.float32)
    expz = libdevice.exp(-z)
    gate = tl.div_rn(z, 1. + expz)
    sig = tl.div_rn(1., 1. + expz)
    n = (x * r[:, None]).to(X.dtype.element_ty).to(tl.float32)
    n = (w * n).to(X.dtype.element_ty).to(tl.float32)
    dg = (dy * n) * sig * tl.fma(z, 1. - sig, 1.)
    dn = (dy * gate).to(X.dtype.element_ty).to(tl.float32)
    dn = (dn * w).to(X.dtype.element_ty).to(tl.float32)
    dr = _torch_sum128(dn * x)
    dv = (dr * -.5) * ((r * r) * r)
    dx = dn * r[:, None] + (dv[:, None] * (1. / 128)) * (2. * x)
    tl.store(DX + row[:, None] * 128 + col, dx, row[:, None] < ROWS)
    tl.store(DZ + row[:, None] * 128 + col, dg, row[:, None] < ROWS)


class _RMSGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, z, weight, eps):
        y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        r = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        _rms_gate_forward[(triton.cdiv(x.shape[0], 8),)](x, z, weight, y, r, x.shape[0], *x.stride(), *z.stride(), eps,
                                       num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(x, z, weight, r)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, z, weight, r = ctx.saved_tensors
        dx, dz = torch.empty_like(x, memory_format=torch.contiguous_format), torch.empty_like(z, memory_format=torch.contiguous_format)
        _rms_gate_backward[(triton.cdiv(x.shape[0], 8),)](x, z, weight, r, dy, dx, dz, x.shape[0],
            *x.stride(), *z.stride(), *dy.stride(), num_warps=4, enable_fp_fusion=False)
        return dx, dz, None, None


def fused_rms_gate(x, z, weight, eps=1e-6):
    return _RMSGate.apply(x, z, weight, eps)


def rms_gate_forward(module, x, z):
    return fused_rms_gate(x, z, module.weight, module.variance_epsilon)


def trainable_rms_gate(module, x, z):
    from fla.modules.layernorm_gated import rmsnorm_fn
    return rmsnorm_fn(x, module.weight, None, z=z, eps=module.variance_epsilon)


def compile_full_projections(model, scope, *, dynamic=False):
    from deepspeed.runtime.zero.linear import LinearFunctionForZeroStage3

    class CompiledDown(LinearFunctionForZeroStage3):
        # Keep the ZeRO backward and parameter gathering outside the compiled GEMM.
        @staticmethod
        @torch.compile(fullgraph=True, dynamic=dynamic)
        def forward(x, weight, bias=None):
            return x.matmul(weight.t())

    def project(module, x):
        return CompiledDown.apply(x, module.weight, None)

    for layer in model.model.language_model.layers:
        for name, proj in layer.named_modules():
            if name == 'mlp.down_proj' or (scope == 'regions' and isinstance(proj, torch.nn.Linear)
                                          and proj.bias is None and proj.out_features >= 128):
                proj.forward = MethodType(project, proj)


@triton.jit
def _partial_rope(X, C, S, Y, N: tl.constexpr, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                  R: tl.constexpr, X0: tl.constexpr, X1: tl.constexpr, X2: tl.constexpr,
                  X3: tl.constexpr, C0: tl.constexpr, C1: tl.constexpr,
                  BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = index // D
    head = row % H
    token = row // H % T
    batch = row // (H * T)
    col = index % D
    offset = batch * X0 + head * X1 + token * X2
    x = tl.load(X + offset + col * X3, row < N, 0).to(tl.float32)
    partner = tl.where(col < R // 2, col + R // 2, col - R // 2)
    z = tl.load(X + offset + partner * X3, (row < N) & (col < R), 0).to(tl.float32)
    c = tl.load(C + batch * C0 + token * C1 + col, (row < N) & (col < R), 0).to(tl.float32)
    if BACKWARD:
        s = tl.load(S + batch * C0 + token * C1 + partner, (row < N) & (col < R), 0).to(tl.float32)
        z = (z * s).to(X.dtype.element_ty).to(tl.float32)
        z = tl.where(col < R // 2, z, -z)
    else:
        s = tl.load(S + batch * C0 + token * C1 + col, (row < N) & (col < R), 0).to(tl.float32)
        z = tl.where(col < R // 2, -z, z)
        z = (z * s).to(X.dtype.element_ty).to(tl.float32)
    direct = (x * c).to(X.dtype.element_ty).to(tl.float32)
    y = tl.where(col < R, direct + z, x)
    tl.store(Y + index, y, row < N)


class _PartialRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        b, h, t, d = x.shape
        cos, sin = cos.expand(b, t, -1), sin.expand(b, t, -1)
        y = torch.empty((b, t, h, d), device=x.device, dtype=x.dtype)
        _partial_rope[(triton.cdiv(b*t*h*d, 1024),)](x, cos, sin, y, b*t*h, t, h, d, cos.shape[-1],
            *x.stride(), *cos.stride()[:2], False, 1024,
            num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(cos, sin)
        return y.transpose(1, 2)

    @staticmethod
    def backward(ctx, dy):
        cos, sin = ctx.saved_tensors
        b, h, t, d = dy.shape
        dx = torch.empty((b, t, h, d), device=dy.device, dtype=dy.dtype)
        _partial_rope[(triton.cdiv(b*t*h*d, 1024),)](dy, cos, sin, dx, b*t*h, t, h, d, cos.shape[-1],
            *dy.stride(), *cos.stride()[:2], True, 1024,
            num_warps=4, enable_fp_fusion=False)
        return dx.transpose(1, 2), None, None


def fused_partial_rope(x, cos, sin):
    return _PartialRoPE.apply(x, cos, sin)


def fused_rotary_position(q, k, cos, sin, unsqueeze_dim=1):
    return fused_partial_rope(q, cos, sin), fused_partial_rope(k, cos, sin)


@triton.jit
def _lora_swiglu_forward(G, U, LU, Y, N: tl.constexpr,
                         SU: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dtype = G.dtype.element_ty
    g = tl.load(G + i, i < N, 0).to(tl.float32)
    u = tl.load(U + i, i < N, 0).to(tl.float32)
    lu = tl.load(LU + i, i < N, 0).to(tl.float32)
    u = (u + (lu * SU).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    silu = (g * tl.sigmoid(g)).to(dtype).to(tl.float32)
    tl.store(Y + i, silu * u, i < N)


@triton.jit
def _lora_swiglu_backward(G, U, LU, DY, DG, DLU, N: tl.constexpr,
                          SU: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dtype = G.dtype.element_ty
    g = tl.load(G + i, i < N, 0).to(tl.float32)
    u = tl.load(U + i, i < N, 0).to(tl.float32)
    lu = tl.load(LU + i, i < N, 0).to(tl.float32)
    u = (u + (lu * SU).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    dy = tl.load(DY + i, i < N, 0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu = g * sig
    dg = (dy * tl.fma(silu, 1. - sig, sig) * u).to(dtype).to(tl.float32)
    du = (dy * silu).to(dtype).to(tl.float32)
    tl.store(DG + i, dg, i < N)
    tl.store(DLU + i, du * SU, i < N)


@triton.jit
def _lora_up_backward(G, DY, DU, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G + i, i < N, 0).to(tl.float32)
    dy = tl.load(DY + i, i < N, 0).to(tl.float32)
    silu = g * tl.sigmoid(g)
    tl.store(DU + i, dy * silu, i < N)


class _LoRASwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, u, low, weight, scale):
        g, u = (x.contiguous() for x in (g, u))
        # This projection is private to the Function; ZeRO's output views are untouched.
        y = low.matmul(weight.t())
        _lora_swiglu_forward[(triton.cdiv(g.numel(), 1024),)](
            g, u, y, y, g.numel(), scale, 1024,
            num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(g, u, low, weight)
        ctx.scale = scale
        return y

    @staticmethod
    def backward(ctx, dy):
        gate, up, low, weight = ctx.saved_tensors
        dy = dy.contiguous()
        workspace = low.matmul(weight.t())
        dg = torch.empty_like(gate)
        _lora_swiglu_backward[(triton.cdiv(gate.numel(), 1024),)](
            gate, up, workspace, dy, dg, workspace, gate.numel(), ctx.scale, 1024,
            num_warps=4, enable_fp_fusion=False)
        dlow = workspace.matmul(weight)
        dweight = workspace.reshape(-1, weight.shape[0]).t().matmul(low.reshape(-1, weight.shape[1]))
        # Reuse dLoRA-up storage for dBase-up after both projection gradients consume it.
        _lora_up_backward[(triton.cdiv(gate.numel(), 1024),)](
            gate, dy, workspace, gate.numel(), 1024,
            num_warps=4, enable_fp_fusion=False)
        return dg, workspace, dlow, dweight, None


def fused_lora_swiglu(g, u, low, weight, scale):
    return _LoRASwiGLU.apply(g, u, low, weight, scale)


@triton.jit
def _lora_residual_forward(R, B, U, Y, N: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dtype = B.dtype.element_ty
    residual = tl.load(R + i, i < N, 0).to(tl.float32)
    base = tl.load(B + i, i < N, 0).to(tl.float32)
    update = tl.load(U + i, i < N, 0).to(tl.float32)
    update = (update * SCALE).to(dtype).to(tl.float32)
    projected = (base + update).to(dtype).to(tl.float32)
    tl.store(Y + i, residual + projected, i < N)


class _LoRAResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, base, update, scale):
        residual, base, update = (x.contiguous() for x in (residual, base, update))
        y = torch.empty_like(base)
        _lora_residual_forward[(triton.cdiv(base.numel(), 1024),)](
            residual, base, update, y, base.numel(), scale, 1024,
            num_warps=4, enable_fp_fusion=False)
        ctx.scale = scale
        return y

    @staticmethod
    def backward(ctx, dy):
        return dy, dy, dy * ctx.scale, None


def fused_lora_residual(residual, base, update, scale):
    return _LoRAResidual.apply(residual, base, update, scale)


def _add_lora_mlp_output(residual, parts):
    return fused_lora_residual(residual, *parts)


@lru_cache(maxsize=2)
def _decoder_forward(add_mlp_output=torch.add):
    def forward(self, hidden_states, position_embeddings, attention_mask=None, position_ids=None,
                past_key_values=None, **kwargs):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if getattr(self, 'block_type', None) == 'linear_attention':
            hidden_states = self.linear_attn(
                hidden_states=hidden_states, cache_params=past_key_values, attention_mask=attention_mask, **kwargs)
        else:
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states, position_embeddings=position_embeddings,
                attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values, **kwargs)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return add_mlp_output(residual, self.mlp(hidden_states))

    return forward


@torch.compile(backend='inductor', fullgraph=True, dynamic=False)
def _lora_add(base, update, scale):
    return base + update * scale


@torch.compile(backend='inductor', fullgraph=True, dynamic=True,
               options={'triton.autotune_pointwise': False})
def _flat_lora_add(base, update, scale):
    return base + update * scale


@torch.compile(backend='inductor', fullgraph=True, dynamic=True,
               options={'triton.autotune_pointwise': False})
def _flat_lora_grad(grad, scale):
    return grad * scale


def _lora_grad(grad, scale):
    with torch.autocast(grad.device.type, enabled=False):
        flat = grad.contiguous().view(-1).detach()
        return _flat_lora_grad(flat, scale).view_as(grad)


class _DynamicLoRAAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, update, scale):
        ctx.scale = scale
        # Checkpoint forward and recompute pass the same 1-D layout and grad state.
        with torch.autocast(base.device.type, enabled=False):
            base_flat = base.contiguous().view(-1).detach()
            update_flat = update.contiguous().view(-1).detach()
            result = _flat_lora_add(base_flat, update_flat, scale)
        return result.view_as(base)

    @staticmethod
    def backward(ctx, grad):
        return grad, _lora_grad(grad, ctx.scale), None


_dynamic_lora_add = _DynamicLoRAAdd.apply


@triton.jit(do_not_specialize=['count'])
def _lora_add_into_update(BASE, UPDATE, count, scale, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < count
    base = tl.load(BASE + index, mask, 0).to(tl.float32)
    update = tl.load(UPDATE + index, mask, 0).to(tl.float32)
    scaled = (update * scale).to(UPDATE.dtype.element_ty).to(tl.float32)
    tl.store(UPDATE + index, base + scaled, mask)


class _LoRAAddReuseOutput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, update, scale):
        ctx.scale = scale
        ctx.mark_dirty(update)
        count = update.numel()
        _lora_add_into_update[(triton.cdiv(count, 1024),)](
            base, update, count, scale, 1024, num_warps=4, enable_fp_fusion=False)
        return update

    @staticmethod
    def backward(ctx, grad):
        return grad, _lora_grad(grad, ctx.scale), None


_lora_add_reuse_output = _LoRAAddReuseOutput.apply


def _lora_projection_parts(module, x):
    base = module.base_layer(x)
    a, b = module.lora_A['default'], module.lora_B['default']
    x = module._cast_input_dtype(x, a.weight.dtype)
    return base, b(a(module.lora_dropout['default'](x)))


def _lora_output_parts(module, x):
    return (*_lora_projection_parts(module, x), module.scaling['default'])


def _lora_swiglu_projection(module, low, gate, up, scale):
    return fused_lora_swiglu(gate, up, low, module.weight, scale)


def _lora_mlp_up(module, x, gate):
    up = module.base_layer(x)
    a, b = module.lora_A['default'], module.lora_B['default']
    x = module._cast_input_dtype(x, a.weight.dtype)
    return b(a(module.lora_dropout['default'](x)), gate, up, module.scaling['default'])


def lora_mlp_forward(module, x):
    return module.down_proj(module.up_proj(x, module.gate_proj(x)))


def compile_lora_residual(model, enabled=True, *, reuse_output=False):
    """Bind LoRA projection kernels and fused post-attention normalization to their owning modules."""
    import textwrap
    from liger_kernel.transformers.functional import liger_fused_add_rms_norm
    from peft.tuners.lora import layer
    source = textwrap.dedent(inspect.getsource(layer.Linear.forward))
    old = 'result = result + lora_B(lora_A(dropout(x))) * scaling'

    add = _dynamic_lora_add if reuse_output else _lora_add
    if not enabled:
        add = lambda base, update, scale: base + update * scale
    namespace = {**vars(layer), '_lora_add': add}
    normal = source.replace(old, 'result = _lora_add(result, lora_B(lora_A(dropout(x))), scaling)')
    exec(compile(normal, '<qwen_compiled_lora_add>', 'exec'), namespace)
    compiled_forward = namespace['forward']
    if reuse_output:
        fused = source.replace(old, 'result = lora_B(lora_A(dropout(x)), result, scaling)')
        exec(compile(fused, '<qwen_lora_reuse_output>', 'exec'), namespace)
        reuse_forward = namespace['forward']

    def with_residual(projection):
        forward = projection.forward

        def lora_b(x, base=None, scale=None):
            update = forward(x)
            # Reuse the fresh projection output before ZeRO wraps it for backward.
            return update if base is None else _lora_add_reuse_output(base, update, scale)

        return lora_b

    def post_attention_norm(norm, hidden_states, residual):
        return liger_fused_add_rms_norm(hidden_states, residual, norm.weight, norm.eps,
                                        offset=1.0, casting_mode='gemma', in_place=False)

    for name, module in model.named_modules():
        if isinstance(module, layer.Linear):
            reuse = reuse_output and name.endswith(('.gate_proj', '.up_proj'))
            module.forward = MethodType(reuse_forward if reuse else compiled_forward, module)
            if reuse:
                for projection in module.lora_B.values():
                    projection.forward = with_residual(projection)
        elif isinstance(module, Qwen3_5DecoderLayer):
            norm = module.post_attention_layernorm
            norm.forward = MethodType(post_attention_norm, norm)
            module.forward = MethodType(_decoder_forward(), module)



def compile_lora_add(model, cfg=None):
    from peft.tuners.lora import layer
    compile_lora_residual(model, cfg is None or cfg.optimization.compile_scope != 'off',
                          reuse_output=bool(cfg and cfg.optimization.compile_scope != 'off' and cfg.fixed_sft))
    for module in model.modules():
        if isinstance(getattr(module, 'gate_proj', None), layer.Linear) and isinstance(module.up_proj, layer.Linear):
            module.up_proj.lora_B['default'].forward = MethodType(
                _lora_swiglu_projection, module.up_proj.lora_B['default'])
            module.up_proj.forward = MethodType(_lora_mlp_up, module.up_proj)
            module.forward = MethodType(lora_mlp_forward, module)
    for module in model.modules():
        if isinstance(module, Qwen3_5DecoderLayer):
            output = (module.linear_attn.out_proj if module.block_type == 'linear_attention'
                      else module.self_attn.o_proj)
            projections = (output, module.mlp.down_proj)
            if all(isinstance(projection, layer.Linear) for projection in projections):
                module.mlp.down_proj.forward = MethodType(_lora_output_parts, module.mlp.down_proj)
                module.forward = MethodType(_decoder_forward(_add_lora_mlp_output), module)
    if cfg is not None and cfg.optimization.compile_scope in ('regions','mlp_down'):
        # Each Linear's distributed hooks run outside this pure tensor region.
        # Do not compile decoder/sharding/checkpoint orchestration.
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) and '.language_model.layers.' in name:
                if cfg.optimization.compile_scope=='mlp_down' and not name.endswith('.mlp.down_proj.base_layer'):
                    continue
                if not module.weight.requires_grad:
                    from .projections import frozen_down_forward
                    module.forward = partial(frozen_down_forward, module, dynamic=cfg.fixed_sft)
                elif cfg.distributed.backend != 'zero3':
                    module.forward = torch.compile(module.forward,backend='inductor',fullgraph=True,dynamic=False)


COMPAT_ID = 'dtk2604-llvm17-gep-v1'
_COMPAT_INSTALLED = False


def lower_gep_flags(source):
    return re.sub(r'(getelementptr\s+)((?:(?:inbounds|nuw|nusw)\s+)+)',
        lambda m: m[1]+('inbounds ' if 'inbounds' in m[2] else ''), source)


def install_llvm17_compat():
    global _COMPAT_INSTALLED
    if _COMPAT_INSTALLED:
        return COMPAT_ID
    from triton.backends.amd.compiler import HIPBackend
    native = HIPBackend.make_amdgcn
    def translate(source, metadata, options):
        return native(lower_gep_flags(source), metadata, options)
    HIPBackend.make_amdgcn = staticmethod(translate)
    cache = Path(os.environ.get('TRITON_CACHE_DIR', str(Path.home()/'.triton/cache')))
    if cache.name != COMPAT_ID:
        cache /= COMPAT_ID
    os.environ['TRITON_CACHE_DIR'] = str(cache)
    _COMPAT_INSTALLED = True
    return COMPAT_ID


def segmented_conv(x, weight, bias=None, activation=None, pack_lengths=None, cu_seq_lens_q=None, prefix_length=0, **kwargs):

    if prefix_length:

        return shared_conv(x.transpose(1,2),weight,bias,activation,prefix_length,pack_lengths,cu_seq_lens_q).transpose(1,2)
    from fla.modules.conv import causal_conv1d
    seq_idx = kwargs.get('seq_idx')
    y, _ = causal_conv1d(x.transpose(1,2), weight, bias, activation=activation,
        cu_seqlens=cu_seq_lens_q,
        cu_seqlens_cpu=boundaries_cpu(tuple(pack_lengths)) if pack_lengths else None,
        backend='mix' if seq_idx is not None else 'triton', seq_idx=seq_idx)
    return y.transpose(1,2)


@lru_cache(maxsize=1)
def _saved_delta_kernel():
    """Keep current-call intermediates; outer layer checkpointing releases them."""
    from fla.ops.gated_delta_rule import chunk

    forward = inspect.getsource(chunk.chunk_gated_delta_rule_fwd)
    forward = forward.replace('return g, o, A, final_state, initial_state, g_input',
                      'return g, o, A, final_state, initial_state, g_input, w, h, v_new')
    backward = inspect.getsource(chunk.chunk_gated_delta_rule_bwd)
    backward = backward.replace('def chunk_gated_delta_rule_bwd(\n',
                       'def chunk_gated_delta_rule_bwd(\n    saved_intermediates,\n')
    start, end = backward.index('    w, u = recompute_w_u_fwd('), backward.index('    dv = chunk_bwd_dv_local(')
    backward = backward[:start] + '    w, h, v_new = saved_intermediates\n' + backward[end:]
    autograd = inspect.getsource(chunk.ChunkGatedDeltaRuleFunction)
    autograd = autograd.replace('g, o, A, final_state, initial_state, g_input = chunk_gated_delta_rule_fwd(',
                       'g, o, A, final_state, initial_state, g_input, w, h, v_new = chunk_gated_delta_rule_fwd(')
    autograd = autograd.replace('            dt_bias,\n        )',
                       '            dt_bias,\n            w, h, v_new,\n        )', 2)
    autograd = autograd.replace('= chunk_gated_delta_rule_bwd(\n',
                       '= chunk_gated_delta_rule_bwd(\n            saved_intermediates=(w, h, v_new),\n')
    namespace = vars(chunk).copy()
    for source in (forward, backward, autograd, inspect.getsource(inspect.unwrap(chunk.chunk_gated_delta_rule))):
        exec(compile(source, '<qwen_delta_saved>', 'exec'), namespace)
    return namespace['chunk_gated_delta_rule']


_SAVE_FLA_INTERMEDIATES = True


def segmented_delta(query, key, value, g, beta, pack_lengths=None, cu_seqlens=None, prefix_length=0, **kwargs):

    kernel_kwargs = {k:v for k,v in kwargs.items() if k in
                    ('initial_state','output_final_state','use_qk_l2norm_in_kernel',
                     'use_gate_in_kernel','use_beta_sigmoid_in_kernel','A_log','dt_bias')}
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    save = kwargs.get('save_intermediates', _SAVE_FLA_INTERMEDIATES)
    kernel = _saved_delta_kernel() if save else chunk_gated_delta_rule
    if prefix_length:

        return shared_delta(query,key,value,g,beta,prefix_length,pack_lengths,kernel=kernel,
                            cu_seqlens=cu_seqlens,**kernel_kwargs)
    return kernel(query,key,value,g,beta,cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=boundaries_cpu(tuple(pack_lengths)) if pack_lengths else None,
        **kernel_kwargs)


def install_packing(cfg=None):
    global _SAVE_FLA_INTERMEDIATES
    _SAVE_FLA_INTERMEDIATES = cfg is None or (cfg.checkpointing.enabled and cfg.optimization.fla_mode != 'recompute')
    qwen.torch_recurrent_gated_delta_rule = inspect.unwrap(qwen.torch_recurrent_gated_delta_rule)
    qwen.causal_conv1d_fn = segmented_conv
    qwen.torch_chunk_gated_delta_rule = segmented_delta
    qwen.apply_rotary_pos_emb = fused_rotary_position
    install_shared_attention()


def checkpoint_attention(run, hidden, *args, layer_index, budget, head_dim):
    from torch.utils.checkpoint import checkpoint
    # Output plus one float32 LSE per head and position. No state crosses steps.
    size = hidden.nbytes + hidden.numel() // head_dim * 4
    if size * (layer_index + 1) <= budget:
        run = partial(run, saved_attention=[])
    return checkpoint(run, hidden, *args, use_reentrant=False, preserve_rng_state=True)


def configure_checkpointing(model, cfg):
    from torch.utils.checkpoint import checkpoint
    settings = cfg.checkpointing
    layers = [m for m in model.modules() if isinstance(m, (Qwen3_5DecoderLayer, vl.Qwen3VLTextDecoderLayer))]
    cache_mib = settings.attention_cache_mib
    if cache_mib is None:
        # Measured with the original 8B SFT batches on six 64-GiB cards.
        cache_mib = 10240 if (cfg.fixed_sft and cfg.finetuning_type == 'full'
            and cfg.distributed.backend == 'zero3' and len(layers) == 36
            and int(os.environ.get('WORLD_SIZE', '1')) >= 6
            and torch.cuda.get_device_properties(0).total_memory >= 63 * 2**30) else 0
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = settings.enabled and index % settings.layer_interval == 0
        if layer.gradient_checkpointing:
            layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False, preserve_rng_state=True)
            if cache_mib and isinstance(layer, vl.Qwen3VLTextDecoderLayer) and cfg.data.shared_system_prefix:
                layer._gradient_checkpointing_func = partial(checkpoint_attention,
                    layer_index=index // settings.layer_interval, budget=cache_mib << 20,
                    head_dim=layer.self_attn.head_dim)
        if hasattr(layer, 'linear_attn'):
            layer.linear_attn.save_intermediates = (layer.gradient_checkpointing
                and cfg.optimization.fla_mode != 'recompute') or cfg.optimization.fla_mode == 'save'
            if cfg.optimization.fla_mode != 'fused' and layer.linear_attn.save_intermediates != _SAVE_FLA_INTERMEDIATES:
                layer.linear_attn.forward = partial(layer.linear_attn.forward,
                                                     save_intermediates=layer.linear_attn.save_intermediates)
        if hasattr(layer, 'self_attn'):
            layer.self_attn.merge_mode = cfg.optimization.merge_mode
    return {'checkpointed_layers': sum(layer.gradient_checkpointing for layer in layers),
            'decoder_layers': len(layers), 'preserve_rng_state': True}


def gva_forward(module, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    if cache_params is not None:
        return qwen.Qwen3_5GatedDeltaNet.forward(module, hidden_states, cache_params, attention_mask, **kwargs)
    x = qwen.apply_mask_to_padding_states(hidden_states, attention_mask)
    qkv = module.in_proj_qkv(x)
    z = module.in_proj_z(x)
    b, a = module.in_proj_b(x), module.in_proj_a(x)
    conv = module.conv1d
    mixed = segmented_conv(qkv.transpose(1, 2), conv.weight.squeeze(1), conv.bias,
                           activation=module.activation, **kwargs).transpose(1, 2)
    q, k, v = mixed.split([module.key_dim, module.key_dim, module.value_dim], dim=-1)
    q, k = (t.unflatten(-1, (module.num_k_heads, module.head_k_dim)) for t in (q, k))
    v = v.unflatten(-1, (module.num_v_heads, module.head_v_dim))
    output, _ = segmented_delta(q, k, v, a, b, A_log=module.A_log, dt_bias=module.dt_bias,
        cu_seqlens=kwargs.pop('cu_seq_lens_q', None), use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
        save_intermediates=module.save_intermediates, **kwargs)
    output = module.norm(output.reshape(-1, module.head_v_dim), z.reshape(-1, module.head_v_dim))
    return module.out_proj(output.view_as(z))


@lru_cache(maxsize=1)
def _gated_attention():
    import textwrap
    from fla.modules.activations import sigmoidglu
    source = textwrap.dedent(inspect.getsource(qwen.Qwen3_5Attention.forward))
    source = source.replace('attn_output * torch.sigmoid(gate)', 'sigmoidglu(gate, attn_output)')
    namespace = dict(vars(qwen), sigmoidglu=sigmoidglu)
    exec(compile(source, '<qwen_sigmoidglu>', 'exec'), namespace)
    return namespace['forward']


def optimize_hybrid_layers(model, cfg):
    from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
    with ExitStack() as restore:
        restore.callback(setattr, qwen, 'Qwen3_5RMSNorm', qwen.Qwen3_5RMSNorm)
        restore.callback(setattr, qwen, 'Qwen3_5MLP', qwen.Qwen3_5MLP)
        apply_liger_kernel_to_qwen3_5(model=model, rope=False, cross_entropy=False,
            rms_norm=True, swiglu=True, fused_linear_cross_entropy=False)
    partitioned_gdn = cfg is not None and cfg.distributed.backend == 'zero3' and (cfg.stage == 'pt' or cfg.task_evaluation)
    for module in model.model.language_model.modules():
        if hasattr(module,'row_mode'):
            module.row_mode = True
        fused = cfg is not None and cfg.optimization.fla_mode == 'fused'
        if fused and isinstance(module, qwen.Qwen3_5GatedDeltaNet):
            module.forward = MethodType(gva_forward, module)
        if fused and isinstance(module, qwen.Qwen3_5Attention):
            module.forward = MethodType(_gated_attention(), module)
        if partitioned_gdn and isinstance(module, qwen.Qwen3_5GatedDeltaNet):
            from deepspeed import zero
            # GDN passes its child's weights directly to the convolution kernel.
            # Register this dependency before ZeRO records the first module trace.
            for parameter in module.conv1d.parameters(recurse=False):
                zero.register_external_parameter(module, parameter)
        if isinstance(module, qwen.Qwen3_5RMSNormGated) and getattr(module.weight, 'ds_shape', module.weight.shape)[0] == 128:
            gate = trainable_rms_gate if cfg and cfg.finetuning_type == 'full' else rms_gate_forward
            module.forward = MethodType(gate, module)


class _AddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        from liger_kernel.ops.fused_add_rms_norm import fused_add_rms_norm_forward
        y, summed, rstd, block, warps, _, mode = fused_add_rms_norm_forward(
            x, residual, weight, eps, 0., 'llama')
        ctx.save_for_backward(summed.view(-1, x.size(-1)), weight, rstd)
        ctx.settings = mode, block, warps
        return y, summed

    @staticmethod
    def backward(ctx, dy, ds):
        from liger_kernel.ops.rms_norm import rms_norm_backward
        # Liger's fused backward adds ds in FP32. Match the original BF16 add.
        dx, dw = rms_norm_backward(dy.contiguous(), *ctx.saved_tensors, 0., *ctx.settings, True, None)
        dx = dx + ds
        return dx, dx, dw, None


def post_attention_vl(norm, hidden, residual):
    return _AddRMSNorm.apply(hidden, residual, norm.weight, norm.variance_epsilon)


def apply_optimizations(model, cfg=None):
    if model.config.model_type == 'qwen3_vl':
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3_vl
        from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
        with ExitStack() as restore:
            restore.callback(setattr, vl, 'Qwen3VLTextRMSNorm', vl.Qwen3VLTextRMSNorm)
            apply_liger_kernel_to_qwen3_vl(model=model, rope=cfg is not None and cfg.optimization.fused_rope,
                                            cross_entropy=False, fused_linear_cross_entropy=False)
        # The installed Qwen3-VL patch only replaces RMSNorm on existing layers.
        for layer in model.model.language_model.layers:
            layer.mlp.forward = MethodType(LigerSwiGLUMLP.forward, layer.mlp)
            if cfg and cfg.finetuning_type == 'full' and cfg.optimization.fused_residual:
                norm = layer.post_attention_layernorm
                norm.forward = MethodType(post_attention_vl, norm)
                layer.forward = MethodType(_decoder_forward(), layer)
    else:
        optimize_hybrid_layers(model, cfg)
    if cfg and cfg.finetuning_type == 'full' and cfg.optimization.compile_scope in ('mlp_down', 'regions'):
        # A fixed number of SFT examples produces a different token dimension at each step.
        compile_full_projections(model, cfg.optimization.compile_scope, dynamic=cfg.fixed_sft)
    install_fused_loss(model, cfg)


class _VocabRowsLoss(torch.autograd.Function):
    """Full-vocabulary CE with a weight gradient only for the trainable rows."""
    @staticmethod
    def forward(ctx, states, weight, rows, start, targets, chunk_mem_const):
        from liger_kernel.ops.backends._triton.cross_entropy import cross_entropy_loss_and_grad_triton

        count, hidden = states.shape
        chunks = triton.cdiv(weight.size(0), chunk_mem_const * hidden)
        width = triton.next_power_of_2(triton.cdiv(count, chunks))
        added = slice(start, start + rows.size(0))
        losses = states.new_empty(count, dtype=torch.float32)
        hits = torch.empty_like(losses)
        dx = torch.empty_like(states)
        drows = torch.zeros_like(rows, dtype=torch.float32)
        for i in range(0, count, width):
            part = slice(i, i + width)
            x = states[part]
            logits = x @ weight.t()
            logits[:, added] = x @ rows.t()
            loss, _, correct, _, grad = cross_entropy_loss_and_grad_triton(
                logits, targets[part], ce_weight=None, ignore_index=-100, lse_square_scale=0.,
                label_smoothing=0., reduction='sum', softcap=None, n_non_ignore=count,
                sum_non_ignore_weight=count, weight_sum=0., return_z_loss=False,
                return_token_accuracy=True, return_predicted_tokens=False, has_gradients=True)
            losses[part], hits[part] = loss, correct
            # The CE kernel overwrites logits with dLogits. Exclude the frozen
            # placeholders from dX after consuming the new columns.
            new_grad = grad[:, added]
            torch.addmm(drows, new_grad.t(), x, out_dtype=torch.float32, out=drows)
            update = torch.mm(new_grad, rows, out_dtype=torch.float32)
            new_grad.zero_()
            dx[part] = torch.addmm(update, grad, weight, out_dtype=torch.float32)
            del new_grad, grad, logits, update
        ctx.save_for_backward(dx, drows.to(rows.dtype))
        return losses.sum(), hits.sum()

    @staticmethod
    def backward(ctx, scale, _):
        from liger_kernel.ops.fused_linear_cross_entropy import fused_linear_cross_entropy_backward
        dx, drows, _ = fused_linear_cross_entropy_backward(scale, *ctx.saved_tensors, None)
        return dx, None, drows, None, None, None


def install_fused_loss(model, cfg=None):
    """Project only supervised positions, through lm_head so ZeRO gathers its weight."""
    from types import MethodType
    from functools import wraps
    from transformers.modeling_outputs import CausalLMOutputWithPast
    from dataclasses import dataclass
    from liger_kernel.transformers.model.loss_utils import fixed_fused_linear_cross_entropy
    native_model_forward, native_head_forward = model.forward, model.lm_head.forward

    @dataclass
    class MonitoredOutput(CausalLMOutputWithPast):
        nll_sum: torch.Tensor | None = None
        correct_tokens: torch.Tensor | None = None
        answer_tokens: torch.Tensor | None = None
        semantic_stats: torch.Tensor | None = None

    def head_forward(head, hidden, *, labels=None, num_items_in_batch=None, positions=None):
        if labels is None:
            logits = native_head_forward(hidden)
            if hasattr(head, 'vocab_rows'):
                start, rows = head.vocab_start, head.vocab_rows
                logits[..., start:start + rows.size(0)] = torch.nn.functional.linear(hidden, rows)
            return logits

        targets = labels[..., 1:].reshape(-1)
        if positions is None:
            positions = targets.ne(-100).nonzero(as_tuple=True)[0]
        targets = targets.index_select(0, positions)
        # Alignment-only ranks must participate in the trainable head’s ZeRO backward.
        if targets.numel() == 0:
            zero = hidden[..., :1, :].float().sum() * 0.0
            if head.weight.requires_grad:
                zero = zero + head.weight.view(-1)[0] * 0.0
            if hasattr(head, 'vocab_rows'):
                zero = zero + head.vocab_rows.view(-1)[0] * 0.0
            return zero, zero.detach(), zero.detach(), zero.detach()
        states = hidden[..., :-1, :].reshape(-1, hidden.shape[-1]).index_select(0, positions)
        chunk_mem_const = cfg.optimization.loss_chunk_mem_const if cfg is not None else 1
        count = states.new_tensor(targets.numel(), dtype=torch.float32)
        denominator = count if num_items_in_batch is None else num_items_in_batch
        if hasattr(head, 'vocab_rows'):
            loss, correct = _VocabRowsLoss.apply(states, head.weight, head.vocab_rows,
                                                 head.vocab_start, targets, chunk_mem_const)
        else:
            result = fixed_fused_linear_cross_entropy(hidden_states=states,
                lm_head_weight=head.weight, target=targets, num_items_in_batch=1,
                return_token_accuracy=True, accum_dtype=torch.float32, chunk_mem_const=chunk_mem_const)
            loss, correct = result.loss, result.token_accuracy * count
        return loss / denominator, loss.detach(), correct.detach(), count

    @wraps(native_model_forward.__func__)
    def model_forward(self, input_ids=None, attention_mask=None, position_ids=None,
                      labels=None, num_items_in_batch=None, **kwargs):
        # Epoch validation also needs bounded vocabulary workspace at long T.
        # Generation/inference without labels retains the native logits API.
        if labels is None:
            return native_model_forward(input_ids=input_ids,attention_mask=attention_mask,
                position_ids=position_ids,labels=labels,num_items_in_batch=num_items_in_batch, **kwargs)
        positions = kwargs.pop('loss_positions', None)
        kwargs.pop('logits_to_keep',None)
        kwargs.pop('return_dict',None)
        semantic = kwargs.pop('semantic', None)
        stats = None
        if semantic is not None:
            from .semantic import semantic_forward
            outputs, auxiliary, stats = semantic_forward(self.model, semantic, input_ids=input_ids,
                attention_mask=attention_mask, position_ids=position_ids, return_dict=True, **kwargs)
        else:
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask,
                                 position_ids=position_ids, return_dict=True, **kwargs)
        loss, nll, correct, count = self.lm_head(outputs.last_hidden_state, labels=labels,
                                                 num_items_in_batch=num_items_in_batch, positions=positions)
        if semantic is not None:
            loss = loss + auxiliary
        return MonitoredOutput(loss=loss,logits=None,past_key_values=outputs.past_key_values,
            nll_sum=nll, correct_tokens=correct, answer_tokens=count, semantic_stats=stats)

    model.lm_head.forward=MethodType(head_forward,model.lm_head)
    model.forward=MethodType(model_forward,model)
