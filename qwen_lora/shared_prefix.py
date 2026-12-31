"""Differentiable common-prefix branches using the installed DTK FA2 and FLA kernels.

All branches see the prefix and their own history only. State lives inside one
decoder-layer call, including checkpoint recomputation. The saved state is
released with the checkpoint and never reused across optimizer updates.
"""
from functools import lru_cache
from itertools import accumulate

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=16)
def boundaries_cpu(lengths):
    return torch.tensor([0, *accumulate(lengths)], dtype=torch.int32)


@triton.jit
def _weighted_sum(OUT, LEFT, RIGHT, WP, WS, HEADS: tl.constexpr, WIDTH: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    i = (token * HEADS + head) * WIDTH + tl.arange(0, WIDTH)
    j = head * tl.num_programs(0) + token
    left = tl.load(LEFT + i).to(tl.float32) * tl.load(WP + j)
    right = tl.load(RIGHT + i).to(tl.float32) * tl.load(WS + j)
    tl.store(OUT + i, left + right)


def merge_attention(first, cross, lp, local, ls, mode):
    tokens, heads, width = local.shape
    out = first.new_empty((1, first.size(1) + tokens, heads, width))
    out[:, :first.size(1)].copy_(first)
    suffix = out[0, first.size(1):]
    if mode == 'vllm':
        from vllm.v1.attention.ops.triton_merge_attn_states import merge_attn_states
        lse = torch.empty_like(ls, memory_format=torch.contiguous_format)
        merge_attn_states(suffix, cross, lp.contiguous(), local, ls.contiguous(), lse)
    else:
        # Preserve the baseline's FP32 normalization and separate product rounding.
        lse = torch.logaddexp(lp, ls).contiguous()
        wp, ws = (lp - lse).exp().contiguous(), (ls - lse).exp().contiguous()
        _weighted_sum[(tokens, heads)](suffix, cross, local, wp, ws, heads, width,
                                      num_warps=1, enable_fp_fusion=False)
    return out, lse


class _SharedAttention(torch.autograd.Function):
    @staticmethod
    def compute(q, k, v, prefix, lengths, scale, cu, mode):
        from flash_attn.flash_attn_interface import _flash_attn_forward, _flash_attn_varlen_forward
        options = dict(dropout_p=0., softmax_scale=scale, window_size_left=-1, window_size_right=-1,
                       softcap=0., alibi_slopes=None, return_softmax=False)
        first, prefix_lse, _, prefix_rng = _flash_attn_forward(
            q[:,:prefix], k[:,:prefix], v[:,:prefix], causal=True, **options)
        cross, cross_lse, _, cross_rng = _flash_attn_forward(
            q[:,prefix:], k[:,:prefix], v[:,:prefix], causal=False, **options)
        local, ls, _, local_rng = _flash_attn_varlen_forward(q[0,prefix:], k[0,prefix:], v[0,prefix:],
            cu, cu, max(lengths), max(lengths), causal=True, **options)
        output, lse = merge_attention(first, cross[0], cross_lse[0], local, ls, mode)
        return output, prefix_lse, lse, prefix_rng, cross_rng, local_rng

    @staticmethod
    def forward(ctx, q, k, v, prefix, lengths, scale, cu, prefix_query_grad, mode, saved):
        # This slot belongs to a single non-reentrant checkpoint. Recompute QKV
        # normally, but reuse the expensive attention result and its normalizers.
        if saved:
            values = saved[0]
        else:
            values = _SharedAttention.compute(q, k, v, prefix, lengths, scale, cu, mode)
            if saved is not None:
                saved.append((values[0].detach(), *values[1:]))
        output, prefix_lse, lse, prefix_rng, cross_rng, local_rng = values
        ctx.save_for_backward(q,k,v,output,prefix_lse,lse,cu,prefix_rng,cross_rng,local_rng)
        ctx.prefix,ctx.lengths,ctx.scale = prefix,lengths,scale
        ctx.prefix_query_grad = prefix_query_grad
        return output

    @staticmethod
    def backward(ctx, dout):
        from flash_attn.flash_attn_interface import _flash_attn_backward, _flash_attn_varlen_backward
        q,k,v,out,lp,ls,cu,rp,rc,rs = ctx.saved_tensors
        # DTK FlashAttention's dQ expects contiguous token-major keys.
        if torch.version.hip:
            k = k.contiguous()
        p,lengths = ctx.prefix,ctx.lengths
        options = dict(dropout_p=0.,softmax_scale=ctx.scale,window_size_left=-1,window_size_right=-1,
                       softcap=0.,alibi_slopes=None,deterministic=False)
        qp,kp,vp = q[:,:p],k[:,:p],v[:,:p]
        qs,ks,vs = q[:,p:],k[:,p:],v[:,p:]
        # Write disjoint branches into the final gradient buffers directly.
        dq, dk, dv = (torch.empty_like(x, memory_format=torch.contiguous_format) for x in (q, k, v))
        dqp, dkp, dvp = dq[:, :p], dk[:, :p], dv[:, :p]
        dqc, dks, dvs = dq[:, p:], dk[0, p:], dv[0, p:]
        dqs = torch.empty_like(dqc[0])
        if ctx.prefix_query_grad:
            _flash_attn_backward(dout[:,:p],qp,kp,vp,out[:,:p],lp,dqp,dkp,dvp,
                                 causal=True,rng_state=rp,**options)
            dkc, dvc = torch.empty_like(dkp), torch.empty_like(dvp)
        else:
            dqp.zero_()
            dkc, dvc = dkp, dvp
        # Both partial backward calls must use the UNION's output and LSE.
        # Using their individual softmax normalizers loses the merge derivative.
        _flash_attn_backward(dout[:,p:],qs,kp,vp,out[:,p:],ls[None].contiguous(),dqc,dkc,dvc,
                             causal=False,rng_state=rc,**options)
        _flash_attn_varlen_backward(dout[0,p:],qs[0],ks[0],vs[0],out[0,p:],ls.contiguous(),
            dqs,dks,dvs,cu,cu,max(lengths),max(lengths),causal=True,rng_state=rs,**options)
        dqc.add_(dqs)
        if ctx.prefix_query_grad:
            dkp.add_(dkc)
            dvp.add_(dvc)
        return dq,dk,dv,None,None,None,None,None,None,None


def shared_attention(q,k,v,prefix,lengths,scale=None,cu_seqlens=None,*,prefix_query_grad=True,mode="precise",saved=None):
    lengths = tuple(lengths)


    cu = boundaries_cpu(lengths).to(q.device) if cu_seqlens is None else cu_seqlens
    return _SharedAttention.apply(q,k,v,prefix,lengths,scale or q.shape[-1]**-.5,cu,prefix_query_grad,mode,saved)


def shared_delta(q,k,v,g,beta,prefix,lengths,*,kernel,cu_seqlens=None,**kwargs):
    lengths = tuple(lengths)
    cpu = boundaries_cpu(lengths)
    cu = cpu.to(q.device) if cu_seqlens is None else cu_seqlens
    options = {key:value for key,value in kwargs.items() if key not in
               ('initial_state','output_final_state','cu_seqlens','cu_seqlens_cpu')}
    first,state = kernel(*(x[:,:prefix] for x in (q,k,v,g,beta)),output_final_state=True,**options)
    state = state.expand(len(lengths),*state.shape[1:]).contiguous()
    suffix,_ = kernel(*(x[:,prefix:] for x in (q,k,v,g,beta)),initial_state=state,
        cu_seqlens=cu,cu_seqlens_cpu=cpu,output_final_state=False,**options)
    return torch.cat((first,suffix),dim=1),None


def shared_conv(x,weight,bias,activation,prefix,lengths,cu_seqlens=None):
    from fla.modules.conv import causal_conv1d
    lengths = tuple(lengths)
    cpu = boundaries_cpu(lengths)
    cu = cpu.to(x.device) if cu_seqlens is None else cu_seqlens
    options = dict(weight=weight,bias=bias,activation=activation,backend='triton')
    first,state = causal_conv1d(x[:,:prefix],output_final_state=True,**options)
    state = state.expand(len(lengths),*state.shape[1:]).contiguous()
    suffix,_ = causal_conv1d(x[:,prefix:],initial_state=state,cu_seqlens=cu,cu_seqlens_cpu=cpu,**options)
    return torch.cat((first,suffix),dim=1)


def install_shared_attention():
    """Preserve the native FA2 entry for unbranched inputs and generation."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.integrations.flash_attention import get_target_dtype
    original = ALL_ATTENTION_FUNCTIONS['flash_attention_2']
    if getattr(original, '_shared_prefix', False):
        return

    def forward(module,query,key,value,attention_mask,dropout=0.,scaling=None,**kwargs):
        prefix = kwargs.get('prefix_length',0)
        if not prefix:
            if torch.version.hip:
                key = key.transpose(1, 2).contiguous().transpose(1, 2)
            return original(module,query,key,value,attention_mask,dropout=dropout,scaling=scaling,**kwargs)

        dtype = get_target_dtype(query,module)
        q,k,v = (x.transpose(1,2).to(dtype=dtype or x.dtype) for x in (query,key,value))
        prefix_query_grad = module.layer_idx != module.config.num_hidden_layers - 1
        lengths, cu = kwargs['pack_lengths'], kwargs['cu_seq_lens_q']
        general_cu = kwargs.get('general_cu')
        if general_cu is not None:
            from flash_attn import flash_attn_varlen_func
            # General examples attend only to their own tokens, never to the shared prompt.
            n = len(lengths) - (general_cu.numel() - 1)
            longest = max(lengths[n:])
            lengths, cu = lengths[:n], cu[:n+1]
            end = prefix + sum(lengths)
            general = flash_attn_varlen_func(q[0,end:], k[0,end:].contiguous(), v[0,end:],
                general_cu, general_cu, longest, longest, softmax_scale=scaling, causal=True)
            q,k,v = q[:,:end], k[:,:end], v[:,:end]
        out = shared_attention(q,k,v,prefix,lengths,scaling,cu, prefix_query_grad=prefix_query_grad,
                               mode=getattr(module, 'merge_mode', 'precise'), saved=kwargs.get('saved_attention'))
        if general_cu is not None:
            out = torch.cat((out, general.unsqueeze(0)), dim=1)
        return out,None

    forward._shared_prefix = True
    ALL_ATTENTION_FUNCTIONS.register('flash_attention_2',forward)
