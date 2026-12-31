from dataclasses import dataclass
from functools import wraps
from itertools import accumulate, chain

import torch
from torch.utils.checkpoint import checkpoint


def match_prefix(prompts, mask, prefix, token_types=None):
    columns = torch.arange(prefix.numel(), device=prompts.device)
    lengths = mask.sum(dim=1, keepdim=True)
    indices = (prompts.size(1) - lengths + columns).clamp(max=prompts.size(1) - 1)
    matches = (prompts.gather(1, indices) == prefix) & (columns < lengths - 1)
    if token_types is not None:
        matches &= token_types[:, :prompts.size(1)].gather(1, indices) == 0
    return torch.where(matches, prefix.numel(), columns).amin()


@dataclass
class SuffixLayout:
    ids: torch.Tensor
    positions: torch.Tensor
    predictors: torch.Tensor
    boundaries: tuple[int, ...]
    attention_mask: torch.Tensor
    keep: torch.Tensor

    def cu_seqlens(self):
        cpu = torch.tensor(self.boundaries, dtype=torch.int32)
        return cpu.to(self.ids.device), cpu


def suffix_layout(prompts, prompt_mask, completions, completion_mask, prefix_length):
    tokens = torch.cat((prompts, completions), dim=1)
    mask = torch.cat((prompt_mask, completion_mask), dim=1)
    positions = mask.long().cumsum(dim=1) - 1
    keep = mask.bool() & (positions >= prefix_length)
    lengths = keep.sum(dim=1).tolist()
    boundaries = tuple(accumulate(lengths, initial=0))
    offsets = torch.tensor(boundaries[:-1], device=tokens.device)
    ends = torch.tensor(boundaries[1:], device=tokens.device)
    first = offsets + prompt_mask.sum(dim=1) - prefix_length - 1
    predictors = first[:, None] + torch.arange(completions.size(1), device=tokens.device)
    predictors = torch.minimum(predictors, ends[:, None] - 1)
    return SuffixLayout(tokens[keep].unsqueeze(0), positions[keep], predictors, boundaries, mask, keep)


class _PrefixBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, accumulated, *states):
        ctx.accumulated = accumulated
        ctx.dtypes = tuple(state.dtype for state in states)
        return states[0].new_zeros(())

    @staticmethod
    def backward(ctx, multiplier):
        return None, *((gradient * multiplier.float()).to(dtype) if gradient is not None else None
                       for gradient, dtype in zip(ctx.accumulated, ctx.dtypes))


class PrefixGradients:
    def __init__(self, states):
        self.original = states
        # Suffix backward stops at these leaves. The separate prefix backward visits the saved graph.
        self.leaves = tuple(state.detach().requires_grad_() for state in states)
        self.accumulated = [None] * len(states)

    def backward_seed(self):
        return _PrefixBackward.apply(self.accumulated, *self.original)

    def collect(self):
        for index, leaf in enumerate(self.leaves):
            if leaf.grad is not None:
                previous = self.accumulated[index]
                if previous is None:
                    self.accumulated[index] = leaf.grad.float().clone()
                else:
                    previous.add_(leaf.grad)
                leaf.grad = None


def _decoder_with_step_prefix(forward):
    @wraps(forward)
    def wrapped(*args, dapo_capture=False, dapo_suffix=None, **kwargs):
        if dapo_capture:
            states = []
            hidden = forward(*args, dapo_states=states, **kwargs)
            return hidden, *states
        if dapo_suffix is not None:
            hidden, *states = args
            return forward(hidden, dapo_states=states, dapo_suffix=dapo_suffix, **kwargs)
        return forward(*args, **kwargs)

    return wrapped


def install_prefix_layers(text_model):
    for layer in text_model.layers:
        layer.forward = _decoder_with_step_prefix(layer.forward)


def install_prefix_attention():
    from flash_attn import flash_attn_func
    from transformers.integrations.flash_attention import get_target_dtype
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    native = ALL_ATTENTION_FUNCTIONS['flash_attention_2']
    if getattr(native, '_dapo_step_prefix', False):
        return

    @wraps(native)
    def forward(module, query, key, value, attention_mask, *, dapo_states=None, dapo_suffix=None, **kwargs):
        if dapo_suffix is not None:
            dtype = get_target_dtype(query, module)
            query, key, value = (tensor.transpose(1, 2).to(dtype=dtype or tensor.dtype)
                                 for tensor in (query, key, value))
            prefix_key, prefix_value = dapo_states
            _, _, boundaries = dapo_suffix
            outputs = []
            for start, end in zip(boundaries, boundaries[1:]):
                keys = torch.cat((prefix_key, key[:, start:end]), dim=1)
                values = torch.cat((prefix_value, value[:, start:end]), dim=1)
                outputs.append(flash_attn_func(query[:, start:end].contiguous(), keys, values,
                                              softmax_scale=kwargs.get('scaling'), causal=True))
            return torch.cat(outputs, dim=1), None
        if dapo_states is not None:
            dtype = get_target_dtype(query, module)
            dapo_states.extend(tensor.transpose(1, 2).to(dtype=dtype or tensor.dtype).contiguous()
                               for tensor in (key, value))
        return native(module, query, key, value, attention_mask, **kwargs)

    forward._dapo_step_prefix = True
    ALL_ATTENTION_FUNCTIONS.register('flash_attention_2', forward)


def capture_prefix(text_model, ids):
    hidden = text_model.embed_tokens(ids.unsqueeze(0)).requires_grad_(True)
    positions = torch.arange(ids.numel(), device=ids.device)
    rotary = text_model.rotary_emb(hidden, positions.view(1, 1, -1).expand(3, 1, -1))
    _, states = checkpoint_blocks(text_model.layers, hidden, rotary, positions[None])
    return PrefixGradients(tuple(chain.from_iterable(states)))


def checkpoint_blocks(layers, hidden, rotary, positions, leaves=(), suffix=None):
    def block(x, start):
        captured = []
        for i in range(start, min(start + 8, len(layers))):
            result = layers[i](x, *leaves[2 * i:2 * i + 2], position_embeddings=rotary, position_ids=positions,
                               dapo_capture=suffix is None, dapo_suffix=suffix)
            x, *pair = result if suffix is None else (result,)
            captured.extend(pair)
        return x, captured

    states = []
    for start in range(0, len(layers), 8):
        hidden, layer_states = checkpoint(block, hidden, start, use_reentrant=False)
        states.append(layer_states)
    return hidden, states


def suffix_hidden(model, prompts, completions, layout, states, image_grid_thw=None,
                  mm_token_type_ids=None, pixel_values=None):
    text_model = model.language_model
    hidden = text_model.embed_tokens(layout.ids)
    positions = layout.positions.view(1, 1, -1).expand(3, 1, -1)
    if image_grid_thw is not None and image_grid_thw.numel():
        tokens = torch.cat((prompts, completions), dim=1)
        multimodal, _ = model.get_rope_index(tokens, image_grid_thw=image_grid_thw,
                                             attention_mask=layout.attention_mask,
                                             mm_token_type_ids=mm_token_type_ids)
        positions = multimodal[:, layout.keep].unsqueeze(1)
        with torch.no_grad():
            images = model.get_image_features(pixel_values, image_grid_thw, return_dict=True)
            features = torch.cat(images.pooler_output, dim=0).to(hidden)
        image_mask, _ = model.get_placeholder_mask(layout.ids, hidden, image_features=features)
        hidden = hidden.masked_scatter(image_mask, features)
    hidden.requires_grad_(True)
    rotary = text_model.rotary_emb(hidden, positions)
    suffix = (*layout.cu_seqlens(), layout.boundaries)
    hidden, _ = checkpoint_blocks(text_model.layers, hidden, rotary, layout.positions[None], states, suffix)
    return text_model.norm(hidden)[0, layout.predictors]
