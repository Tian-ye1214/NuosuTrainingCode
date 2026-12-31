"""Optional phrase-level supervision for cached SFT examples."""
import torch
import torch.distributed as dist
from torch.nn import functional as F


LAYER = 18
TEMPERATURE = 0.1
LOSS_WEIGHT = 0.1


def attach_supervision(dataset, cache):
    """Locate exact token sequences before the assistant reply in the cached SFT bodies."""
    data = torch.load(cache, map_location='cpu', mmap=True, weights_only=True)
    for index, phrases in data['records'].items():
        item = dataset.items[index]
        end = next(i for i, value in enumerate(item['labels']) if value != -100)
        prompt = tuple(item['input_ids'][:end])
        spans = []
        for ids, key in phrases:
            pos = next(i for i, value in enumerate(prompt)
                       if value == ids[0] and prompt[i:i+len(ids)] == ids)
            spans.append((pos, pos+len(ids), key))
        item['_semantic'] = spans
    return data['candidates'], data['vectors']


def pack_supervision(items, bank):
    candidates, vectors = bank
    offset = 0
    positions, groups, indices = [], [], []
    for item in items:
        for start, stop, key in item.get('_semantic', ()):
            positions.extend(range(offset+start, offset+stop))
            groups.extend([len(indices)] * (stop-start))
            indices.append(key)
        offset += len(item['input_ids'])
    ids = candidates[indices]
    return (torch.tensor(positions, dtype=torch.long), torch.tensor(groups, dtype=torch.long),
            vectors.index_select(0, ids.flatten()).view(*ids.shape, vectors.shape[1]))


def semantic_loss(hidden, packed):
    positions, groups, targets = packed
    count = targets.size(0)
    selected = hidden[0].index_select(0, positions).float()
    sums = selected.new_zeros((count, hidden.size(-1))).index_add_(0, groups, selected)
    # L2-normalized sums and means coincide for non-empty spans.
    logits = (F.normalize(sums)[:, None] * F.normalize(targets.float(), dim=-1)).sum(-1) / TEMPERATURE
    local = -F.log_softmax(logits, dim=-1)[:, 0].sum()
    stats = torch.stack((local.detach(), local.new_tensor(count)))
    if dist.is_initialized():
        dist.all_reduce(stats)
    # QwenTrainer multiplies the combined loss by world size before ZeRO averaging.
    return local / stats[1].clamp_min(1), stats


def semantic_forward(model, packed, **kwargs):
    # Capture only layer 18. Pool outside the hook so checkpoint recomputation
    # sees the same decoder operations and no hook persists into generation.
    states = []
    layer = model.language_model.layers[LAYER-1]
    with layer.register_forward_hook(lambda module, args, output: states.append(output)):
        outputs = model(**kwargs)
    loss, stats = semantic_loss(states.pop(), packed)
    return outputs, LOSS_WEIGHT * loss, stats
