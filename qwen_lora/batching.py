"""Deterministic global schedules, sharded once by Accelerate."""
import math
import random
from bisect import bisect_left
from collections import defaultdict, deque
from heapq import heapify, heappop, heappush
from itertools import accumulate

import torch
from torch.utils.data import Dataset, Sampler


def _fill_by_length(batches, capacities, budgets, indices, lengths):
    """Give the next longest sequence to the bin with the most tokens left per free slot."""
    remaining = [budget - sum(lengths[i] for i in batch) for batch, budget in zip(batches, budgets)]
    queue = [(-remaining[j] / (cap - len(batches[j])), j)
             for j, cap in enumerate(capacities) if len(batches[j]) < cap]
    heapify(queue)
    for i in sorted(indices, key=lengths.__getitem__, reverse=True):
        _, j = heappop(queue)
        batches[j].append(i)
        remaining[j] -= lengths[i]
        slots = capacities[j] - len(batches[j])
        if slots:
            heappush(queue, (-remaining[j] / slots, j))


def _mix_tasks(batches, groups, lengths, choice_mean, size):
    """Pair input-heavy tasks with lighter ones without splitting their answer quotas."""
    def cost(row):
        return sum(lengths[i] for i in row) - choice_mean * len(row)

    def spread(rows):
        costs = [cost(row) for row in rows]
        return max(costs) - min(costs)

    mixed = [[] for _ in batches]
    for rows in sorted(groups, key=spread, reverse=True):
        for step, row in zip(sorted(mixed, key=cost), sorted(rows, key=cost, reverse=True)):
            step.extend(row)
    return mixed if max(map(len, mixed)) <= size else batches


def _fill_choices(batches, capacities, lengths, single, multi, batch_size):
    """Share remaining slots proportionally, using short answers to balance prompt costs."""
    mean = sum(lengths) / len(lengths)
    budgets = [cap * mean for cap in capacities]
    free = [cap - len(row) for cap, row in zip(capacities, batches)]
    assigned = [round(n * len(single) / (len(single) + len(multi))) for n in accumulate(free, initial=0)]
    counts = [b - a for a, b in zip(assigned, assigned[1:])]

    # An exceptionally long document needs enough short neighbours for one reference rank.
    single.sort(key=lengths.__getitem__, reverse=True)
    for j, row in enumerate(batches):
        costs = sorted(lengths[i] for i in row)
        if len(row) >= batch_size and costs[-1] + sum(costs[:batch_size - 1]) > batch_size * mean:
            for cost in reversed(costs[:batch_size - 1]):
                if not counts[j] or lengths[single[-1]] >= cost:
                    break
                row.append(single.pop())
                counts[j] -= 1

    # Budget for the remaining single-choice prompts while placing the multi-choice ones.
    single_mean = sum(lengths[i] for i in single) / max(1, len(single))
    _fill_by_length(batches, [c - n for c, n in zip(capacities, counts)],
                    [b - n * single_mean for b, n in zip(budgets, counts)], multi, lengths)
    _fill_by_length(batches, capacities, budgets, single, lengths)


def fixed_batches(lengths, target_lengths, task_groups, batch_size, world_size, seed):
    """Balance supervised tokens by task on the two reference vocabularies."""
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    size = world_size * batch_size
    full, tail = divmod(len(order), size)
    capacities = [size] * full + ([tail] if tail else [])
    batches = [[] for _ in capacities]
    groups = defaultdict(list)
    for i in order:
        groups[task_groups[i]].append(i)

    single, multi = groups.pop('单选', []), groups.pop('多选', [])
    supervised = [0.] * len(batches)
    bodies = [0] * len(batches)
    total_a, total_b = map(sum, zip(*target_lengths))
    bundles = []
    for group in sorted(groups.values(), key=lambda ids: sum(sum(target_lengths[i]) for i in ids), reverse=True):
        task_a, task_b = map(sum, zip(*(target_lengths[i] for i in group)))
        group.sort(key=lambda i: max(target_lengths[i][0] / task_a, target_lengths[i][1] / task_b), reverse=True)
        queue = [(0., supervised[j] / cap, bodies[j] / cap, j)
                 for j, cap in enumerate(capacities) if len(batches[j]) < cap]
        heapify(queue)
        rows = [[] for _ in capacities]
        for i in group:
            load, _, _, j = heappop(queue)
            rows[j].append(i)
            x, y = target_lengths[i]
            supervised[j] += x / total_a + y / total_b
            bodies[j] += lengths[i]
            cap = capacities[j]
            if len(batches[j]) + len(rows[j]) < cap:
                # Dividing by capacity gives the partial update its proportional quota.
                load += (x / task_a + y / task_b) / cap
                heappush(queue, (load, supervised[j] / cap, bodies[j] / cap, j))
        for step, row in zip(batches, rows):
            step.extend(row)
        bundles.append(rows[:full])

    if single or multi:
        if full > 1:
            choice_mean = sum(lengths[i] for i in single + multi) / (len(single) + len(multi))
            batches[:full] = _mix_tasks(batches[:full], bundles, lengths, choice_mean, size)
        _fill_choices(batches, capacities, lengths, single, multi, batch_size)
    for batch in batches:
        rng.shuffle(batch)
    complete = batches[:full]
    rng.shuffle(complete)
    return complete + batches[full:]


class _BatchSampler(Sampler):
    # Accelerate shards the global schedule once and forwards set_epoch via sampler.
    batch_size = None
    drop_last = False

    @property
    def sampler(self):
        return self

    def __len__(self):
        return len(self.batches)


class FixedBatchSampler(_BatchSampler):
    def __init__(self, batches, parts, lengths):
        # Older comparisons use one common schedule. New SFT jobs store one per epoch.
        self.epochs = batches['epochs'] if isinstance(batches, dict) else [batches]
        self.parts, self.lengths = parts, lengths
        self.epoch = None
        self.set_epoch(0)

    def set_epoch(self, epoch):
        index = int(epoch) % len(self.epochs)
        if self.epoch == index:
            return
        self.epoch = index
        parts, lengths = self.parts, self.lengths
        self.batches = []
        for step in self.epochs[index]:
            width, extra = divmod(len(step), parts)
            capacities = [width + (i < extra) for i in range(parts)]
            shards = [[] for _ in capacities]
            order = sorted(step, key=lengths.__getitem__)
            active = min(len(step), parts)
            cost = sum(lengths[i] for i in step)
            # If even the shortest neighbours exceed the mean, settle this shard first.
            while active > 1:
                width = capacities[active - 1] - 1
                packed = lengths[order[-1]] + sum(lengths[i] for i in order[:width])
                if packed * active <= cost:
                    break
                active -= 1
                shards[active] = [order.pop(), *order[:width]]
                del order[:width]
                cost -= packed
            _fill_by_length(shards[:active], capacities[:active], [cost / active] * active, order, lengths)
            self.batches.extend(shard or [-1] for shard in shards)

    def __iter__(self):
        return iter(self.batches)


class TokenBudgetSampler(_BatchSampler):
    def __init__(self, lengths, budget, *, world_size, seed, prefix_length=0,
                 best_fit_only=False, windows_per_step=None):
        self.best_fit_only = best_fit_only
        self.lengths, self.budget = lengths, budget - prefix_length
        self.prefix_length = prefix_length
        self.world_size, self.seed, self.epoch = world_size, seed, 0
        # A 24-window CPT update on five cards has one zero-loss slot.
        self.group_size = windows_per_step or world_size
        self.padding = -self.group_size % world_size
        self.batches = self._pack()
        self._groups = self._group_batches()

    def _pack(self):
        order = list(range(len(self.lengths)))
        initial_bins = 0
        if self.best_fit_only:
            random.Random(self.seed + self.epoch).shuffle(order)
            initial_bins = math.ceil(sum(self.lengths) / (self.budget * self.group_size)) * self.group_size
        order.sort(key=self.lengths.__getitem__, reverse=True)
        bins, free, free_mask = [], {}, 0
        for index in order:
            n = self.lengths[index]
            available = free_mask >> n
            if available and len(bins) >= initial_bins:
                # Spread long segments first. Once even the largest gap cannot fit two
                # segments of this length, use best fit to leave room for shorter ones.
                largest_gap = free_mask.bit_length() - 1
                remaining = (largest_gap if initial_bins and largest_gap >= 2 * n
                             else n + (available & -available).bit_length() - 1)
                j = free[remaining].popleft() if self.best_fit_only else free[remaining].pop()
                if not free[remaining]:
                    free_mask &= ~(1 << remaining)
                bins[j].append(index)
            else:
                j, remaining = len(bins), self.budget
                bins.append([index])
            remaining -= n
            free.setdefault(remaining, deque()).append(j)
            free_mask |= 1 << remaining
        if not self.best_fit_only:
            self._balance(bins)
            bins = self._balance_samples(bins, order)
        return bins

    def _balance_samples(self, bins, order):
        """Compare the best-fit bins with a length-balanced partition."""
        candidate = [[] for _ in bins]
        heap = [(0, 0, j) for j in range(len(bins))]
        for index in order:
            load, count, j = heappop(heap)
            candidate[j].append(index)
            heappush(heap, (load + self.lengths[index], count + 1, j))
        self._balance(candidate)
        loads = [sum(self.lengths[i] for i in batch) for batch in candidate]
        if any(not batch or load > self.budget for batch, load in zip(candidate, loads)):
            return bins
        score = (sum(len(batch)**2 for batch in candidate), sum(load**2 for load in loads))
        baseline = (sum(len(batch)**2 for batch in bins),
                    sum(sum(self.lengths[i] for i in batch)**2 for batch in bins))
        return candidate if score < baseline else bins

    def _balance(self, bins):
        """Swap samples between the fullest and emptiest bins without splitting them."""
        loads = [sum(self.lengths[i] for i in b) for b in bins]
        for _ in range(8):
            changed = False
            order = sorted(range(len(bins)), key=lambda j:(loads[j], j))
            for low, high in zip(order[:len(order)//2], reversed(order)):
                difference = loads[high]-loads[low]
                if difference <= 1:
                    continue
                smaller = sorted((self.lengths[i], i) for i in bins[low])
                best = (0, None)
                for a in bins[high]:
                    length = self.lengths[a]
                    candidates = []
                    if len(bins[high]) > 1:
                        candidates.append((length, None))
                    position = bisect_left(smaller, (length-difference/2, -1))
                    for j in (position-1, position):
                        if 0 <= j < len(smaller):
                            n, b = smaller[j]
                            candidates.append((length-n, b))
                    for delta, b in candidates:
                        gain = 2*delta*(difference-delta)
                        if 0 < delta < difference and loads[low]+delta <= self.budget and gain > best[0]:
                            best = (gain, (a,b,delta))
                if best[1] is not None:
                    a,b,delta = best[1]
                    bins[high].remove(a); bins[low].append(a)
                    if b is not None:
                        bins[low].remove(b); bins[high].append(b)
                    loads[high] -= delta; loads[low] += delta
                    changed = True
            if not changed:
                break

    def _group_batches(self):
        """Balance samples per distributed step, with attention cost as a tie-break."""
        counts = [len(batch) for batch in self.batches]
        costs = [sum(self.lengths[i]**2 + 2*self.prefix_length*self.lengths[i] for i in batch)
                 for batch in self.batches]
        order = list(range(len(self.batches)))
        if not self.best_fit_only and self.world_size > 1:
            order.sort(key=costs.__getitem__)
        padding = -len(order) % self.group_size
        order.extend(range(len(order), len(order) + padding))
        counts.extend([0] * padding)
        costs.extend([0] * padding)
        if self.best_fit_only:
            # Deal windows in alternating directions so each step mixes long and short segments.
            order.sort(key=lambda j: (counts[j], -costs[j]))
            steps = len(order) // self.group_size
            bands = [order[i:i + steps] for i in range(0, len(order), steps)]
            for band in bands[1::2]:
                band.reverse()
            return list(zip(*bands))
        groups = [order[i:i+self.world_size] for i in range(0, len(order), self.world_size)]
        if self.world_size == 1:
            return groups
        loads = [sum(counts[j] for j in group) for group in groups]
        for _ in range(8):
            changed = False
            ranked = sorted(range(len(groups)), key=lambda g: (loads[g], g))
            for low, high in zip(ranked[:len(ranked)//2], reversed(ranked)):
                difference = loads[high] - loads[low]
                if difference <= 1:
                    continue
                old_cost = max(costs[j] for j in groups[low]) + max(costs[j] for j in groups[high])
                best = None
                for a, high_id in enumerate(groups[high]):
                    for b, low_id in enumerate(groups[low]):
                        delta = counts[high_id] - counts[low_id]
                        if not 0 < delta < difference:
                            continue
                        gain = 2*delta*(difference-delta)
                        high_cost = max(costs[low_id] if k == a else costs[j]
                                        for k, j in enumerate(groups[high]))
                        low_cost = max(costs[high_id] if k == b else costs[j]
                                       for k, j in enumerate(groups[low]))
                        key = (-gain, high_cost + low_cost - old_cost, a, b)
                        if best is None or key < best[0]:
                            best = (key, a, b, delta)
                if best is not None:
                    _, a, b, delta = best
                    groups[high][a], groups[low][b] = groups[low][b], groups[high][a]
                    loads[high] -= delta
                    loads[low] += delta
                    changed = True
            if not changed:
                break
        return groups

    def set_epoch(self, epoch):
        if self.epoch != int(epoch):
            self.epoch = int(epoch)
            if self.best_fit_only:
                self.batches = self._pack()
                self._groups = self._group_batches()

    def __len__(self):
        return len(self._groups) * (self.group_size + self.padding)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        groups = [list(group) for group in self._groups]
        rng.shuffle(groups)
        for group in groups:
            rng.shuffle(group)
            for j in group:
                batch = list(self.batches[j]) if j < len(self.batches) else [-1]
                rng.shuffle(batch)
                yield batch
            for _ in range(self.padding):
                yield [-1]


class BalancedCPTSampler(_BatchSampler):
    """Assign whole packed windows to optimizer steps, then shard once across ranks."""

    def __init__(self, dataset, window, windows_per_step, seed):
        self.dataset = dataset
        self.window = window
        self.width = windows_per_step
        self.seed = seed
        self.epoch = None
        self.reverse = set()
        rng = random.Random(seed)
        for lang in ('yi_zh', 'yi_en'):
            pairs = [i for i in dataset.pivots if dataset.groups[i] == lang]
            rng.shuffle(pairs)
            pairs.sort(key=dataset.lengths.__getitem__)
            self.reverse.update(pairs[rng.randrange(2)::2])
        self.steps = math.ceil(sum(dataset.lengths) / (window * self.width))
        self.set_epoch(0)

    def pack_windows(self, order):
        """Fit whole documents, starting at the minimum possible number of updates."""
        lengths = self.dataset.lengths
        buckets = defaultdict(list)
        for i in order:
            buckets[lengths[i]].append(i)
        sizes = sorted(buckets)
        windows = []
        remaining = sum(lengths)
        count = self.steps * self.width

        def take(size):
            batch.append(buckets[size].pop())
            if not buckets[size]:
                sizes.pop(bisect_left(sizes, size))
            return size

        # Prefer an exact single or two-document complement before the largest fit.
        # Switch to balancing the tail once its largest item fits above the mean load.
        while sizes and remaining > (count - len(windows)) * (self.window - sizes[-1]):
            if len(windows) == count:
                return None
            batch = []
            left = self.window - take(sizes[-1])
            while sizes and left >= sizes[0]:
                if buckets.get(left):
                    left -= take(left)
                    break
                last = bisect_left(sizes, left) - 1
                first = bisect_left(sizes, (left + 1) // 2)
                for j in range(last, first - 1, -1):
                    a = sizes[j]
                    b = left - a
                    if buckets.get(b) and (a != b or len(buckets[b]) >= 2):
                        left -= take(a) + take(b)
                        break
                else:
                    left -= take(sizes[last])
            remaining -= self.window - left
            windows.append(batch)

        heap = [(0, j) for j in range(len(windows), count)]
        windows.extend([] for _ in heap)
        for size in reversed(sizes):
            for i in buckets[size]:
                load, j = heappop(heap)
                windows[j].append(i)
                heappush(heap, (load + size, j))
        return windows

    def pack(self, rng):
        order = list(range(len(self.dataset)))
        rng.shuffle(order)
        windows = self.pack_windows(order)
        while windows is None:
            self.steps += 1
            windows = self.pack_windows(order)
        assert all(windows)
        groups = [[] for _ in range(self.steps)]
        counts = [len(batch) for batch in windows]
        ordinary = []
        parallel = defaultdict(list)
        for j, batch in enumerate(windows):
            lang = next((self.dataset.groups[i] for i in batch if i in self.dataset.pivots), None)
            if lang:
                parallel[lang].append(j)
            else:
                ordinary.append(j)
        # Spread scarce language pairs across the entire epoch, even when some steps have none.
        for ids in parallel.values():
            rng.shuffle(ids)
            offset = rng.randrange(self.steps)
            for k, j in enumerate(ids):
                groups[(offset + k * self.steps // len(ids)) % self.steps].append(j)
        # Randomize ties so equal-count windows do not repeat the length-sorted order each epoch.
        rng.shuffle(ordinary)
        mean = len(order) / self.steps
        _fill_by_length(groups, [self.width]*self.steps, [mean]*self.steps, ordinary, counts)
        result = []
        for group in groups:
            rng.shuffle(group)
            for j in group:
                rng.shuffle(windows[j])
                result.append(windows[j])
        return result

    def set_epoch(self, epoch):
        if self.epoch != int(epoch):
            self.epoch = int(epoch)
            self.batches = self.pack(random.Random(self.seed + self.epoch))

    def __iter__(self):
        # Send the orientation with the index so persistent workers never use stale epoch state.
        for batch in self.batches:
            yield [(i, self.dataset.pivots[i])
                   if i in self.dataset.pivots and ((i in self.reverse) ^ bool(self.epoch % 2))
                   else i for i in batch]


class ScheduledDataset(Dataset):
    """Negative index denotes a zero-loss alignment batch, never a real sample."""
    def __init__(self, dataset, epoch_sampler=None):
        self.dataset = dataset
        self.epoch_sampler = epoch_sampler

    def set_epoch(self, epoch):
        # Resume adds another SkipBatchSampler wrapper, hiding nested sampler hooks.
        if self.epoch_sampler is not None:
            self.epoch_sampler.set_epoch(epoch)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            row, cut = index
            ids = self.dataset[row]['input_ids']
            ids = ids[cut+1:-1] + [ids[cut]] + ids[:cut] + [ids[-1]]
            return {'input_ids': ids, 'labels': ids}
        if index < 0:
            return {'input_ids':[0,0], 'labels':[-100,-100], 'attention_mask':[1,1], '_dummy':True}
        return self.dataset.get_body(index) if hasattr(self.dataset,'get_body') else self.dataset[index]


def prepend_prefix(item, prefix):
    """One native materializer for ordinary samples and independent packing."""
    item = dict(item)
    n = len(prefix)
    if not n or item.get('_general'):
        return item
    for name,head in (('input_ids',prefix),('labels',[-100]*n),
                      ('attention_mask',[1]*n),('mm_token_type_ids',[0]*n)):
        item[name] = [*head,*item[name]]
    if '_semantic' in item:
        item['_semantic'] = [(a+n, b+n, key) for a, b, key in item['_semantic']]
    item['position_ids'] = [list(range(n))+[v+n for v in axis] for axis in item['position_ids']]
    return item


class PackedCollator:
    def __init__(self, tokenizer, token_budget, *, system_prefix_ids=(), shared_system_prefix=False,
                 pad_to_multiple_of=None, conv_seq_idx=False, semantic_bank=None):
        self.token_budget = token_budget
        self.pad_to_multiple_of = pad_to_multiple_of
        self.conv_seq_idx = conv_seq_idx
        self.pad_token_id = tokenizer.pad_token_id
        self.prefix = tuple(system_prefix_ids)
        self.shared = shared_system_prefix and bool(self.prefix)
        self.semantic_bank = semantic_bank

    def __call__(self, items):
        p = len(self.prefix)
        general = [x for x in items if x.get('_general')] if self.shared else []
        shared_count = len(items) - len(general)
        shared = self.shared and shared_count > 0
        if shared:
            # Keep general examples at their native positions, outside the Yi prefix.
            items = [dict(x,position_ids=[[v+p for v in axis] for axis in x['position_ids']])
                     if not x.get('_dummy',False) else dict(x) for x in items if not x.get('_general')] + general
        else:
            items = [prepend_prefix(x,self.prefix) if not x.get('_dummy',False) else dict(x) for x in items]
        real = [x for x in items if not x.get('_dummy', False)]
        if shared:
            items = [{'input_ids':list(self.prefix),'labels':[-100]*p,'_dummy':not bool(real)},*items]
        length = sum(len(x['input_ids']) for x in items)
        remaining = -length % self.pad_to_multiple_of if self.pad_to_multiple_of else self.token_budget - length

        # Independent short padding segments avoid quadratic attention on padding.
        while remaining > 0:
            n = min(remaining, 128)
            items.append({'input_ids':[self.pad_token_id]*n, 'labels':[-100]*n, '_dummy':True})
            remaining -= n
        lengths = tuple(len(x['input_ids']) for x in items)
        batch = {'input_ids':torch.tensor([[v for x in items for v in x['input_ids']]], dtype=torch.long)}
        isolated_labels = []
        positions, mm_types, active = [], [], []
        for x,n in zip(items,lengths):
            labels = list(x['labels'])
            # No target may use the preceding packed sample's last activation.
            labels[0] = -100
            isolated_labels.extend(labels)
            positions.append(torch.as_tensor(x['position_ids'], dtype=torch.long)
                             if 'position_ids' in x else torch.arange(n).expand(4, -1))
            mm_types.extend(x['mm_token_type_ids'] if 'mm_token_type_ids' in x else [0]*n)
            active.extend([not x.get('_dummy',False)]*n)
        batch['labels'] = torch.tensor([isolated_labels], dtype=torch.long)
        batch['loss_positions'] = batch['labels'][0, 1:].ne(-100).nonzero(as_tuple=True)[0]
        batch['position_ids'] = torch.cat(positions, dim=-1).unsqueeze(1)
        batch['mm_token_type_ids'] = torch.tensor([mm_types], dtype=torch.long)
        batch['_activation_mask'] = torch.tensor([active], dtype=torch.bool)
        branches = lengths[1:] if shared else lengths
        batch['pack_lengths'] = branches
        if shared:
            batch['prefix_length'] = p
        cu = torch.tensor([0, *accumulate(branches)], dtype=torch.int32)
        if shared and general:
            batch['general_cu'] = cu[shared_count:] - cu[shared_count]
        longest = max(branches)
        batch.update(cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=longest, max_length_k=longest)
        if self.conv_seq_idx:
            batch['seq_idx'] = torch.repeat_interleave(
                torch.arange(len(branches), dtype=torch.int32), cu.diff().long()).unsqueeze(0)
        batch['attention_mask'] = {'full_attention':None, 'linear_attention':None}
        grids, features = [], []
        for x in real:
            image_grids = x.get('image_grid_thw', [])
            if len(image_grids):
                feature = x['_vision_features']
                features.append(feature)
                grids.extend(torch.as_tensor(image_grids).tolist())
        if grids:
            batch['image_grid_thw'] = torch.tensor(grids, dtype=torch.long)
            batch['_vision_features'] = torch.cat(features, dim=0)
        batch['_batch_stats'] = {'samples': len(real)}
        if self.semantic_bank is not None:
            from .semantic import pack_supervision
            batch['semantic'] = pack_supervision(items, self.semantic_bank)
        return batch
