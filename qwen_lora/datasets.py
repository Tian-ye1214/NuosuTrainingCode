"""Native tokens, deterministic cached splits and answer-only labels."""
import hashlib
import json
import math
import os
import random
from collections import defaultdict
from functools import lru_cache
from itertools import accumulate, islice
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from torch.utils.data import Dataset
from .config import write_json


def training_record(record, folder):
    item = dict(instruction=record['instruction'].strip(), input=record.get('input', '').strip(),
                output=record['output'].strip(), history=record.get('history', []))
    item['images'] = [str((folder / Path(image).expanduser()).resolve()) for image in record.get('images', [])]
    if record.get('category') == '通用':
        item['_general'] = True
    return item


def load_alpaca(path, *, ablation=False):
    path = Path(path)
    result = []
    for index, record in enumerate(json.loads(path.read_bytes())):
        item = training_record(record, path.parent)
        if ablation:
            source = record['source']
            item.update(index=index, type=record['type'], category=record['category'],
                        source={k: source[k] for k in ('file', 'primary_row', 'direction', 'subtype', 'answer_format',
                                                        'relation', 'language')
                                if k in source})
            if record['type'] in ('单选', '多选'):
                item['options'] = source['difficulty_basis']['options']
            if source.get('subtype') == '选项式':
                blanks = sorted((ref['blank'], ref['option']) for ref in source['references'] if 'blank' in ref)
                item['answers'] = [letter for _, letter in blanks]
        result.append(item)
    return result


def training_records(cfg, processor):
    records = load_alpaca(cfg.data.train_file)
    ratio = cfg.data.validation_ratio
    if cfg.task_evaluation or not ratio:
        return records
    strata = defaultdict(list)
    for index, record in enumerate(records):
        length = native_encoded_length(record, processor, cfg.data.system_prompt)
        strata[bool(record['images']), length.bit_length()].append(index)
    rng = random.Random(cfg.data.seed)
    size = min(len(records) - 1, max(1, math.ceil(len(records) * ratio)))
    quotas = {key: int(len(ids) * ratio) for key, ids in strata.items()}
    order = sorted(strata, key=lambda key: (quotas[key] - len(strata[key]) * ratio, key))
    for key in order[:size - sum(quotas.values())]:
        quotas[key] += 1
    train_ids = []
    for key, ids in sorted(strata.items()):
        rng.shuffle(ids)
        train_ids.extend(ids[quotas[key]:])
    rng.shuffle(train_ids)
    return [records[i] for i in train_ids]


def make_messages(record: dict, system_prompt: str = "") -> list[dict]:
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    for question, answer in record.get('history', []):
        messages.extend([{'role':'user', 'content':question}, {'role':'assistant', 'content':answer}])
    content = record["instruction"]
    if record.get("input"):
        content += "\n\n" + record["input"]
    messages.append({"role": "user", "content": content})
    images = record.get('images', [])
    if not images:
        return messages
    image_index = 0
    for message in messages:
        if image_index >= len(images):
            break
        if message['role'] != 'user':
            continue
        pieces = message['content'].split('<image>')
        content = []
        for i, piece in enumerate(pieces):
            if piece:
                content.append({'type':'text', 'text':piece})
            if image_index < len(images) and (i < len(pieces)-1 or message is messages[-1]):
                content.append({'type':'image', 'image':images[image_index]})
                image_index += 1
        message['content'] = content
    return messages

def render_chat(processor, messages, add_generation_prompt):
    tokenizer = getattr(processor, 'tokenizer', processor)
    return tokenizer.apply_chat_template(messages, chat_template=processor.chat_template, tokenize=False,
                                         add_generation_prompt=add_generation_prompt, enable_thinking=False)


def _render_native_record(record, tokenizer, *, with_answer_spans=True, prompt_only=False):
    processor = tokenizer if hasattr(tokenizer, 'image_processor') else None
    template = tokenizer
    tokenizer = processor.tokenizer if processor is not None else tokenizer
    images = record.get('images', [])
    grids = []
    if images:
        from .vision import image_grid
        grids = [image_grid(image, processor) for image in images]
    messages = make_messages(record)

    def render(messages, add_generation_prompt=False):
        text = render_chat(template, messages, add_generation_prompt)
        if not add_generation_prompt:
            text = text[:-1]
        if images:
            parts = text.split(processor.image_token)
            expanded = parts[0]
            for i, part in enumerate(parts[1:]):
                token_count = math.prod(grids[i]) // processor.image_processor.merge_size**2
                expanded += processor.image_token * token_count + part
            text = expanded
        return text

    if prompt_only:
        return tokenizer, processor, grids, [], render(messages, add_generation_prompt=True)
    messages.append({"role": "assistant", "content": record["output"]})
    full = render(messages)
    answer_spans = []
    if with_answer_spans:
        for i, message in enumerate(messages):
            if message['role'] == 'assistant':
                start = len(render(messages[:i], add_generation_prompt=True))
                end = len(full) if i == len(messages)-1 else len(render(messages[:i+1]))
                answer_spans.append((start, end))
    return tokenizer,processor,grids,answer_spans,full

def native_encoded_length(record, processor, system_prompt):
    """Exact full length with native image expansion; no labels, MRoPE or pixels."""
    prefix = system_prefix_ids(processor,system_prompt)
    tokenizer,_,_,_,full = _render_native_record(record,processor,with_answer_spans=False)
    return len(prefix) + len(tokenizer(full,add_special_tokens=False)['input_ids'])

@lru_cache(maxsize=8)
def system_prefix_ids(processor, system_prompt):
    """Extract the native system prefix using an empty user placeholder."""
    if not system_prompt:
        return ()
    tokenizer = getattr(processor,'tokenizer',processor)
    user = {'role':'user','content':''}
    body = render_chat(processor, [user], True)
    full = render_chat(processor, [{'role':'system','content':system_prompt},user], True)
    prefix = full[:-len(body)]
    return tuple(tokenizer(prefix,add_special_tokens=False)['input_ids'])

def encoded_length(item, shared_system_prefix=False):
    """Per-sample cost; a shared prefix is reserved once by the sampler."""
    return len(item['input_ids']) + (0 if shared_system_prefix else item.get('_prefix_length',0))


def generation_samples(dataset, tokenizer, *, max_new_tokens):
    """One generation target for every answer already scored by the Trainer."""
    samples = []
    for index, item in enumerate(dataset.items):
        if 'prompt_ids' in item:
            sample = dict(record=index, prompt_ids=item['prompt_ids'])
            if item['image_paths']:
                cache = dataset.get_vision_cache()
                sample['image_cache_paths'] = [str(cache.path(p)) for p in item['image_paths']]
            samples.append(sample)
            continue
        labels = item['labels']
        image_paths = item.get('image_paths', [])
        image_starts, image_cache_paths = [], []
        if image_paths:
            image_tokens = item['mm_token_type_ids']
            image_starts = [i for i, token in enumerate(image_tokens) if token and
                            (i == 0 or not image_tokens[i - 1])]
            cache = dataset.get_vision_cache()
            image_cache_paths = [str(cache.path(path)) for path in image_paths]
        start, turn = None, 0
        for position in range(len(labels) + 1):
            supervised = position < len(labels) and labels[position] != -100
            if supervised and start is None:
                start = position
            if not supervised and start is not None:
                sample = dict(record=index, turn=turn,
                    prompt_ids=item['input_ids'][:start], reference_ids=labels[start:position])
                image_count = sum(i < start for i in image_starts)
                if image_count:
                    sample['image_cache_paths'] = image_cache_paths[:image_count]
                samples.append(sample)
                start, turn = None, turn + 1
    return dict(prefix_ids=list(dataset._system_prefix_ids), samples=samples, max_tokens=max_new_tokens)


def load_image_features(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def generation_prompt(prefix_ids, sample, image_token_id, load_image):
    ids = sample['prompt_ids']
    paths = sample.get('image_cache_paths')
    if not paths:
        return {'prompt_token_ids': prefix_ids + ids}

    # vLLM expands one placeholder per image using the cached grid.
    tokens = [token for i, token in enumerate(ids)
              if token != image_token_id or i == 0 or ids[i - 1] != token]
    images = [load_image(path) for path in paths]
    embeds = [image['features'] for image in images]
    return {
        'prompt_token_ids': prefix_ids + tokens,
        'multi_modal_data': {'image': {
            'image_embeds': embeds[0] if len(embeds) == 1 else torch.cat(embeds),
            'image_grid_thw': torch.cat([image['image_grid_thw'].reshape(-1, 3) for image in images]),
        }},
        'multi_modal_uuids': {'image': [image['key'] for image in images]},
    }


def encode_record(record, tokenizer, max_length, *, model_config_path):
    tokenizer, processor, grids, answer_spans, full = _render_native_record(record, tokenizer)
    encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    full_ids = encoded['input_ids']
    ids = full_ids[:max_length]
    images = record.get('images', [])
    if grids and len(ids) < len(full_ids):
        # Keep image metadata aligned and stop before any incomplete image block.
        starts = [i for i in range(len(full_ids)-1)
                  if full_ids[i] == processor.vision_start_token_id and full_ids[i+1] == processor.image_token_id]
        retained = 0
        for start, grid in zip(starts, grids):
            end = start + math.prod(grid) // processor.image_processor.merge_size**2 + 2
            if end > len(ids):
                ids = ids[:start]
                break
            retained += 1
        images, grids = images[:retained], grids[:retained]
    labels = [token if any(begin <= start < end for begin, end in answer_spans) else -100
              for token,(start,_) in zip(ids, encoded['offset_mapping'])]
    if not any(label != -100 for label in labels[1:]):
        return None
    mm_types = [int(token == processor.image_token_id) if processor is not None else 0 for token in ids]
    from .vision import native_positions
    return dict(input_ids=ids, attention_mask=[1]*len(ids), labels=labels,
        image_paths=images, image_grid_thw=grids, mm_token_type_ids=mm_types,
        position_ids=native_positions(ids, mm_types, grids, model_config_path),
        modality='image' if grids else 'text')


class PretrainingDataset(Dataset):
    """All CPT ranks read the same memory-mapped token stream."""
    _system_prefix_ids = ()

    def __init__(self, cfg, tokenizer):
        source = Path(cfg.data.train_file)
        limit = cfg.training.max_tokens_per_batch
        self.balanced = cfg.data.window_order == 'mixed_balanced'
        if self.balanced:
            digest = hashlib.sha256()
            with source.open('rb') as stream:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(block)
            digest.update(tokenizer.backend_tokenizer.to_str().encode())
            self.cache_key = f'mixed-v1-{limit}-{digest.hexdigest()[:24]}'
        else:
            model = Path(tokenizer.name_or_path).name
            self.cache_key = f'bfd-split-v1-{source.stem}-{source.stat().st_mtime_ns}-{model}-{limit}'
        self.path = Path(cfg.data.cache_dir) / f'pt-{self.cache_key}.bin'
        index = self.path.with_suffix('.json' if self.balanced else '.lengths.json')
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.path.parent) as folder:
                temp = Path(folder) / self.path.name
                with source.open(encoding='utf-8-sig') as stream, temp.open('wb') as out:
                    docs = map(json.loads, filter(str.strip, stream))
                    encode = self._balanced_index if self.balanced else self._split_index
                    metadata = encode(docs, tokenizer, limit, out)
                pending = Path(folder) / index.name
                write_json(pending, metadata)
                pending.replace(index)
                temp.replace(self.path)
        metadata = json.loads(index.read_bytes())
        if self.balanced:
            self.lengths, self.groups, pivots = metadata
            self.pivots = {int(i): cut for i, cut in pivots.items()}
        else:
            self.lengths = metadata
        self.offsets = list(accumulate(self.lengths, initial=0))
        self._tokens = None

    @staticmethod
    def _balanced_index(docs, tokenizer, limit, out):
        lengths, groups, pivots = [], [], {}
        separator, = tokenizer.encode('\n\n', add_special_tokens=False)
        while batch := list(islice(docs, 256)):
            rows = tokenizer([d['text'] for d in batch], add_special_tokens=False)['input_ids']
            for doc, ids in zip(batch, rows):
                if 'translation' in doc:
                    pivots[len(lengths)] = len(ids)
                    ids.append(separator)
                    ids.extend(tokenizer.encode(doc['translation'], add_special_tokens=False))
                    assert 512 <= len(ids) - 1 and len(ids) < limit
                ids.append(tokenizer.eos_token_id)
                np.asarray(ids, dtype='<u4').tofile(out)
                # Even cuts avoid a tiny residual window at the end of a long article.
                parts = math.ceil(len(ids) / limit)
                size, extra = divmod(len(ids), parts)
                lengths.extend(size + (i < extra) for i in range(parts))
                groups.extend([doc['group']] * parts)
        return lengths, groups, pivots

    @staticmethod
    def _split_index(docs, tokenizer, limit, out):
        bos = tokenizer.bos_token if getattr(tokenizer, 'add_bos_token', False) else ''
        texts = (bos + '\n\n'.join(d[k] for k in ('text', 'translation') if k in d) + tokenizer.eos_token
                 for d in docs)
        lengths = []
        while batch := list(islice(texts, 1000)):
            for ids in tokenizer(batch, add_special_tokens=False)['input_ids']:
                np.asarray(ids, dtype='<u4').tofile(out)
                lengths.extend(min(limit, len(ids) - i) for i in range(0, len(ids), limit))
        return lengths

    @property
    def tokens(self):
        if self._tokens is None:
            self._tokens = np.memmap(self.path, mode='r', dtype='<u4')
        return self._tokens

    def __getstate__(self):
        # Spawned workers reopen the same file instead of pickling the entire map.
        return {**self.__dict__, '_tokens': None}

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, index):
        index = range(len(self))[index]
        ids = self.tokens[self.offsets[index]:self.offsets[index + 1]].tolist()
        return {'input_ids': ids, 'labels': ids}


class AlpacaDataset(Dataset):
    def __init__(self, records, tokenizer, max_length, system_prompt='', *, model_config_path=None, prompt_only=False):
        self.items, self.records = [], []
        self.vision_cache = None
        self._vision_cache_args = None
        self._system_prefix_ids = system_prefix_ids(tokenizer, system_prompt)
        length = len(self._system_prefix_ids)
        for record in records:
            if prompt_only:
                tok, _, _, _, prompt = _render_native_record(record, tokenizer, prompt_only=True)
                ids = tok(prompt, add_special_tokens=False)['input_ids']
                if length + len(ids) > max_length:
                    import sys
                    sys.exit(f"样本 {record['index']} 的提示词超过评测长度 {max_length}")
                self.items.append(dict(prompt_ids=ids, image_paths=record['images']))
                self.records.append(record)
                continue
            prefix_length = 0 if record.get('_general') else length
            item = encode_record(record, tokenizer, max_length-prefix_length, model_config_path=model_config_path)
            if item is not None:
                if prefix_length:
                    item['_prefix_length'] = prefix_length
                if record.get('_general'):
                    item['_general'] = True
                self.items.append(item)
                self.records.append(record)
    def __len__(self):
        return len(self.items)
    def __getitem__(self, index):
        from .batching import prepend_prefix
        return prepend_prefix(self.get_body(index), self._system_prefix_ids)

    def get_vision_cache(self):
        if self.vision_cache is None:
            from .vision import VisionCache
            self.vision_cache = VisionCache(*self._vision_cache_args)
        return self.vision_cache

    def get_body(self, index):
        item = dict(self.items[index])
        item.pop('_prefix_length', None)
        paths = item.get('image_paths', [])
        if paths:
            cache = self.get_vision_cache()
            features = [cache.get(p)['features'] for p in paths]
            item['_vision_features'] = features[0] if len(features) == 1 else torch.cat(features)
        return item

def cached_dataset(records, tokenizer, max_length, system_prompt, cache_dir, *,
                   vision_cache_dir=None, model_config_path=None, cfg=None, prompt_only=False):
    """Cache expanded native tokens/positions; attach image features lazily on read.
    A processor may be passed in place of the historical tokenizer. Supplying no
    vision_cache_dir intentionally supports metadata-only dataset preparation.
    """
    if cfg is not None:
        model_config_path = model_config_path or cfg.model.path
        vision_cache_dir = vision_cache_dir or getattr(getattr(cfg,'vision',None),'cache_dir',None)
    processor = tokenizer if hasattr(tokenizer, 'image_processor') else None
    actual_tokenizer = processor.tokenizer if processor is not None else tokenizer
    template = getattr(tokenizer,'chat_template',None) or actual_tokenizer.chat_template
    identity = {'version':6, 'records':records, 'max_length':max_length,
                'system_prompt':system_prompt, 'template':template,
                'tokenizer':hashlib.sha256(actual_tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
                'eos_token_id':actual_tokenizer.eos_token_id}
    if processor is not None:
        from .vision import processor_identity, image_sha
        identity['processor'] = processor_identity(processor)
        identity['images'] = {path:image_sha(path) for r in records for path in r.get('images',[])}
        config_path = Path(model_config_path or actual_tokenizer.name_or_path) / 'config.json'
        identity['model_config'] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    identity = json.loads(json.dumps(identity, default=str))
    kind = 'prompts' if prompt_only else 'sft'
    path = Path(cache_dir) / f'{kind}-{len(records)}-{max_length}.json' if cache_dir is not None else None
    dataset = None
    if path is not None and path.is_file():
        with path.open(encoding='utf-8') as stream:
            saved = json.load(stream)
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if saved.get('identity') == identity:
            dataset = AlpacaDataset.__new__(AlpacaDataset)
            dataset.items, dataset.records = saved['items'], saved['records']
            dataset._system_prefix_ids = tuple(saved.get('system_prefix_ids',()))
            dataset.cache_hit = True
    if dataset is None:
        dataset = AlpacaDataset(records, tokenizer, max_length, system_prompt, model_config_path=model_config_path,
                                prompt_only=prompt_only)
        dataset.cache_hit = False
        if path is not None:
            write_json(path, {'identity':identity,'items':dataset.items,'records':dataset.records,
                              'system_prefix_ids':dataset._system_prefix_ids})
    dataset.vision_cache = None
    dtype = getattr(getattr(cfg,'vision',None),'dtype','bfloat16')
    # Expanded shards can move tensor offsets, but the visual weights stay frozen.
    vision_source = getattr(getattr(cfg, 'vocab', None), 'base_model', None) or model_config_path
    dataset._vision_cache_args = (vision_cache_dir, processor, vision_source or actual_tokenizer.name_or_path, dtype) if vision_cache_dir and processor else None
    dataset.cache_path = str(path) if path is not None else None
    return dataset
