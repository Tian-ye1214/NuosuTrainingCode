import hashlib
import json
from functools import partial
from pathlib import Path

MAX_DAPO_SAMPLING_ROUNDS = 24


def iter_source(path):
    path = Path(path)
    with path.open(encoding='utf-8-sig') as stream:
        if path.suffix == '.jsonl':
            yield from (json.loads(line) for line in stream if line.strip())
        else:
            yield from json.load(stream)


def read_system_prompt(path):
    return Path(path).read_text(encoding='utf-8')


def normalize(item, index, system_prompt):
    prompt = item['prompt']
    if isinstance(prompt, str):
        prompt = [{'role': 'user', 'content': prompt}]
    else:
        prompt = [dict(message) for message in prompt]
    if system_prompt:
        if prompt[0]['role'] == 'system':
            prompt[0]['content'] = system_prompt + '\n\n' + prompt[0]['content']
        else:
            prompt.insert(0, {'role': 'system', 'content': system_prompt})
    answer = item['answer'] if item['task'] == 'ocr' else item['answer'].strip()
    return dict(item, id=str(item.get('id', index)), prompt=prompt, answer=answer, images=item.get('images', []),
                direction=item.get('direction'), references=item.get('references', []),
                masked_text=item.get('masked_text'), meta=item.get('meta', {}))


def _raw_rows(path, digest):
    for index, item in enumerate(iter_source(path)):
        meta = item.get('meta') or {}
        yield dict(record=json.dumps(item, ensure_ascii=False), id=str(item.get('id', index)), task=item['task'],
                   direction=item.get('direction'), mode=meta.get('mode'), long_sentence=bool(meta.get('long_sentence')))


def _transform(batch, system_prompt, thinking):
    rows = [normalize(json.loads(record), index, system_prompt) for record, index in zip(batch['record'], batch['id'])]
    if thinking:
        for row in rows:
            reminder = '\n\n请在 <think> 与 </think> 之间为本题写一句具体依据，换行按题面格式给出最终答案。'
            if row['task'] not in ('translation', 'ocr'):
                reminder = '\n\n格式示例（计算 2 加 3）\n<think>2 加 3 得到 5。</think>\n\\boxed{5}' + reminder
            if row['task'] == 'judgment':
                reminder += r' 最后一行从 \boxed{对} 和 \boxed{错} 中选择一项。'
            user = row['prompt'][-1]
            if isinstance(user['content'], str):
                user['content'] += reminder
            else:
                user['content'] = [*user['content'], {'type': 'text', 'text': reminder}]
    return {key: [row.get(key) for row in rows] for key in dict.fromkeys(k for row in rows for k in row)}


def training_dataset(path, system_prompt, *, thinking=False):
    from datasets import Dataset, Features, Value
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    features = Features({k: Value('string') for k in ('record', 'id', 'task', 'direction', 'mode')})
    features['long_sentence'] = Value('bool')
    dataset = Dataset.from_generator(_raw_rows, features=features, keep_in_memory=False, writer_batch_size=8,
                                     gen_kwargs=dict(path=str(Path(path).resolve()), digest=digest.hexdigest()))
    return dataset.with_transform(partial(_transform, system_prompt=system_prompt, thinking=thinking))
