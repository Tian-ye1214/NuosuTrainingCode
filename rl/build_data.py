"""从彝汉 SFT 训练语料构造双向 DAPO 题目。"""
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

from .translation import normalize, sentence_meta, split_clauses

ROOT = Path(__file__).resolve().parents[1]

DIRECTIONS = ('zh_to_yi', 'yi_to_zh')
LANGUAGES = ('汉语', '彝文')
TASK_LIMITS = {'single_choice': 4500, 'multiple_choice': 4600, 'judgment': 4750,
               'cloze': 5000, 'order': 5000, 'translation': 5300}
LONG_QUOTAS = ((41, 80, 95), (81, 160, 62), (161, 512, 18))
BOX = r'\boxed{...}'
HAN = r'\u3400-\u9fff'
YI = r'\ua000-\ua4cf'
ZH_WORD = re.compile(rf'[{HAN}A-Za-z0-9·-]{{1,12}}')
YI_WORD = re.compile(rf'[{YI}A-Za-z0-9· -]{{1,24}}')
LIST_MARK = re.compile(r'[、；;]')
SENT_END = re.compile(r'[。！？.!?]$')
SENTENCE_BOUNDARY = re.compile(r'(?:[。！？?!]|(?<!\d)\.|\.(?!\d))+')
SENT_START = re.compile(r'^(?:[我你他她您]|今天|明天|昨天|今年|明年|这里|那里|如果|坐\d+路|从.+到)')
PREDICATE = re.compile(
    r'^(?:是|有|在|想|知道|认识|发现|喜欢|希望|担心|觉得|认为|准备|听|看|说|问|告诉|需要|打算|记得|'
    r'正在|已经|刚才|刚刚|今天|昨天|明天|之前|现在|一直|以前|可以|能|会|要|得|愿意|打电话|学习|工作|'
    r'等|买|卖|吃|喝|睡|坐|去|来|回|走|给|帮|用|把|被|找|住|拿|收到|最|很|太|真|就|只|还|也|没|不)'
)
PRONOUNS = (
    (('我们', 'ꉪꊇ'), ('你们', 'ꆍꊇ'), ('他们', 'ꋀꊇ')),
    (('我', 'ꉡꆹ'), ('你', 'ꆎꆹ'), ('他', 'ꋋꆹ')),
    (('我', 'ꉢ'), ('你', 'ꆏ'), ('他', 'ꋌ')),
)
# Only mutually exclusive values share a slot. The Yi forms of ordinary nouns come from the dictionary.
WORD_SLOTS = {
    '星期': ('星期一', '星期二', '星期三', '星期四', '星期五', '星期六'),
    '月份': tuple(n + '月' for n in '一 二 三 四 五 六 七 八 九 十 十一 十二'.split()),
    '日期': ('今天', '昨天', '明天'),
    '年份': ('今年', '明年', '去年'),
    '季节': ('春天', '夏天', '秋天', '冬天'),
    '家庭成员': ('妈妈', '爸爸', '哥哥', '姐姐', '妹妹', '弟弟'),
    '国家': ('中国', '美国', '法国', '英国', '德国', '日本', '韩国', '泰国', '印度'),
    '语言': ('英语', '法语', '汉语', '彝语', '日语'),
    '颜色': ('白色', '红色', '绿色', '蓝色', '黑色', '黄色'),
    '水果': ('苹果', '香蕉', '葡萄', '橘子', '西瓜', '草莓', '桃子', '梨子'),
    '器官': ('眼睛', '耳朵', '鼻子', '嘴巴'),
}
NEGATIONS = {'不在', '不懂', '不能', '不要', '不见', '不许', '没有', '禁止', '拒绝'}
QUANTITY_WORD = re.compile(r'^(?:三十|[零〇一二三四五六七八九十百千万两\d]+(?:天|月|年|小时|分钟|米|斤|个)|星期[一二三四五六日天])$')
BOUND_NUMBER = re.compile(r'(?<![\d.+−-])\d+(?=路车|岁|年|月|日|号|点|天|小时|分钟|秒|元|块钱|个|本|篇|米|公里|斤)')
ROLE_ORDER = re.compile(r'([我你他])((?:刚刚|刚才|已经|准备|想|先|再|也|会|要|刚|还)?'
                        r'(?:把[^我你他她，,。！？?!]{1,8})?(?:送给|交给|递给|寄给|发给|给))'
                        r'([我你他])([^我你他她，,。！？?!]*)[。.!?！？]?')


@lru_cache(maxsize=100000)
def inventory_key(text):
    """The inventory merges punctuation variants. Scoring uses the independent written-form rule."""
    return ''.join(ch for ch in text if not (ch.isspace() or unicodedata.category(ch).startswith('P')))


def distinct(texts, key=normalize):
    variants = {}
    for text in texts:
        variants.setdefault(key(text), text)
    return list(variants.values())


def headword(zh):
    return not (len(zh) > 2 and (SENT_START.match(zh) or zh.endswith(('吗', '呢', '了', '吧'))))


def dictionary_pair(zh, yi):
    return (all(ZH_WORD.fullmatch(x) for x in LIST_MARK.split(zh))
            and all(YI_WORD.fullmatch(x) for x in LIST_MARK.split(yi))
            and headword(zh))


def natural_sentence(zh, yi):
    return (3 <= len(zh) <= 48 and 2 <= len(yi) <= 75
            and '\n' not in zh + yi and '：' not in zh and '：' not in yi
            and not re.match(r'^\d+[.、]|^意为', zh)
            and (SENT_END.search(zh) or SENT_START.match(zh)))


def source_length(text):
    return len(''.join(text.split()))


def single_sentence(text):
    closing = ' \t\n”’"）)》'
    return ('\n' not in text and not text.rstrip(closing).endswith(('，', ',', '：', ':', '；', ';', '、'))
            and sum(bool(part.strip(closing)) for part in SENTENCE_BOUNDARY.split(text)) == 1)


def load_pairs(path):
    pairs = set()
    text_count = 0
    for row in json.loads(path.read_text(encoding='utf-8')):
        if row.get('images'):
            continue
        text_count += 1
        instruction = row['instruction']
        source, target = row['input'].strip(), row['output'].strip()
        if instruction.index('汉语') < instruction.index('彝文'):
            pairs.add((source, target))
        else:
            pairs.add((target, source))
    return sorted(pairs), text_count


class Anchor(NamedTuple):
    zh_at: int
    yi_at: int
    zh: str
    yi: str

    def end(self, side):
        return self[side] + len(self[side + 2])


def ordered_anchors(anchors):
    """Longest chain of dictionary phrases with the same relative order in both originals."""
    paths = []
    for word in sorted(anchors):
        previous = [chain for chain in paths
                    if chain[-1].end(0) <= word.zh_at and chain[-1].end(1) <= word.yi_at]
        chain = max(previous, key=lambda seq: (len(seq), sum(len(a.zh) + len(a.yi) for a in seq)), default=[])
        paths.append([*chain, word])
    return max(paths, key=lambda seq: (len(seq), sum(len(a.zh) + len(a.yi) for a in seq)), default=[])


def lexical_anchors(zh, yi, lexicon):
    hits = []
    for start in range(len(zh)):
        for width in range(2, min(8, len(zh) - start) + 1):
            word = zh[start:start + width]
            for translation in lexicon.get(word, ()):
                pos = yi.find(translation)
                if pos >= 0 and yi.count(translation) == zh.count(word) == 1:
                    hits.append(Anchor(start, pos, word, translation))
    return hits


def subject_slot(zh, yi):
    for forms in PRONOUNS:
        for word, form in forms:
            predicate = zh[len(word):]
            if (zh.startswith(word) and yi.startswith(form) and PREDICATE.match(predicate)
                    and not predicate.startswith(('不要', '不许', '不准'))):
                return Anchor(0, 0, word, form), forms
    return None


def numeric_anchors(zh, yi):
    for match in BOUND_NUMBER.finditer(zh):
        num = match[0]
        number = re.compile(rf'(?<![\d.+−-]){num}(?![\d.])')
        found = list(number.finditer(yi))
        if len(found) == 1 and len(number.findall(zh)) == 1:
            yield Anchor(match.start(), found[0].start(), num, num)


def numeric_context(pair, anchor):
    return tuple(t[:anchor[i]] + '〔数值〕' + t[anchor.end(i):] for i, t in enumerate(pair))


class Corpus:
    def __init__(self, pairs):
        self.pairs = pairs
        self.pair_set = set(pairs)
        self.targets = [defaultdict(list), defaultdict(list)]
        self.lexicon = defaultdict(list)
        self.choices = [defaultdict(list), defaultdict(list)]
        self.word_choices = [defaultdict(list), defaultdict(list)]
        self.terms = [defaultdict(list), defaultdict(list)]
        self.number_forms = defaultdict(list)
        for zh, yi in pairs:
            word = dictionary_pair(zh, yi)
            if natural_sentence(zh, yi):
                for num in numeric_anchors(zh, yi):
                    self.number_forms[numeric_context((zh, yi), num)].append((num.zh, num.yi))
            if word and re.fullmatch(rf'[{HAN}]{{2,8}}', zh) and re.fullmatch(rf'[{YI}]{{2,18}}', yi):
                self.lexicon[zh].append(yi)
            for side, (src, tgt) in enumerate(((zh, yi), (yi, zh))):
                self.targets[side][src].append(tgt)
                if word and not LIST_MARK.search(src):
                    names = LIST_MARK.split(tgt)
                    self.terms[side][src].extend(names)
                    for name in names:
                        self.word_choices[side][len(inventory_key(name))].append((name, src))
                elif len(src) <= 200 and len(tgt) <= 230:
                    self.choices[side][len(inventory_key(tgt))].append((tgt, src))
        self.variants = []
        for targets in self.targets:
            spellings = defaultdict(list)
            for source in targets:
                spellings[normalize(source)].append(source)
            self.variants.append({k: v for k, v in spellings.items() if len(v) > 1 or v[0] != k})
        self.slots = {}
        for role, words in WORD_SLOTS.items():
            forms = [(word, yi) for word in words for yi in self.lexicon.get(word, ())]
            for word, yi in forms:
                self.slots[word, yi] = (role, forms)

    def references(self, side, source):
        key = normalize(source)
        spellings = self.variants[side].get(key, (key,))
        return distinct(t for spelling in spellings for t in self.targets[side].get(spelling, ()))

    def sentence(self, pair, side, anchors):
        zh, yi = pair
        meta = sentence_meta(DIRECTIONS[side], zh, yi)
        target = pair[1 - side]
        refs = {normalize(target), *(normalize(s) for s in self.references(side, pair[side]))}
        changes = {}
        if meta:
            for err in meta['contradictions']:
                if normalize(err['text']) not in refs:
                    changes[err['text']] = {'type': err['type'], 'slot': err['type'],
                                            'before': target, 'after': err['text']}
        slots = [(a, *self.slots[a.zh, a.yi]) for a in anchors if (a.zh, a.yi) in self.slots]
        actor = subject_slot(zh, yi)
        if actor:
            slots.append((actor[0], '主语', actor[1]))
        for num in numeric_anchors(zh, yi):
            other = str(int(num.zh) - 1 if int(num.zh) > 1 else int(num.zh) + 1)
            forms = self.number_forms.get(numeric_context(pair, num), ())
            slots.append((num, '数值', [*forms, (other, other)]))
        for anchor, role, forms in slots:
            alternatives = []
            for word, form in forms:
                if word == anchor.zh or form == anchor.yi:
                    continue
                altered = (zh[:anchor.zh_at] + word + zh[anchor.end(0):],
                           yi[:anchor.yi_at] + form + yi[anchor.end(1):])
                if normalize(altered[1 - side]) in refs:
                    continue
                # Retain a corpus minimal pair first, then an inflection-matched substitution.
                alternatives.append((altered not in self.pair_set, word, form, altered))
            for unseen, word, form, altered in sorted(alternatives):
                proposed = altered[1 - side]
                kind = 'quantity' if role in ('数值', '月份', '星期') else 'meaning'
                changes[proposed] = {'type': kind, 'slot': role, 'before': anchor[3 - side],
                                     'after': (word, form)[1 - side], 'corpus_pair': not unseen}
                if not meta:
                    context = zh[:anchor.zh_at] + '〔' + role + '〕' + zh[anchor.end(0):]
                    meta = {'mode': 'sentence', 'frame': 'aligned_slot',
                            'facts': [{'slot': '语境', 'value': context}]}
            fact = {'slot': role, 'value': anchor.zh}
            if alternatives and fact not in meta['facts']:
                meta['facts'].append(fact)
        roles = role_fragments(pair, side)
        if roles:
            fragments, ((giver, receiver),) = roles
            corrected = fragments.copy()
            corrected[giver], corrected[receiver] = corrected[receiver], corrected[giver]
            reversed_event = ''.join(corrected)
            if normalize(reversed_event) not in refs:
                changes[reversed_event] = {'type': 'direction', 'slot': '给予者与接受者',
                    'before': fragments[giver] + '→' + fragments[receiver],
                    'after': fragments[receiver] + '→' + fragments[giver]}
                if not meta:
                    roles_zh = ROLE_ORDER.fullmatch(zh)
                    meta = {'mode': 'sentence', 'frame': 'aligned_roles', 'facts': [
                        {'slot': '给予者', 'value': roles_zh[1]}, {'slot': '接受者', 'value': roles_zh[3]},
                        {'slot': '事件', 'value': zh}]}
        if meta:
            meta['contradictions'] = [{'text': text, 'type': change['type']} for text, change in changes.items()]
        return meta, changes


def row(content, answer, references=(), masked=None, meta=None):
    return {'prompt': [{'role': 'user', 'content': content}], 'answer': answer,
            'references': list(references), 'masked_text': masked, 'meta': meta or {}}


def shuffled(items, rng):
    values = list(items)
    rng.shuffle(values)
    return values


def choice_rows(corpus, side, rng, multiple):
    groups = corpus.targets[side] if multiple else corpus.terms[side]
    seen_sources = set()
    for source in shuffled(groups, rng):
        source_key = normalize(source)
        if source_key in seen_sources:
            continue
        if multiple and len(distinct(corpus.targets[side][source], inventory_key)) < 2:
            continue
        registered = corpus.references(side, source)
        terms = distinct(corpus.terms[side].get(source, ()), inventory_key)
        # Preserve optional spellings and complete glosses printed in short dictionary entries.
        if multiple and len(terms) < 2 and (ZH_WORD if side == 0 else YI_WORD).fullmatch(source):
            script = YI if side == 0 else HAN
            entry = re.compile(rf'[{script} A-Za-z0-9，,、；;（）()·/\\-]{{1,32}}')
            printed = [t for t in registered if entry.fullmatch(t) and headword(source if side == 0 else t)]
            if len(printed) > 1:
                terms = distinct(printed, inventory_key)
        if len(terms) >= (2 if multiple else 1):
            aliases, pool = terms, corpus.word_choices[side]
            stem = f'选出下列选项中词表收录的“{source}”的' + ('全部' if multiple else '一个') + f'{LANGUAGES[1-side]}译法。'
        else:
            aliases = distinct((t for t in registered if natural_sentence(*((source, t) if side == 0 else (t, source)))
                                or 2 <= len(source.splitlines()) == len(t.splitlines()) <= 30), inventory_key)
            pool = corpus.choices[side]
            stem = f'选出下列选项中符合原文“{source}”语境的全部{LANGUAGES[1-side]}译文。'
        if len(aliases) < (2 if multiple else 1):
            continue
        count = rng.randint(2, min(3, len(aliases))) if multiple else 1
        correct = rng.sample(aliases, count)
        banned = {inventory_key(part) for t in [*registered, *terms] for part in [t, *re.split('[、，,；;]', t)]}
        related_sources = {source_key}
        for term in terms:
            related_sources.update(normalize(s) for s in corpus.targets[1 - side].get(term, ()))
        size = len(inventory_key(correct[0]))
        options = list(correct)
        for width in sorted(pool, key=lambda n: abs(n - size)):
            if abs(width - size) > max(2, size // 3):
                break
            bucket = pool[width]
            offset = rng.randrange(len(bucket))
            for k in range(len(bucket)):
                text, other = bucket[(offset + k) % len(bucket)]
                key = inventory_key(text)
                if (key not in banned and normalize(other) not in related_sources
                        and text.count('\n') == correct[0].count('\n')):
                    options.append(text)
                    banned.add(key)
                    if len(options) == 4:
                        break
            if len(options) == 4:
                break
        if len(options) == 4:
            rng.shuffle(options)
            labels = ''.join(letter for letter, text in zip('ABCD', options) if text in correct)
            presented = '\n'.join(f'{letter}. {text}' for letter, text in zip('ABCD', options))
            seen_sources.add(source_key)
            yield row(f'{stem}\n{presented}\n将所选字母写入 {BOX}。', labels)


def critical_blank(anchor, pair):
    return bool(anchor.zh in NEGATIONS or QUANTITY_WORD.fullmatch(anchor.zh)
                or anchor.zh in ('给你', '我俩', '你们') and
                (anchor.zh == '给你' or subject_slot(*pair) and anchor.zh_at == anchor.yi_at == 0))


def cloze_row(corpus, pair, anchors, side, rng):
    source, target = pair[side], pair[1 - side]
    end = 1 - side
    ranked = sorted(shuffled(anchors, rng),
                    key=lambda a: (critical_blank(a, pair), len(a.zh) + len(a.yi)), reverse=True)
    blanks = []
    limit = rng.choice((2, 2, 3))
    for anchor in ranked:
        if len(anchor[end+2]) >= len(target.strip('。.!！?？')) - 1:
            continue
        if any(any(anchor[i] < b.end(i) and b[i] < anchor.end(i) for i in (0, 1)) for b in blanks):
            continue
        if sum(len(b[end + 2]) for b in [*blanks, anchor]) + 1 >= len(target.strip('。.!！?？')):
            continue
        blanks.append(anchor)
        if len(blanks) == limit:
            break
    if blanks:
        blanks.sort(key=lambda a: a[end])
        registered = corpus.references(side, source)
        pieces, slots, answers, references = [], [], [], [target]
        cursor = 0
        for index, anchor in enumerate(blanks, 1):
            start, stop = anchor[end], anchor.end(end)
            original = target[start:stop]
            aliases = [original]
            prefix, suffix = target[:start], target[stop:]
            for alternate in registered:
                if alternate.startswith(prefix) and alternate.endswith(suffix):
                    variant = alternate[start:len(alternate) - len(suffix)]
                    if not (YI_WORD if side == 0 else ZH_WORD).fullmatch(variant):
                        continue
                    aliases.append(variant)
                    references.append(alternate)
            pieces.extend([target[cursor:start], f'〔{index}〕'])
            answers.append(original)
            slots.append({'aliases': distinct(aliases), 'critical': critical_blank(anchor, pair)})
            cursor = stop
        masked = ''.join(pieces) + target[cursor:]
        prompt = f'原文：{source}\n补全{LANGUAGES[end]}译文：{masked}\n按空号顺序将答案写入 {BOX}，多个空用 | 分隔。'
        return row(prompt, '|'.join(answers), distinct(references), masked, {'blanks': slots})


def role_fragments(pair, side):
    zh, yi = pair
    match = ROLE_ORDER.fullmatch(zh)
    if not match or match[1] == match[3]:
        return None
    forms = dict(PRONOUNS[-1])
    receiver = forms[match[3]]
    if not yi.startswith(forms[match[1]]) or yi.count(receiver + 'ꁳ') != 1:
        return None
    text = pair[1 - side]
    recipient_start = match.start(3) if side == 1 else yi.index(receiver + 'ꁳ')
    cuts = sorted({0, 1, recipient_start, recipient_start + 1, len(text)})
    parts = [text[a:b] for a, b in zip(cuts, cuts[1:])]
    order = [0, cuts.index(recipient_start)]
    return parts, [order]


def order_row(pair, anchors, side, rng):
    source, target = pair[side], pair[1-side]
    relationship = role_fragments(pair, side)
    source_lines, target_lines = source.splitlines(keepends=True), target.splitlines(keepends=True)
    if relationship:
        fragments, critical = relationship
        prompt = f'根据原文“{source}”重排以下{LANGUAGES[1-side]}片段。'
    elif 3 <= len(source_lines) == len(target_lines) <= 6:
        # SFT parallel verses preserve the one-to-one line order. Shared line boundaries
        # distinguish the lines even when several of them repeat the same syntactic pattern.
        stops = lambda line: line.strip().translate(str.maketrans('，。？！；', ',.?!;'))[-1:]
        if not all(inventory_key(z) and inventory_key(y) for z, y in zip(source_lines, target_lines)):
            return None
        if sum(stops(z) == stops(y) for z, y in zip(source_lines, target_lines)) < len(target_lines) - 1:
            return None
        fragments, critical = target_lines, []
        prompt = f'原文：\n{source}\n按原文各行的顺序，重排对应的{LANGUAGES[1-side]}译文行。'
    else:
        if not natural_sentence(*pair):
            return None
        actor = subject_slot(*pair)
        ordered = ordered_anchors([*anchors, actor[0]] if actor else anchors)
        if len(ordered) < 3:
            return None
        leading = ordered[:6]
        cuts = [0, *(a[1-side] for a in leading[1:]), len(target)]
        fragments = [target[a:b] for a, b in zip(cuts, cuts[1:])]
        critical = []
        prompt = f'按原文“{source}”中对应词或意群的先后，重排以下{LANGUAGES[1-side]}片段。'
    keys = [inventory_key(f) for f in fragments]
    if any(i != j and v.startswith(w) for i, v in enumerate(keys) for j, w in enumerate(keys)):
        return None
    mixed = shuffled(fragments, rng)
    if mixed == fragments:
        mixed = mixed[1:] + mixed[:1]
    prompt += '\n' + '\n'.join(f'【{f.strip()}】' for f in mixed) + f'\n每段用一次，将完整译文写入 {BOX}。'
    return row(prompt, target, [target], meta={'fragments': fragments, 'critical_before': critical})


def build(corpus, rng):
    candidates = {task: [[], []] for task in ('judgment', 'cloze', 'order', 'translation')}
    for pair in shuffled(corpus.pairs, rng):
        zh, yi = pair
        compact = len(zh) <= 125 and len(yi) <= 150
        if not compact:
            continue
        anchors = lexical_anchors(zh, yi, corpus.lexicon)
        cloze_anchors = [a for a in anchors if a.zh != zh.strip('。.!！?？') and a.yi != yi.strip('。.!！?？')]
        natural = natural_sentence(zh, yi)
        parallel_verse = '\n' in zh and len(zh.splitlines()) == len(yi.splitlines())
        for side in (0, 1):
            source, target = pair[side], pair[1-side]
            if natural:
                meta, changes = corpus.sentence(pair, side, anchors)
                if meta:
                    prompt = f'把“{source}”译成{LANGUAGES[1-side]}，只输出译文。'
                    refs = distinct([target, *corpus.references(side, source)])
                    candidates['translation'][side].append((source, row(prompt, target, refs, meta=meta)))
                    if changes:
                        wrong = max(shuffled(changes, rng), key=lambda t: (changes[t]['type'] == 'direction',
                                    changes[t].get('corpus_pair', False), changes[t]['type'] == 'quantity'))
                        candidates['judgment'][side].append((source, target, wrong, changes[wrong]))
            if (natural or parallel_verse) and cloze_anchors:
                cloze = cloze_row(corpus, pair, cloze_anchors, side, rng)
                if cloze:
                    candidates['cloze'][side].append((source, cloze))
            order = order_row(pair, anchors, side, rng)
            if order:
                candidates['order'][side].append((source, order))
    for side in (0, 1):
        candidates['judgment'][side].sort(key=lambda record: record[3]['type'] == 'meaning' and
                                         not record[3].get('corpus_pair', False))
        candidates['order'][side].sort(key=lambda item: not item[1]['meta']['critical_before'])
    return candidates


def unique_rows(items):
    seen = set()
    for source, question in items:
        key = normalize(source)
        if key not in seen:
            seen.add(key)
            yield question


def translation_candidates(corpus, candidates, side, rng):
    # Complete natural frames take the entire available quota before dictionary names.
    yield from candidates
    for source in shuffled(corpus.terms[side], rng):
        names = distinct(corpus.terms[side][source])
        prompt = f'写出词表收录的“{source}”的一个{LANGUAGES[1-side]}译名，只输出译名。'
        yield source, row(prompt, names[0], names, meta={'mode': 'term'})


def sentence_pairs(pairs, test_pairs):
    blocked = [{sentence_key(value) for p in test_pairs for value in (p[i], *p[i].splitlines())}
               for i in (0, 1)]
    found = set()
    for zh, yi in pairs:
        zh_lines, yi_lines = zh.splitlines(), yi.splitlines()
        if len(zh_lines) != len(yi_lines):
            continue
        for z, y in zip(zh_lines, yi_lines):
            pair = (z.strip(), y.strip())
            lengths = tuple(map(source_length, pair))
            if not any(41 <= n <= 512 for n in lengths) or not all(map(single_sentence, pair)):
                continue
            if any(sentence_key(t) in blocked[i] for i, t in enumerate(pair)):
                continue
            if pair not in found:
                found.add(pair)
                yield pair


def sentence_key(text):
    return ''.join(normalize(text).split())


def clause_spans(text):
    cursor = 0
    spans = []
    for clause in split_clauses(text):
        start = text.index(clause, cursor)
        cursor = start + len(clause)
        spans.append((start, cursor, clause))
    return spans


def align_clauses(spans, anchors):
    if len(spans[0]) == len(spans[1]) == 1:
        return [(0, 0)]
    votes = Counter()
    for anchor in anchors:
        positions = [next((n for n, (start, stop, _) in enumerate(parts)
                           if start <= anchor[i] and anchor.end(i) <= stop), None)
                     for i, parts in enumerate(spans)]
        if None not in positions:
            votes[tuple(positions)] += min(len(anchor.zh), len(anchor.yi))
    # Only a uniquely strongest, bilateral anchor match licenses a local sentence frame.
    return [(z, y) for (z, y), weight in votes.items()
            if all(weight > other for (a, b), other in votes.items()
                   if (z == a) != (y == b))]


def long_question(corpus, pair, side, anchors, spans, alignments):
    source, target = pair[side], pair[1-side]
    references = distinct([target, *corpus.references(side, source)])
    known = {normalize(text) for text in references}
    aligned = {indices[1-side]: indices[side] for indices in alignments}
    whole, changes = corpus.sentence(pair, side, anchors)
    conflicts = {text: change['type'] for text, change in changes.items()}
    clauses = []
    for index, (start, stop, reference) in enumerate(spans[1-side]):
        local_meta = None
        clause_source = ''
        if index in aligned:
            clause_source = spans[side][aligned[index]][2]
            local_pair = (clause_source, reference) if side == 0 else (reference, clause_source)
            local_anchors = lexical_anchors(*local_pair, corpus.lexicon)
            local_meta, alternatives = corpus.sentence(local_pair, side, local_anchors)
            for wrong, change in alternatives.items():
                candidate = target[:start] + wrong + target[stop:]
                if normalize(candidate) not in known:
                    conflicts[candidate] = change['type']
        evidence = local_meta or {'mode': 'sentence', 'frame': 'literal', 'facts': [], 'contradictions': []}
        evidence['contradictions'] = []
        clauses.append({'source': clause_source, 'references': [reference],
                        'meta': evidence, 'core': bool(local_meta and local_meta['facts'])})
    pieces = [normalize(c['references'][0]) for c in clauses]
    for ref in references[1:]:
        parts = split_clauses(ref)
        if len(parts) == len(clauses):
            diff = [i for i, part in enumerate(parts) if normalize(part) != pieces[i]]
            if len(diff) == 1:
                i = diff[0]
                clauses[i]['references'].append(parts[i])
    for wrong, kind in conflicts.items():
        parts = split_clauses(wrong)
        if len(parts) != len(clauses):
            continue
        diff = [i for i, (expected, part) in enumerate(zip(pieces, parts)) if normalize(part) != expected]
        if len(diff) == 1:
            i = diff[0]
            clause = clauses[i]
            if normalize(parts[i]) not in {normalize(r) for r in clause['references']}:
                err = {'text': parts[i], 'type': kind}
                if err not in clause['meta']['contradictions']:
                    clause['meta']['contradictions'].append(err)
                clause['core'] = True
    if conflicts and any(c['core'] for c in clauses):
        meta = whole or {'mode': 'sentence', 'frame': 'aligned_clauses', 'facts': []}
        meta.update(long_sentence=True, source_length=source_length(source), clauses=clauses,
                    contradictions=[{'text': text, 'type': kind} for text, kind in conflicts.items()])
        prompt = f'把“{source}”译成{LANGUAGES[1-side]}，只输出译文。'
        return row(prompt, target, references, meta=meta)


def long_candidates(corpus, test_pairs, rng):
    groups = [defaultdict(list), defaultdict(list)]
    for pair in shuffled(sentence_pairs(corpus.pairs, test_pairs), rng):
        anchors = lexical_anchors(*pair, corpus.lexicon)
        spans = [clause_spans(text) for text in pair]
        alignments = align_clauses(spans, [*anchors, *numeric_anchors(*pair)])
        for side, text in enumerate(pair):
            length = source_length(text)
            for lower, upper, _ in LONG_QUOTAS:
                if lower <= length <= upper:
                    item = long_question(corpus, pair, side, anchors, spans, alignments)
                    if item:
                        groups[side][upper].append((text, item))
                    break
    return groups


def translation_rows(corpus, candidates, long_pool, side, rng):
    long_rows, seen = [], set()
    for _, upper, quota in LONG_QUOTAS:
        chosen = 0
        for text, item in long_pool[upper]:
            key = sentence_key(text)
            if key not in seen:
                long_rows.append(item)
                seen.add(key)
                chosen += 1
                if chosen == quota:
                    break
    short = translation_candidates(corpus, candidates, side, rng)
    short = ((text, item) for text, item in short if source_length(text) <= 40 and sentence_key(text) not in seen)
    selected = 0
    for text, item in short:
        key = sentence_key(text)
        if key not in seen:
            seen.add(key)
            item['meta'].update(source_length=source_length(text), long_sentence=False)
            yield item
            selected += 1
            if selected == 2475:
                break
    yield from long_rows


def judgments(corpus, candidates, side, rng):
    seen = set()
    positives = defaultdict(list)
    for pair in shuffled(corpus.pairs, rng):
        if natural_sentence(*pair):
            zh = pair[0]
            positives[(zh[0] in '我你他她', len(zh) // 6)].append(pair)
    for source, target, wrong, change in candidates:
        if normalize(source) in seen:
            continue
        seen.add(normalize(source))
        zh = source if side == 0 else target
        positive = None
        for bucket in sorted(positives, key=lambda key: (key[0] != (zh[0] in '我你他她'), abs(key[1] - len(zh) // 6))):
            values = positives[bucket]
            while values and positive is None:
                pair = values.pop()
                if normalize(pair[side]) not in seen:
                    positive = pair
            if positive:
                break
        if positive is None:
            break
        seen.add(normalize(positive[side]))
        questions = [(positive[side], positive[1-side], '对', {}),
                     (source, wrong, '错', {'change': change, 'reference': target})]
        for src, proposal, label, details in (reversed(questions) if side else questions):
            stem = f'原文：{src}\n{LANGUAGES[1-side]}译文：{proposal}\n判断译文是否准确，将“对”或“错”写入 {BOX}。'
            yield row(stem, label, meta=details)


def balanced(streams, limit):
    selected = [list(islice(stream, limit // 2)) for stream in streams]
    for group, stream in zip(selected, streams):
        group.extend(islice(stream, limit - sum(map(len, selected))))
    return selected


def ocr_rows(path, rng):
    groups = defaultdict(list)
    for item in json.loads(path.read_text(encoding='utf-8')):
        if item.get('images'):
            mode = 'body' if '正文' in item['instruction'] else 'full'
            groups[mode].append(item)
    training = []
    for mode, quota in (('full', 775), ('body', 75)):
        for index, original in enumerate(shuffled(groups[mode], rng)[:quota], 1):
            answer = original['output']
            item = {'id': f'ocr-{mode}-{index:05}', 'task': 'ocr', 'direction': 'ocr',
                    **row(original['instruction'], answer, [answer], meta={'mode': mode}),
                    'images': [str(path.parent / name) for name in original['images']]}
            training.append(item)
    return training


def write_rows(path, items):
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    with temporary.open('w', encoding='utf-8') as writer:
        for item in items:
            writer.write(json.dumps(item, ensure_ascii=False, separators=(',', ':')) + '\n')
    temporary.replace(path)


def slot_terms(corpus):
    terms = {'主语': {yi: zh for group in PRONOUNS for zh, yi in group}}
    for role, words in WORD_SLOTS.items():
        candidates = defaultdict(set)
        for word in words:
            for form in corpus.lexicon.get(word, ()):
                candidates[form].add(word)
        terms[role] = {form: next(iter(names)) for form, names in candidates.items() if len(names) == 1}
    return terms


def main():
    train_path = ROOT / 'data' / 'train.json'
    pairs, n_text = load_pairs(train_path)
    corpus = Corpus(pairs)
    rng = random.Random(42)
    for pools in (corpus.choices, corpus.word_choices):
        for pool in pools:
            for bucket in pool.values():
                rng.shuffle(bucket)
    candidates = build(corpus, rng)
    test_pairs, _ = load_pairs(ROOT / 'data' / 'test.json')
    long_pool = long_candidates(corpus, test_pairs, random.Random(42))
    counts = {}
    output = []
    for task, limit in TASK_LIMITS.items():
        streams = []
        for side in (0, 1):
            if task in ('single_choice', 'multiple_choice'):
                stream = choice_rows(corpus, side, rng, task == 'multiple_choice')
            elif task == 'judgment':
                stream = judgments(corpus, candidates[task][side], side, rng)
            elif task == 'translation':
                stream = translation_rows(corpus, candidates[task][side], long_pool[side], side, rng)
            else:
                stream = unique_rows(candidates[task][side])
            streams.append(stream)
        groups = balanced(streams, limit)
        counts[task] = dict(zip(DIRECTIONS, map(len, groups)))
        for side, group in enumerate(groups):
            for index, question in enumerate(group, 1):
                out = {'id': f'{task}-{"zh" if side == 0 else "yi"}-{index:05}',
                       'task': task, 'direction': DIRECTIONS[side], **question, 'images': []}
                output.append(out)
    ocr_train = ocr_rows(train_path, random.Random(42))
    output.extend(ocr_train)
    counts['ocr'] = dict(Counter(item['meta']['mode'] for item in ocr_train))
    rng.shuffle(output)
    destination = ROOT / 'data' / 'dapo.jsonl'
    write_rows(destination, output)
    terms = slot_terms(corpus)
    destination.with_name('slot_terms.json').write_text(json.dumps(terms, ensure_ascii=False), encoding='utf-8')
    print(f'文本记录 {n_text:,}，唯一汉彝对 {len(pairs):,}')
    print('多译法源项', dict(zip(DIRECTIONS, (sum(len(distinct(ts, inventory_key)) > 1 for ts in d.values())
                                         for d in corpus.targets))))
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    print('直接翻译', dict(Counter((r['direction'], r['meta']['mode']) for r in output if r['task'] == 'translation')))
    print('长句', dict(Counter((r['direction'], next(hi for _, hi, _ in LONG_QUOTAS if r['meta']['source_length'] <= hi))
                             for r in output if r['meta'].get('long_sentence'))))
    print(f'共 {len(output):,} 道题，已写入 {destination}')


if __name__ == '__main__':
    main()
