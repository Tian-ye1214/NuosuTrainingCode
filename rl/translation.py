"""彝汉短句的完整句式、事实对照与硬零分奖励。"""
import re
import unicodedata
from decimal import Decimal
from functools import lru_cache


ZH = 'yi_to_zh'
PUNCT = str.maketrans('０１２３４５６７８９－＋．，！？：', '0123456789-+.,!?:')
CJK = r'\u3400-\u9fff\ua000-\ua4cf'
SPACES = re.compile(rf'(?<=[{CJK}])\s+|\s+(?=[{CJK}])')
DIGITS = dict(zip('零一二三四五六七八九', '0123456789')) | {'〇': '0', '两': '2'}
POWERS = {'十': 10, '百': 100, '千': 1000, '万': 10_000, '亿': 100_000_000}
ARABIC = r'[+\-−]?[0-9]+(?:\.[0-9]+)?'
HAN_DIGIT = '零〇一二两三四五六七八九'
HAN_INTEGER = rf'(?:[{HAN_DIGIT}十百千万亿]*[十百千万亿][{HAN_DIGIT}十百千万亿]*|[{HAN_DIGIT}]*[零〇][{HAN_DIGIT}]+|[{HAN_DIGIT}])'
HAN_NUMBER = rf'[负正]?{HAN_INTEGER}(?:点[零〇一二三四五六七八九]+)?'
NUMBER = rf'(?:{ARABIC}|{HAN_NUMBER})'
NUM_RE = re.compile(ARABIC)
SUBJECTS = {'我': 'ꉢ', '你': 'ꆏ', '他': 'ꋌ', '她': 'ꋌ'}
PEOPLE = r'(?:甲|乙|丙|丁|张三|李四|王五|小王|小李|(?:我|你|他|她)(?:的(?:表[兄弟姐妹]|同学|朋友|老师)|们)?)'
PLACES = r'(?:甲地?|乙地?|丙地?|这里|那里|北京|上海|成都|西昌|昆明|楚雄|学校|家|医院|公司|车站|机场|[\u4e00-\u9fff]{1,6}(?:镇|村|县|市|省))'
RAIN_YI = 'ꉪꏤꃅꄷ'
WEATHER = {'雨': 'ꂷꉐ', '雪': 'ꃰ'}
TIME_UNIT = {'天': ('秒', 86400), '日': ('秒', 86400), '小时': ('秒', 3600), '分钟': ('秒', 60),
             '秒': ('秒', 1), '周': ('秒', 604800), '星期': ('秒', 604800), '个月': ('月', 1), '年': ('月', 12)}
MEASURES = {**TIME_UNIT, '号': ('编号', 1), '月': ('月份', 1), '个小时': ('秒', 3600),
            '公里': ('米', 1000), '千米': ('米', 1000), '米': ('米', 1), '厘米': ('米', Decimal('0.01')),
            '公斤': ('克', 1000), '千克': ('克', 1000), '克': ('克', 1), '元': ('元', 1),
            '本': ('本', 1), '册': ('本', 1), '辆': ('辆', 1), '张': ('张', 1), '件': ('件', 1)}
UNIT_PATTERN = '|'.join(sorted(MEASURES, key=len, reverse=True))
MEASURE = re.compile(rf'(?<![0-9.{HAN_DIGIT}十百千万亿])({NUMBER})({UNIT_PATTERN})')
ITEM_NAMES = {'书籍': '书', '书本': '书', '伞': '雨伞', '帽': '帽子', '书信': '信', '讯息': '信息'}
KNOWN_ITEMS = set('书 教科书 帽子 雨伞 苹果 梨 雨衣 衣服 红包 信 信息 水 茶 支点'.split())
EVENT_ITEM = rf'(?:(?P<count>{NUMBER})?(?P<unit>本|册|个|条|份|封|件|篇|顶|张|支|只|束|袋|块|杯))?(?P<item>[\u4e00-\u9fff]{{1,12}}?)'
GIVER, RECEIVER = rf'(?P<giver>{PEOPLE})', rf'(?P<receiver>{PEOPLE})'
NEG = r'(?P<neg>没有|没|不)?'
GIFT_FORMS = tuple(re.compile(p) for p in (
    rf'{GIVER}{NEG}(?:送给|给|交给|递给)(?:了)?{RECEIVER}{EVENT_ITEM}了?',
    rf'{GIVER}{NEG}把{EVENT_ITEM}(?:送给|给|交给|递给)(?:了)?{RECEIVER}了?',
    rf'{RECEIVER}{NEG}从{GIVER}(?:那里|那儿|手中|手里)?(?:收到|接过)(?:了)?{EVENT_ITEM}了?',
))
MESSAGE = re.compile(rf'{GIVER}{NEG}给{RECEIVER}(?P<action>发|写)(?:了)?(?P<count>{NUMBER})?(?P<unit>条|个|封|篇)?(?P<item>短信|信息|消息|红包|邮件|信|应用文书)了?')
ROUTE = re.compile(rf'(?P<actor>{PEOPLE})?(?:从|由)(?P<origin>{PLACES})(?:出发)?(?:到|去|前往)(?P<destination>{PLACES})去?')
# These initial subject forms occur with the same person in both columns of the corpus.
SUBJECT_CLAUSE = re.compile(r'(?P<subject>[我你他她])(?P<predicate>不?喜欢|不?认识|不?知道|不?想|不?爱|看见|看到|觉得|发现|准备|希望|记得|听说|正在|今天|昨天|明天|刚才|已经)(?P<rest>[^，,。.!?！？；;\n]+)')
FRAME_CATEGORIES = {'gift': ('meaning', 'quantity', 'direction'), 'message': ('meaning', 'direction'),
                    'route': ('meaning', 'direction'), 'duration': ('meaning', 'quantity'),
                    'bus_route': ('meaning', 'quantity'), 'numbers': ('meaning', 'quantity'),
                    'measures': ('meaning', 'quantity')}


def normalize(text):
    text = unicodedata.normalize('NFC', text).translate(PUNCT).strip()
    return SPACES.sub('', text).rstrip('。.')


def number(text):
    if re.fullmatch(ARABIC, text):
        return Decimal(text.replace('−', '-'))
    sign = -1 if text.startswith('负') else 1
    integer, _, fraction = text.lstrip('正负').partition('点')
    if integer in POWERS:
        integer = str(POWERS[integer])
    elif any(c in POWERS for c in integer):
        total = section = digit = 0
        for char in integer:
            if char in DIGITS:
                digit = int(DIGITS[char])
            elif POWERS[char] < 10000:
                section += (digit or 1) * POWERS[char]
                digit = 0
            else:
                section += digit
                total = (total + section) * POWERS[char] if char == '亿' else total + section * POWERS[char]
                section = digit = 0
        integer = str(total + section + digit)
    else:
        integer = ''.join(DIGITS[c] for c in integer)
    decimal = ''.join(DIGITS[c] for c in fraction)
    return sign * Decimal(integer + ('.' + decimal if decimal else ''))


def chinese_frame(text):
    place = r'我们(?:的)?(?:家乡|故乡)'
    weather = re.fullmatch(place + r'(?:的|下)?(雨[水量]?|雪量?)(并不多|不多|很多|多|很少|少)', text)
    if weather:
        return 'hometown_rain', {'meaning': (weather[1][0], weather[2].lstrip('并很'))}
    weather = re.fullmatch(place + r'(多|少)(雨|雪)', text)
    if weather:
        return 'hometown_rain', {'meaning': (weather[2], weather[1])}
    bus = re.fullmatch(rf'(?:乘坐|搭乘|坐|乘|搭)(?:第)?({NUMBER})路(?:公交车|公共汽车|公交|车)?', text)
    if bus:
        return 'bus_route', {'meaning': '乘公交', 'quantity': number(bus[1])}
    if text in ('坐公交车', '坐公共汽车', '乘坐公交车', '坐公交'):
        return 'bus_route', {'meaning': '乘公交', 'quantity': '未指明线路'}
    duration = re.fullmatch(rf'({NUMBER})(天|日|小时|分钟|秒|周|星期|个月|年)', text)
    if duration:
        unit, scale = TIME_UNIT[duration[2]]
        return 'duration', {'meaning': '时长', 'quantity': (unit, scale * number(duration[1]))}
    for form in GIFT_FORMS:
        match = form.fullmatch(text)
        if match:
            item = ITEM_NAMES.get(match['item'], match['item'])
            if match['unit'] or item in KNOWN_ITEMS:
                unit = '本' if match['unit'] == '册' else match['unit']
                quantity = (unit, number(match['count'] or '一')) if unit else ('', '未指明')
                return 'gift', {'meaning': ('给予', item, bool(match['neg'])),
                                'direction': (match['giver'], match['receiver']), 'quantity': quantity}
    message = MESSAGE.fullmatch(text)
    if message:
        facts = {'meaning': (message['action'], message['item'], bool(message['neg'])),
                 'direction': (message['giver'], message['receiver'])}
        if message['unit']:
            facts['quantity'] = (message['unit'], number(message['count'] or '一'))
        return 'message', facts
    route = ROUTE.fullmatch(text)
    if route:
        return 'route', {'meaning': ('行程', route['actor']), 'direction': (route['origin'], route['destination'])}
    return None, {}


def yi_frame(text):
    for phenomenon, yi_word in WEATHER.items():
        for polarity, ending in (('多', 'ꀉꑌꃅꐛ'), ('不多', 'ꀉꑌꃅꀋꐛ')):
            if text == RAIN_YI + yi_word + ending:
                return 'hometown_rain', {'meaning': (phenomenon, polarity)}
    bus = re.fullmatch(rf'ꐕꍯ({ARABIC})ꇴꑌ', text)
    if bus:
        return 'bus_route', {'meaning': '乘公交', 'quantity': number(bus[1])}
    return None, {}


@lru_cache(maxsize=4096)
def number_pattern(reference, direction):
    """Keep the entities, units and every surrounding clause fixed at their reference positions."""
    pieces = [re.escape(s) for s in NUM_RE.split(reference)]
    numeral = NUMBER if direction == ZH else ARABIC
    return re.compile(f'({numeral})'.join(pieces))


@lru_cache(maxsize=4096)
def measured_clause(reference):
    matches = list(MEASURE.finditer(reference))
    if not matches:
        return None, ()
    parts, expected, end = [], [], 0
    for match in matches:
        parts.extend((re.escape(reference[end:match.start()]), rf'({NUMBER})({UNIT_PATTERN})'))
        calendar_day = match[2] in ('日', '号') and reference[:match.start()].endswith('月')
        calendar_year = match[2] == '年' and re.match(rf'{NUMBER}月', reference[match.end():])
        kind = '月内日期' if calendar_day else '年份' if calendar_year else None
        expected.append(measure_value(match[1], match[2], kind))
        end = match.end()
    parts.append(re.escape(reference[end:]))
    return re.compile(''.join(parts)), tuple(expected)


def measure_value(numeral, unit, kind):
    if (kind == '月内日期' and unit in ('日', '号')) or (kind == '年份' and unit == '年'):
        return kind, number(numeral)
    dimension, scale = MEASURES[unit]
    return dimension, number(numeral) * scale


def role_reversal(text, giver, receiver):
    subject = SUBJECTS.get(giver)
    new_subject = SUBJECTS.get(receiver)
    # ꁳ marks the recipient in these attested give/send clauses.
    if subject and new_subject and subject != new_subject and text.startswith(subject):
        ending = re.fullmatch(r'(.+?)(ꉢ|ꆏ|ꋌ)ꁳ(ꇁ|ꀐ|ꇁꀐ)?', text[1:])
        if ending and ending[2] == new_subject:
            return new_subject + ending[1] + subject + 'ꁳ' + (ending[3] or '')
    return None


def fact_slots(frame, facts):
    if frame in ('gift', 'message'):
        action, item, negated = facts['meaning']
        giver, receiver = facts['direction']
        slots = {'predicate': action, 'item': item, 'polarity': '否定' if negated else '肯定',
                 'giver': giver, 'receiver': receiver}
        if 'quantity' in facts:
            slots['unit'], slots['quantity'] = facts['quantity']
    elif frame == 'route':
        origin, destination = facts['direction']
        slots = {'origin': origin, 'destination': destination, 'traveler': facts['meaning'][1] or ''}
    elif frame == 'hometown_rain':
        weather, amount = facts['meaning']
        slots = {'location': '我们家乡', 'predicate': weather + amount.removeprefix('不'),
                 'polarity': '否定' if amount.startswith('不') else '肯定'}
    elif frame == 'subject':
        subject, predicate, rest = facts['meaning']
        slots = {'subject': subject, 'predicate': predicate, 'complement': rest}
    elif frame == 'duration':
        unit, amount = facts['quantity']
        slots = {'unit': unit, 'quantity': amount}
    else:
        slots = facts
    return [{'slot': k, 'value': str(v)} for k, v in slots.items()]


def sentence_meta(direction, zh, yi):
    """Register a complete target-language clause from this aligned sentence pair."""
    sentence = '\n' not in zh and (zh.endswith(('。', '.', '!', '！', '?', '？')) or
               re.search('等了|住了|持续|花了|需要|用了|为期', zh))
    zh, yi = normalize(zh), normalize(yi)
    frame, facts = chinese_frame(zh)
    conflicts = []
    if frame == 'hometown_rain':
        word, amount = facts['meaning']
        positive = amount == '多'
        reverse = '我们家乡' + word + ('不多' if positive else '多') if direction == ZH else RAIN_YI + WEATHER[word] + ('ꀉꑌꃅꀋꐛ' if positive else 'ꀉꑌꃅꐛ')
        conflicts.append({'text': reverse, 'type': 'meaning'})
    elif frame in ('gift', 'message') and direction != ZH:
        reversed_yi = role_reversal(yi, *facts['direction'])
        if reversed_yi:
            conflicts.append({'text': reversed_yi, 'type': 'direction'})
    if not frame:
        zh_numbers, yi_numbers = NUM_RE.findall(zh), NUM_RE.findall(yi)
        if zh_numbers and list(map(number, zh_numbers)) == list(map(number, yi_numbers)):
            frame, facts = 'numbers', {'meaning': '句中数值及其所指', 'quantity': ','.join(zh_numbers)}
        else:
            subject = SUBJECT_CLAUSE.fullmatch(zh)
            if subject and yi.startswith(SUBJECTS[subject['subject']]):
                frame, facts = 'subject', {'meaning': (subject['subject'], subject['predicate'], subject['rest'])}
                for actor, prefix in SUBJECTS.items():
                    if prefix != SUBJECTS[subject['subject']]:
                        alt = actor + zh[1:] if direction == ZH else prefix + yi[1:]
                        conflicts.append({'text': alt, 'type': 'meaning'})
                affirmative = subject['predicate'].removeprefix('不')
                if direction == ZH and affirmative in ('喜欢', '认识', '知道', '想', '爱'):
                    predicate = affirmative if subject['predicate'].startswith('不') else '不' + affirmative
                    conflicts.append({'text': subject['subject'] + predicate + subject['rest'], 'type': 'meaning'})
    measures = list(MEASURE.finditer(zh)) if sentence else []
    if measures and not frame:
        yi_numbers = tuple(map(number, NUM_RE.findall(yi)))
        if direction == ZH or yi_numbers == tuple(number(m[1]) for m in measures):
            frame, facts = 'measures', {'meaning': '带数量的整句'}
    if frame:
        slots = fact_slots(frame, facts)
        if measures and direction == ZH:
            slots.extend({'slot': 'quantity', 'value': m[0]} for m in measures)
        return {'mode': 'sentence', 'frame': frame, 'facts': slots,
                'contradictions': conflicts}
    return None


def applicable_categories(meta):
    if not meta or meta.get('mode') != 'sentence':
        return set()
    kinds = set(FRAME_CATEGORIES.get(meta.get('frame'), ('meaning',)))
    kinds.update(f['slot'] for f in meta.get('facts') or () if f['slot'] in ('meaning', 'quantity', 'direction'))
    kinds.update(c['type'] for c in meta.get('contradictions') or ())
    return kinds


def fact_value(value):
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [fact_value(v) for v in value]
    if isinstance(value, dict):
        return {k: fact_value(v) for k, v in value.items()}
    return value


def fact_verdicts(candidate, direction, references, meta, evidence=None):
    kinds = applicable_categories(meta)
    candidate = normalize(candidate)
    targets = [normalize(ref) for ref in references]
    parse = chinese_frame if direction == ZH else yi_frame
    source_facts = [parse(target) for target in targets]
    for _, facts in source_facts:
        kinds.update(facts)
    if evidence is not None:
        evidence.update(rule='no_complete_frame', frame=meta.get('frame'), facts=meta.get('facts') or [])
    if candidate in targets:
        if evidence is not None:
            evidence.update(rule='reference_match', reference_index=targets.index(candidate))
        return dict.fromkeys(kinds, True)
    result = dict.fromkeys(kinds)
    if not candidate:
        result['meaning'] = False
        if evidence is not None:
            evidence['rule'] = 'empty_translation'
        return result
    frame, observed = parse(candidate)
    for target, (reference_frame, expected) in zip(targets, source_facts):
        if frame and reference_frame == frame:
            if evidence is not None:
                evidence.update(rule='sentence_frame', frame=frame, expected=fact_value(expected),
                                observed=fact_value(observed))
            result.update({k: observed.get(k) == v for k, v in expected.items() if k in kinds})
            if frame == 'hometown_rain':
                word, amount = expected['meaning']
                other_word, other_amount = observed['meaning']
                if word == other_word and {amount, other_amount} == {'少', '不多'}:
                    result['meaning'] = None
            if frame == 'gift' and not result['meaning']:
                expected_action, expected_item, expected_negation = expected['meaning']
                action, item, negation = observed['meaning']
                if (action, negation) == (expected_action, expected_negation) and not {item, expected_item} <= KNOWN_ITEMS:
                    result['meaning'] = None
            break
        if 'quantity' in kinds and direction == ZH:
            pattern, quantities = measured_clause(target)
            matched = pattern.fullmatch(candidate) if pattern else None
            if matched:
                values = matched.groups()
                observed_quantities = tuple(measure_value(v, u, expected[0])
                                            for v, u, expected in zip(values[::2], values[1::2], quantities))
                result.update(dict.fromkeys(kinds, True))
                result['quantity'] = observed_quantities == quantities
                if evidence is not None:
                    evidence.update(rule='measured_clause', expected=fact_value(quantities),
                                    observed=fact_value(observed_quantities))
                break
        if 'quantity' in kinds and NUM_RE.search(target):
            matched = number_pattern(target, direction).fullmatch(candidate)
            if matched:
                result.update(dict.fromkeys(kinds, True))
                quantities = tuple(map(number, NUM_RE.findall(target)))
                observed_quantities = tuple(map(number, matched.groups()))
                result['quantity'] = observed_quantities == quantities
                if evidence is not None:
                    evidence.update(rule='number_template', expected=fact_value(quantities),
                                    observed=fact_value(observed_quantities))
                break
    for conflict in meta.get('contradictions') or ():
        if candidate == normalize(conflict['text']):
            result[conflict['type']] = False
            if evidence is not None:
                evidence['rule'] = 'registered_conflict'
                evidence.setdefault('conflicts', []).append(conflict)
    return result


CLAUSE_BOUNDARY = re.compile(r'(?:[，；;。！？!?\n]|(?<![0-9]),|,(?![0-9])|(?<![0-9])\.|\.(?![0-9]))+')


def split_clauses(text):
    return [part.strip() for part in CLAUSE_BOUNDARY.split(text) if part.strip()]


def conflict_reasons(verdicts):
    return tuple(sorted(k for k, value in verdicts.items() if value is False))


def clause_result(candidate, direction, references, clauses, whole_verdicts):
    parts = split_clauses(candidate)
    accepted = [{normalize(s) for s in clause['references']} for clause in clauses]
    verdicts = dict(whole_verdicts)
    evidence = {'rule': 'clause_count', 'total_clauses': len(clauses), 'observed_clauses': len(parts),
                'verdicts': verdicts}
    if len(parts) != len(clauses):
        known = set.union(*accepted)
        novel = set(map(normalize, parts)) - known
        conflicts = [{'index': i, **err} for i, clause in enumerate(clauses)
                     for err in clause['meta'].get('contradictions') or () if normalize(err['text']) in novel]
        if conflicts:
            verdicts.update({err['type']: False for err in conflicts})
            evidence.update(rule='registered_clause_conflict', clauses=conflicts)
            return 0., conflict_reasons(verdicts), evidence
    if len(parts) < len(clauses):
        # Keep the maximal retained core count and the union of core indices in all equally good alignments.
        core_indices = {i for i, c in enumerate(clauses) if c['core']}
        aligned = {0: (0, 0)}
        normalized = list(map(normalize, parts))
        for i, aliases in enumerate(accepted):
            next_aligned = aligned.copy()
            for index, (retained, indices) in aligned.items():
                if index < len(parts) and normalized[index] in aliases:
                    count = retained + (i in core_indices)
                    mask = indices | (1 << i) if i in core_indices else indices
                    best, possible = next_aligned.get(index + 1, (-1, 0))
                    if count >= best:
                        next_aligned[index + 1] = (count, possible | mask if count == best else mask)
            aligned = next_aligned
        if len(parts) in aligned:
            retained, possible = aligned[len(parts)]
            if retained < len(core_indices):
                verdicts['meaning'] = False
                evidence.update(rule='core_omission', omitted_core_min=len(core_indices) - retained,
                                missing_core_indices=sorted(i for i in core_indices if not possible & (1 << i)))
                return 0., ('meaning', 'core_omission'), evidence
    if len(parts) != len(clauses):
        return None, ('unjudged',), evidence
    covered = True
    local_verdicts, details = {}, []
    for i, (part, clause) in enumerate(zip(parts, clauses)):
        detail = {}
        local = fact_verdicts(part, direction, clause['references'], clause['meta'], detail)
        for kind, value in local.items():
            local_verdicts.setdefault(kind, []).append(value)
        covered = covered and all(local.values())
        if detail['rule'] != 'reference_match':
            details.append(dict(detail, index=i, verdicts=local))
    for kind, values in local_verdicts.items():
        if False in values:
            verdicts[kind] = False
        elif all(values):
            verdicts[kind] = True
        else:
            verdicts.setdefault(kind, None)
    evidence.update(rule='clause_facts', clauses=details)
    wrong = conflict_reasons(verdicts)
    if wrong:
        return 0., wrong, evidence
    # Question, exclamation and internal clause boundaries are part of the reference reading.
    marks = CLAUSE_BOUNDARY.findall(normalize(candidate))
    if covered and any(marks == CLAUSE_BOUNDARY.findall(normalize(ref)) for ref in references):
        return 1., ('equivalent',), evidence
    if covered:
        evidence['rule'] = 'clause_punctuation'
        verdicts['meaning'] = whole_verdicts.get('meaning')
    return None, ('unjudged',), evidence


def clause_reward(candidate, direction, references, clauses):
    return clause_result(candidate, direction, references, clauses, {})[0]


def translation_result(candidate, direction, references, meta):
    if meta['mode'] == 'term':
        targets = [normalize(ref) for ref in references]
        text = normalize(candidate)
        if text in targets:
            return 1., ('reference_match',), {'rule': 'term_match', 'reference_index': targets.index(text), 'verdicts': {}}
        return 0., ('term_miss',), {'rule': 'term_miss', 'verdicts': {}}
    evidence = {}
    facts = fact_verdicts(candidate, direction, references, meta, evidence)
    evidence['verdicts'] = facts
    wrong = conflict_reasons(facts)
    if wrong:
        if meta.get('long_sentence') and meta.get('clauses'):
            parts = split_clauses(candidate)
            if len(parts) == len(meta['clauses']):
                evidence['clauses'] = [{'index': i, 'conflict': err}
                                       for i, (part, clause) in enumerate(zip(parts, meta['clauses']))
                                       for err in clause['meta'].get('contradictions') or ()
                                       if normalize(err['text']) == normalize(part)]
        return 0., wrong, evidence
    if all(facts.values()):
        reason = 'reference_match' if evidence['rule'] == 'reference_match' else 'equivalent'
        return 1., (reason,), evidence
    if meta.get('long_sentence') and meta.get('clauses'):
        return clause_result(candidate, direction, references, meta['clauses'], facts)
    return None, ('unjudged',), evidence


def translation_reward(candidate, direction, references, meta):
    return translation_result(candidate, direction, references, meta)[0]
