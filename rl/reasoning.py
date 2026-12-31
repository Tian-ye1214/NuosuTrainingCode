"""Grade the one-sentence justification against the current training row."""
import re
from itertools import combinations

from .translation import normalize


QUOTES = str.maketrans('', '', '“”‘’「」『』"\'【】')
LINK = r'(?:对应|意为|意思是|表示|指的是|译为|译成|译作|指|是|为|即|读作|写作|→|=)'
GENERIC = re.compile(r'(?:根据题意|根据原文|根据上下文|根据词义|翻译不准确|译文正确|分析可知|'
                     r'按原文顺序|逐行抄录|保留原意|根据语境|符合题意|翻译准确|意思一致|主谓一致)'
                     r'(?:,?(?:故|所以|因此)?(?:选择?|答案是|答案为)(?:[A-D、,]+|对|错))?')
SLOTS = {
    '主语': '主语|人称|主词', '数值': '数值|数字|数量|年龄|岁数|金额|时间|数目',
    '日期': '日期|时间|日子', '家庭成员': '家庭成员|亲属|称谓|亲戚',
    '给予者与接受者': '给予者|接受者|方向|主客体',
    'predicate': '谓语|动作|动词', 'polarity': '肯否|语气|极性',
    'giver': '给予者|发送者', 'receiver': '接受者|接收者', 'item': '物品|宾语',
    'location': '地点|位置', 'direction': '方向|主客体', 'meaning': '语义|词义|意思',
}
# Built from the local SFT lexicon once before training.
SLOT_TERMS = {}


def clean(text):
    return re.sub(r'\s+', '', normalize(text).translate(QUOTES))


def anchor(value):
    """Keep 18 distinct from 118, 180 and decimal quantities."""
    word = re.escape(value)
    if value[:1].isdigit():
        word = r'(?<![\d.])' + word
    if value[-1:].isdigit():
        word += r'(?!\d|\.\d)'
    if value in ('我', '你', '他', '她'):
        word += r'(?!们)'
    return word


def slot_anchor(slot, value):
    terms = SLOT_TERMS.get(slot, {})
    zh = terms.get(value, value)
    forms = [anchor(zh)] + [anchor(yi) for yi, word in terms.items() if word == zh]
    return '(?:' + '|'.join(forms) + ')'


def question_text(prompt):
    if not prompt:
        return ''
    if isinstance(prompt, str):
        return prompt
    content = prompt[-1]['content']
    if isinstance(content, list):
        return ''.join(p.get('text', '') for p in content)
    return content


def term_grade(text, source, targets, distractors=()):
    for word in distractors:
        if word and re.search(rf'(?<!不)(?<!非){LINK}(?:汉语|彝文)?{anchor(word)}', text):
            return 'conflict'
    hits = [w for w in targets if w and re.search(anchor(w), text)]
    if any(re.search(rf'(?:不|非|并非){LINK}?(?:汉语|彝文)?{anchor(w)}', text) for w in hits):
        return 'conflict'
    if not hits or not re.search(LINK, text):
        return 'unverified'
    if source and source in text and len(hits) == len(targets):
        language = r'(?:汉语|彝文|彝语|中文)'
        link = rf'(?:的|在)?{language}?(?:中|词义|译法|意思|可|可以)?{LINK}的?{language}?'
        src = anchor(source)
        linked = [re.search(rf'{src}{link}{anchor(w)}|{anchor(w)}{link}{src}', text) for w in hits]
        if all(linked) or (any(linked) and all(re.search(rf'[、,和及与]{anchor(w)}', text)
                                             for w, match in zip(hits, linked) if not match)):
            return 'supported'
        if len(targets) == 1 and re.search(rf'{src}[^。;]{{1,32}},对应的{language}是{anchor(hits[0])}', text):
            return 'supported'
    return 'partial'


def choice_grade(text, question, answer):
    conclusion = re.findall(r'(?:选择?(?:选项)?|答案(?:是|为)|应为)([A-D](?:[、,和及]?[A-D])*)', text)
    if conclusion and set(re.findall('[A-D]', conclusion[-1])) != set(answer):
        return 'conflict'
    options = {k: clean(v) for k, v in re.findall(
        r'^([A-D])[.．]\s*(.+?)(?=\n[A-D][.．]|\n将所选字母|\Z)', question, re.M | re.S)}
    source = re.search('“(.+?)”(?:的|语境)', question, re.S)
    return term_grade(text, clean(source[1]) if source else '',
                      [options[k] for k in answer if k in options],
                      [v for k, v in options.items() if k not in answer])


def judgment_grade(text, question, meta):
    change = meta.get('change')
    if not change:
        if re.search(r'选错|选择错|译错|翻译错误|不一致|不准确', text):
            return 'conflict'
        pair = re.search(r'原文：(.+?)\n(?:汉语|彝文)译文：(.+?)\n判断', question, re.S)
        if pair:
            return term_grade(text, clean(pair[1]), [clean(pair[2])])
        return 'unverified'
    if re.search(r'选对|选择对|翻译正确|翻译准确|译文正确|译文准确|完全一致|意思一致', text):
        return 'conflict'
    slot = change['slot']
    before, after = (slot_anchor(slot, clean(change[k])) for k in ('before', 'after'))
    # Both the error and its correction must be attributed in the right direction.
    source = r'(?:原文|原句|应为|应该是|正确的是|原意是)'
    target = r'(?:译文(?!把|将)|译成|译为|译作|误作|写成)'
    gap = r'[^,。;]{0,8}?'
    # Match the nearest annotated value, so “原文18岁被译为17岁” has two separate claims.
    claims = re.finditer(rf'(?:(?P<src>{source})|{target}){gap}(?:(?P<original>{before})|{after})', text)
    if any(bool(m['src']) != bool(m['original']) for m in claims):
        return 'conflict'
    if re.search(rf'{before}.{{0,14}}(?:{target}|而非|不是|变成|改成){gap}{after}'
                 rf'|{after}.{{0,14}}{source}{gap}{before}', text):
        return 'supported'
    reference = clean(meta.get('reference', ''))
    if reference and re.search(rf'(?:应为|应该是|应译为|正确的是)[:：]?{anchor(reference)}', text):
        return 'supported'
    mentions_both = re.search(before, text) and re.search(after, text)
    if (mentions_both or re.search(SLOTS.get(slot, slot), text)) and re.search(
            r'错|误|不符|不对|不一致|改变|变了|变化|不同|不一样|不相同|差异', text):
        return 'partial'
    return 'unverified'


def translation_grade(text, meta):
    parts = [meta] + [c['meta'] for c in meta.get('clauses', ())]
    facts = {}
    for part in parts:
        for conflict in part.get('contradictions', ()):
            phrase = clean(conflict['text'])
            if phrase and phrase in text and not re.search(rf'(?:不是|并非|不能译为){anchor(phrase)}', text):
                return 'conflict'
        for fact in part.get('facts', ()):
            slot = {'subject': '主语', 'quantity': '数值'}.get(fact['slot'], fact['slot'])
            value = clean(fact['value'])
            if slot not in ('语境', 'meaning') and value:
                facts.setdefault(slot, set()).update(value.split(','))
    grade = 'unverified'
    for slot, values in facts.items():
        claim = rf'(?:{SLOTS.get(slot, slot)})(?:应该|应当|应)?(?:是|为|指|对应|表示|译为|[:：])'
        for m in re.finditer(claim, text):
            if not any(re.match(slot_anchor(slot, v), text[m.end():]) for v in values):
                return 'conflict'
            grade = 'supported'
        for value in values:
            term = slot_anchor(slot, value)
            if re.search(rf'(?:不是|并非|不应为){term}', text):
                return 'conflict'
            if len(value) > 1 and re.search(term, text):
                if re.search(rf'(?:保留|保持|原文是|原文为){term}', text):
                    grade = 'supported'
                elif grade != 'supported' and re.search(LINK, text):
                    grade = 'partial'
    return grade


def cloze_grade(text, blanks, references):
    hits = 0
    for i, blank in enumerate(blanks, 1):
        aliases = [clean(v) for v in blank['aliases']]
        numeral = '一二三四五六七八九'[i-1:i]
        match = re.search(rf'(?:第?[{i}{numeral}]空|〔{i}〕)(?:应|要)?(?:填入|填|为|是|[:：])', text)
        if match and not any(text.startswith(a, match.end()) for a in aliases):
            return 'conflict'
        if any(re.search(rf'(?:不填|不应填|不能填入){anchor(a)}', text) for a in aliases):
            return 'conflict'
        hits += any(a in text for a in aliases)
    if hits and any(clean(ref) in text for ref in references) and re.search(r'填|补全|还原|原句', text):
        return 'supported'
    if hits and re.search(r'填|空|对应|译为', text):
        return 'partial'
    return 'unverified'


def order_grade(text, meta):
    fragments = [clean(f).strip(',;，；。!？?') for f in meta.get('fragments', ())]
    critical = meta.get('critical_before', ())
    grade = 'unverified'

    def before(x, y):
        return re.search(rf'{x}应?(?:排在|在){y}(?:之前|前面|前)|{x}先于{y}'
                         rf'|先{x}[,、]?(?:再|后|然后){y}|{y}(?:在|排在){x}(?:之后|后面|后)', text)

    mentioned = [i for i, f in enumerate(fragments) if f and f in text]
    for i, j in combinations(mentioned, 2):
        a, b = map(re.escape, (fragments[i], fragments[j]))
        if before(b, a):
            return 'conflict'
        if before(a, b):
            if not critical or [i, j] in critical:
                grade = 'supported'
            elif grade != 'supported':
                grade = 'partial'
    return grade


def ocr_grade(text, answer, candidate):
    lines, predicted = answer.splitlines(), candidate.splitlines()
    count = re.search(r'(?:共|有)(\d+)行', text)
    if count and count[1] != str(len(lines)):
        return 'conflict'
    grade = 'partial' if count and len(lines) == len(predicted) else 'unverified'
    for label, i in (('首行|第一行', 0), ('末行|最后一行', -1)):
        claim = re.search(rf'(?:{label})(?:是|为|写着|[:：])([^,。;]+)', text)
        if claim:
            if not lines or claim[1] != clean(lines[i]).rstrip(',;'):
                return 'conflict'
            if predicted and clean(predicted[i]) == clean(lines[i]):
                grade = 'supported'
    return grade


def check_evidence(text, task, question, answer, candidate, meta, references):
    if task in ('single_choice', 'multiple_choice'):
        return choice_grade(text, question, answer)
    if task == 'judgment':
        return judgment_grade(text, question, meta)
    if task == 'cloze':
        return cloze_grade(text, meta.get('blanks', ()), references)
    if task == 'order':
        return order_grade(text, meta)
    if task == 'ocr':
        return ocr_grade(text, answer, candidate)
    if meta.get('mode') == 'term':
        source = re.search('“(.+?)”', question)
        return term_grade(text, clean(source[1]) if source else '', [clean(candidate)])
    return translation_grade(text, meta)


def reason_grade(reason, task, prompt, answer, candidate, meta, references):
    text = clean(reason)
    if not text or text == clean(candidate) or re.fullmatch(r'[A-D、,]+', text):
        return 'unverified'
    question = question_text(prompt)
    quotes = re.findall(r'(?:原文|题目给出的彝语|彝语中|彝文中)的?[“「"]([^”」"]+)[”」"]', reason)
    if question and any(re.search(r'[\ua000-\ua4cf]', q) and q not in question for q in quotes):
        return 'conflict'
    grade = check_evidence(text, task, question, answer, candidate, meta, references)
    if grade == 'unverified' and GENERIC.fullmatch(text):
        return 'generic'
    return grade
