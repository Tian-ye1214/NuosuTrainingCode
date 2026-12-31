import re
import unicodedata
from dataclasses import dataclass, field
from itertools import combinations

from .reasoning import reason_grade
from .translation import applicable_categories, conflict_reasons, normalize, translation_result


OBJECTIVE_TASKS = ('single_choice', 'multiple_choice', 'judgment', 'cloze', 'order')
FORMAT_BONUS = dict.fromkeys((*OBJECTIVE_TASKS, 'translation', 'ocr'), 0.2)
MAX_REWARD = {task: 1. + bonus for task, bonus in FORMAT_BONUS.items()}
TRUTH = {label: value for value, labels in (
    (True, ('true', 't', '1', '正确', '对', '是', '√')),
    (False, ('false', 'f', '0', '错误', '错', '否', '×')),
) for label in labels}


@dataclass(frozen=True)
class Score:
    answer_reward: float | None
    answer: str | None
    valid: bool
    reasons: tuple[str, ...] = ()
    evidence: dict = field(default_factory=dict)
    thinking_reward: int = 0
    format_bonus: float = 0.

    @property
    def hard_zero_reasons(self):
        return conflict_reasons(self.evidence.get('verdicts', {}))

    @property
    def reward(self):
        if self.answer_reward is None:
            return None
        if self.hard_zero_reasons:
            return 0.
        if self.answer_reward > 0. and self.thinking_reward:
            return self.answer_reward + self.format_bonus
        return self.answer_reward


class FirstRolloutMetrics:
    def __init__(self, n):
        keys = [f'answer_score/{task}' for task in MAX_REWARD]
        self.totals = {key: [0., 0] for key in (*keys, 'thinking_format_rate', 'pass@1', f'pass@{n}')}

    def record(self, task, scores):
        answers = [s.answer_reward for s in scores if s.answer_reward is not None]
        n = len(scores)
        observations = [(f'answer_score/{task}', sum(answers), len(answers)),
                        ('thinking_format_rate', sum(s.thinking_reward for s in scores), n)]
        if task in OBJECTIVE_TASKS:
            correct = sum(answer == 1. for answer in answers)
            observations.append(('pass@1', correct, n))
            if n > 1:
                observations.append((f'pass@{n}', int(correct > 0), 1))
        for key, value, count in observations:
            self.totals[key][0] += value
            self.totals[key][1] += count


def choices(text):
    return set(re.sub(r'[\s,，、;；]+', '', text).upper())


def parse_box(text):
    _, marker, tail = text.rpartition(r'\boxed{')
    answer, end, _ = tail.partition('}')
    if not marker:
        return None, 'missing_box'
    if not end:
        return None, 'incomplete_box'
    if '{' in answer:
        return None, 'nested_box'
    answer = answer.strip()
    return (answer, '') if answer else (None, 'empty_box')


def decode_completions(tokenizer, completion_ids, eos_token_ids):
    stops = set(eos_token_ids)
    sequences = [ids[:next((index for index, token in enumerate(ids) if token in stops), len(ids))]
                 for ids in completion_ids]
    return tokenizer.batch_decode(sequences, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def thinking_text(completion, think_prefilled):
    thought, closed, final = completion.partition('</think>')
    if not closed or '</think>' in final or '<think>' in final:
        return ''
    thought = thought.lstrip()
    if not think_prefilled:
        if not thought.startswith('<think>'):
            return ''
        thought = thought[len('<think>'):]
    return thought.strip() if '<think>' not in thought else ''


def thinking_reward(completion, think_prefilled):
    return int(bool(thinking_text(completion, think_prefilled)))


def final_response(completion):
    _, closed, final = completion.rpartition('</think>')
    if closed:
        return final.partition('<think>')[0]
    if r'\boxed{' in completion:
        tail = re.search(r'\\boxed\{[^{}]*\}\s*\Z', completion)
        return tail[0] if tail else ''
    return '' if '<think>' in completion else completion


def translation_text(final):
    return (parse_box(final)[0] or final).strip()


def ocr_text(text):
    return unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n')).strip('\n')


def edit_column(pattern, text):
    """Myers' bit vectors encode the two possible nonzero differences between adjacent cells."""
    matches = {}
    for i, char in enumerate(pattern):
        matches[char] = matches.get(char, 0) | (1 << i)
    mask = (1 << len(pattern)) - 1
    positive, negative = mask, 0
    for char in text:
        equal = matches.get(char, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        above = ((negative | ~(horizontal | positive)) << 1) | 1
        below = (positive & horizontal) << 1
        positive = (below | ~(vertical | above)) & mask
        negative = vertical & above
    return positive, negative


def ocr_distance(prediction, reference):
    if prediction == reference:
        return 0
    short, long = (reference, prediction) if len(reference) <= len(prediction) else (prediction, reference)
    if not short:
        return len(long)
    positive, negative = edit_column(short, long)
    return len(long) + positive.bit_count() - negative.bit_count()


def cloze_result(candidate, blanks):
    filled = candidate.split('|') if candidate is not None else []
    extra = max(0, len(filled) - len(blanks))
    filled.extend([''] * (len(blanks) - len(filled)))
    matches = [normalize(word) in {normalize(alias) for alias in blank['aliases']}
               for word, blank in zip(filled, blanks)]
    critical = [i for i, blank in enumerate(blanks) if blank['critical']]
    wrong = [i for i, match in enumerate(matches) if not match]
    critical_wrong = [i for i in critical if not matches[i]]
    missing = [i for i, value in enumerate(filled[:len(blanks)]) if not value.strip()]
    critical_correct = len(critical) - len(critical_wrong)
    evidence = {'rule': 'cloze', 'total_blanks': len(blanks), 'matched_blanks': sum(matches),
                'critical_total': len(critical), 'critical_correct': critical_correct,
                'ordinary_total': len(blanks) - len(critical), 'ordinary_correct': sum(matches) - critical_correct,
                'wrong_indices': wrong, 'missing_indices': missing, 'critical_wrong_indices': critical_wrong,
                'extra_count': extra}
    value = 0. if extra or critical_wrong else sum(matches) / len(blanks)
    reasons = []
    if extra:
        reasons.append('extra_blank')
    if critical_wrong:
        reasons.append('critical_blank')
    if len(wrong) > len(critical_wrong):
        reasons.append('ordinary_blank')
    if missing:
        reasons.append('missing_blank')
    if 0 < value < 1:
        reasons.append('partial')
    return value, tuple(reasons) or ('correct',), evidence


def order_result(candidate, answer, meta):
    # Remove display spacing from both complete strings and fragments; keep internal sentence punctuation.
    text = ''.join(candidate.split())
    pieces = [''.join(piece.split()) for piece in meta['fragments']]
    n = len(pieces)
    total = n * (n - 1) // 2
    evidence = {'rule': 'fragment_order', 'total_fragments': n, 'total_pairs': total}
    if text == ''.join(answer.split()):
        evidence.update(permutation=list(range(n)), correct_pairs=total, inverted_critical_pairs=[])
        return 1., ('correct',), evidence

    def orders(offset, remaining):
        if not remaining and offset == len(text):
            yield ()
        for i in remaining:
            if text.startswith(pieces[i], offset):
                rest = tuple(j for j in remaining if j != i)
                for suffix in orders(offset + len(pieces[i]), rest):
                    yield (i, *suffix)

    indices = next(orders(0, tuple(range(len(pieces)))), None)
    if indices is None:
        pattern = '|'.join(re.escape(p) for p in sorted(pieces, key=len, reverse=True))
        found = [m[0] for m in re.finditer(pattern, text)]
        counts = [found.count(p) for p in pieces]
        missing = [i for i, count in enumerate(counts) if count == 0]
        repeated = [i for i, count in enumerate(counts) if count > 1]
        unmatched = len(text) - sum(map(len, found))
        evidence.update(rule='fragment_inventory', missing_indices=missing, repeated_indices=repeated,
                        unmatched_chars=unmatched)
        reasons = tuple(label for label, applies in (('missing_fragment', missing), ('repeated_fragment', repeated),
                                                     ('extra_fragment', unmatched)) if applies)
        return 0., reasons or ('fragment_mismatch',), evidence
    inverted = [[a, b] for a, b in meta['critical_before'] if indices.index(a) > indices.index(b)]
    correct = sum(a < b for a, b in combinations(indices, 2))
    evidence.update(permutation=list(indices), correct_pairs=correct, inverted_critical_pairs=inverted)
    if inverted:
        return 0., ('critical_order',), evidence
    return correct / total, ('wrong_order', 'partial') if correct else ('wrong_order',), evidence


def choice_result(task, candidate, answer):
    selected, expected = choices(candidate), choices(answer)
    missing, extra = expected - selected, selected - expected
    invalid = selected - set('ABCD')
    evidence = {'rule': task, 'selected': sorted(selected), 'expected': sorted(expected), 'missing': sorted(missing),
                'extra': sorted(extra), 'invalid': sorted(invalid)}
    if selected == expected:
        return 1., ('correct',), evidence
    if task == 'single_choice':
        reasons = tuple(label for label, applies in (('invalid_choice', invalid), ('extra_choice', len(selected) > 1),
                                                     ('missing_choice', not selected)) if applies)
        return 0., reasons or ('wrong_choice',), evidence
    value = 0. if extra else len(selected) / len(expected)
    reasons = tuple(label for label, applies in (('missing_choice', missing), ('extra_choice', extra),
                                                 ('invalid_choice', invalid), ('partial', 0 < value < 1)) if applies)
    return value, reasons, evidence


def score(completion, task, answer, masked_text=None, finish_reason='stop', *, direction=None, references=None, meta=None,
          think_prefilled=False, prompt=None):
    rationale = thinking_text(completion, think_prefilled)
    thinking = int(bool(rationale))
    completion = final_response(completion)

    def rated(value, candidate, reasons, evidence):
        bonus = 0.
        if rationale and value is not None and value > 0.:
            bonus = FORMAT_BONUS[task]
            evidence['reasoning'] = reason_grade(rationale, task, prompt, answer, candidate, meta or {},
                                                 references or [answer])
        return Score(value, candidate, True, reasons, evidence, thinking, format_bonus=bonus)

    if task == 'ocr':
        candidate, reference = ocr_text(completion), ocr_text(answer)
        errors = ocr_distance(candidate, reference)
        cer = errors / len(reference) if reference else None
        evidence = {'rule': 'cer', 'edit_errors': errors, 'reference_chars': len(reference),
                    'prediction_chars': len(candidate), 'cer': cer, 'reference_newlines': reference.count('\n'),
                    'prediction_newlines': candidate.count('\n')}
        if not candidate.strip():
            return Score(0., candidate, False, ('format', 'ocr_empty'), evidence, thinking)
        value = max(0., 1 - cer) if cer is not None else 0.
        reason = 'ocr_exact' if value == 1 else 'ocr_clipped' if value == 0 else 'ocr_edit'
        return rated(value, candidate, (reason,), evidence)
    if task == 'translation':
        candidate = translation_text(completion)
        if not candidate:
            evidence = {'verdicts': dict.fromkeys(sorted(applicable_categories(meta)))}
            return Score(0., None, False, ('format', 'empty_translation'), evidence, thinking)
        value, reasons, evidence = translation_result(candidate, direction, references or [answer], meta)
        return rated(value, candidate, reasons, evidence)
    candidate, problem = parse_box(completion)
    if candidate is None:
        evidence = {'rule': 'answer_box', 'problem': problem, 'finish_reason': finish_reason}
        if task == 'cloze' and meta and meta.get('blanks'):
            _, _, blanks = cloze_result(None, meta['blanks'])
            evidence.update(blanks, rule='answer_box')
        return Score(0., None, False, ('format', problem), evidence, thinking)
    if task in ('single_choice', 'multiple_choice'):
        value, reasons, evidence = choice_result(task, candidate, answer)
    elif task == 'judgment':
        selected, expected = TRUTH.get(candidate.lower()), TRUTH[answer.lower()]
        value = float(selected == expected)
        reasons = ('correct',) if value else ('invalid_label',) if selected is None else ('wrong_label',)
        evidence = {'rule': 'judgment', 'selected': selected, 'expected': expected}
    elif meta and meta.get('blanks'):
        value, reasons, evidence = cloze_result(candidate, meta['blanks'])
    elif meta and meta.get('fragments'):
        value, reasons, evidence = order_result(candidate, answer, meta)
    else:
        # Earlier JSONL rows encode the answer as the whole text and use character masks.
        positions = [i for i, char in enumerate(masked_text) if char == '_'] if task == 'cloze' else range(len(answer))
        same_length = len(candidate) == len(answer)
        matches = sum(candidate[i] == answer[i] for i in positions) if same_length else 0
        value = matches / len(positions) if same_length else 0.
        reasons = ('correct',) if value == 1 else ('partial',) if value else ('character_mismatch',)
        evidence = {'rule': 'legacy_positions', 'matched': matches, 'total': len(positions), 'same_length': same_length}
    return rated(value, candidate, reasons, evidence)
