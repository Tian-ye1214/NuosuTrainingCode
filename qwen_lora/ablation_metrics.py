"""Corpus generation metrics and reference-by-prediction confusion counts."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import zip_longest
import re
from string import ascii_uppercase

import numpy as np
from sacrebleu.metrics import BLEU, CHRF


SEMANTIC = {'翻译': 'translation', '语序恢复': 'order', '图片翻译': 'image_translation', '总结': 'summary'}
DIRECTIONS = {'中文→彝文': 'zh_yi', '彝文→中文': 'yi_zh', '英文→彝文': 'en_yi', '彝文→英文': 'yi_en'}
RULE_TASKS = ('单选', '多选', '选项式完型', '开放式完型', '改错', 'OCR识别')
INVALID = '无效'
GAP = '∅'


def align(reference, prediction):
    """Levenshtein backtrace, preferring a diagonal on equal costs."""
    if reference == prediction:
        yield from zip(reference, prediction)
        return
    i, j = len(reference), len(prediction)
    columns = np.arange(j + 1, dtype=np.int32)
    costs = np.empty((i + 1, j + 1), dtype=np.int32)
    costs[0] = columns
    chars = np.array(list(prediction), dtype='U1')
    for n, char in enumerate(reference, 1):
        prev, row = costs[n - 1], costs[n]
        row[0] = n
        row[1:] = np.minimum(prev[1:] + 1, prev[:-1] + (chars != char))
        # A run of insertions from column k costs row[k] + (column - k).
        row[:] = np.minimum.accumulate(row - columns) + columns
    while i or j:
        if i and j and costs[i, j] == costs[i-1, j-1] + (reference[i-1] != prediction[j-1]):
            i -= 1
            j -= 1
            yield reference[i], prediction[j]
        elif i and costs[i, j] == costs[i-1, j] + 1:
            i -= 1
            yield reference[i], GAP
        else:
            j -= 1
            yield GAP, prediction[j]


def unbox(text):
    match = re.fullmatch(r'\\boxed\{([^{}]*)\}', text.strip())
    return match[1].strip() if match else ''


def option_letter(line, choices):
    line = line.strip()
    if line in choices:
        return line
    pair = re.fullmatch(r'([A-L])[.．]\s*(.+)', line)
    if pair:
        return pair[1] if choices.get(pair[1]) == pair[2] else INVALID
    return next((letter for letter, word in choices.items() if word == line), INVALID)


def count_rule(counts, record, text):
    task = record['type']
    if task in ('单选', '多选'):
        options = ascii_uppercase[:record['options']]
        answer, guess = unbox(record['output']), unbox(text)
        if task == '单选':
            counts[task][answer, guess if len(guess) == 1 and guess in options else INVALID] += 1
        else:
            valid = bool(guess) and set(guess) <= set(options) and len(guess) == len(set(guess))
            for letter in options:
                truth = str(int(letter in answer))
                prediction = str(int(letter in guess)) if valid else INVALID
                counts[task][truth, prediction] += 1
    elif task == '完型填空':
        lines = unbox(text).replace('、\n', '\n').splitlines()
        if record['source']['subtype'] == '选项式':
            options = record['input'].replace('；\n', '\n')
            choices = dict(re.findall(r'(?m)^([A-L])\.\s*(.+)$', options))
            for index, answer in enumerate(record['answers']):
                guess = option_letter(lines[index], choices) if index < len(lines) else INVALID
                counts['选项式完型'][answer, guess] += 1
        else:
            answers = unbox(record['output']).replace('、\n', '\n').splitlines()
            for answer, guess in zip_longest(answers, lines, fillvalue=''):
                counts['开放式完型'].update(align(answer.strip(), guess.strip()))
    else:
        counts[task].update(align(record['output'], text.strip()))


def rule_scores(task, matrix, *, macro=False):
    actual, predicted, correct = Counter(), Counter(), Counter()
    for (truth, guess), count in matrix.items():
        actual[truth] += count
        predicted[guess] += count
        if truth == guess:
            correct[truth] += count
    # Macro averages weight selected and unselected options equally.
    labels = actual.keys() - {GAP}
    if task == '多选' and not macro:
        labels = {'1'}
    precision = recall = f1 = 0.0
    for label in labels:
        hits = correct[label]
        precision += hits / max(predicted[label], 1)
        recall += hits / max(actual[label], 1)
        f1 += 2 * hits / max(actual[label] + predicted[label], 1)
    scale = 100 / max(len(labels), 1)
    tag = 'Macro-' if macro else ''
    return {'Accuracy': 100 * correct.total() / actual.total(),
            tag + 'Precision': precision * scale, tag + 'Recall': recall * scale, tag + 'F1': f1 * scale}


@lru_cache(maxsize=1)
def corpus_metrics(references):
    # All evaluations share the same reference n-grams.
    return CHRF(word_order=2, references=[references]), BLEU(tokenize='char', references=[references])


def tokens_per_1k_chars(token_ids, predictions):
    chars = sum(map(len, predictions))
    if chars:
        return 1000 * sum(map(len, token_ids)) / chars


def scoring_text(record, text):
    # Keep the original line-based scoring unit. Within-line translation variants still count.
    if record['type'] == '翻译' and record['source'].get('relation') in ('一对多', '逐条翻译', '多对多'):
        return text.replace('；\n', '\n').replace('、\n', '\n')
    if record['type'] == '语序恢复' and len(record['output'].partition('\n')[0]) > len(record['input']):
        return text.replace('；\n', '\n', 1)
    return text


def score(records, predictions, prefix, *, macro=False):
    semantic, groups = [], defaultdict(list)
    order_zh = []
    counts = defaultdict(Counter)
    for index, (record, prediction) in enumerate(zip(records, predictions, strict=True)):
        if record['category'] == '语义类':
            row = len(semantic)
            semantic.append(index)
            groups[''].append(row)
            groups['_' + SEMANTIC[record['type']]].append(row)
            if record['type'] == '翻译':
                groups['_' + DIRECTIONS[record['source']['direction']]].append(row)
                if record['source']['direction'] == '彝文→中文' and record['source'].get('relation') == '一对多':
                    groups['_yi_zh_multi'].append(row)
            elif record['type'] == '总结' and record['source'].get('language') == '中文':
                groups['_summary_zh'].append(row)
            elif record['type'] == '语序恢复' and record['source'].get('direction') == '彝文→中文':
                order_zh.append((prediction.partition('\n')[2], record['output'].partition('\n')[2]))
        else:
            count_rule(counts, record, prediction)
    n_semantic = len(semantic)
    scores = {f'{prefix}/samples': len(records), f'{prefix}/semantic_samples': n_semantic,
              f'{prefix}/rule_samples': len(records) - n_semantic}
    if semantic:
        hypotheses = [scoring_text(records[i], predictions[i]) for i in semantic]
        chrf_pp, bleu = corpus_metrics(tuple(scoring_text(records[i], records[i]['output']) for i in semantic))
        chrf = CHRF()
        if order_zh:
            predicted, expected = zip(*order_zh)
            scores[f'{prefix}/chrF_order_zh'] = chrf.corpus_score(predicted, [expected]).score
        char_stats = np.asarray(chrf_pp._extract_corpus_statistics(hypotheses, None))
        bleu_stats = np.asarray(bleu._extract_corpus_statistics(hypotheses, None))
        for suffix, ids in groups.items():
            # chrF++ begins with the same six character n-gram triplets as chrF.
            stats = char_stats[ids].sum(axis=0).tolist()
            scores[f'{prefix}/chrF{suffix}'] = chrf._compute_score_from_stats(stats[:18]).score
            scores[f'{prefix}/chrF++{suffix}'] = chrf_pp._compute_score_from_stats(stats).score
            scores[f'{prefix}/BLEU{suffix}'] = bleu._compute_score_from_stats(bleu_stats[ids].sum(axis=0).tolist()).score
    for task, matrix in counts.items():
        for name, value in rule_scores(task, matrix, macro=macro).items():
            scores[f'{prefix}/{name}_{task}'] = value
    matrices = {task: [[a, b, n] for (a, b), n in matrix.most_common()] for task, matrix in counts.items()}
    return scores, matrices


def confusion_charts(matrices):
    from pyecharts import options as opts
    from pyecharts.charts import HeatMap

    for task in RULE_TASKS:
        if task not in matrices:
            continue
        cells = matrices[task]
        zoom = []
        if task in ('改错', 'OCR识别', '开放式完型'):
            # Keep every nonzero cell without expanding the entire character vocabulary squared.
            labels = predicted = list(dict.fromkeys(c for a, b, _ in cells for c in (a, b)))
            index = {c: i for i, c in enumerate(labels)}
            grid = [[index[b], index[a], n] for a, b, n in cells]
            if len(labels) > 20:
                window = dict(range_start=None, range_end=None, start_value=0, end_value=19)
                zoom = [opts.DataZoomOpts(xaxis_index=0, **window),
                        opts.DataZoomOpts(yaxis_index=0, orient='vertical', **window)]
        else:
            labels = list('01' if task == '多选' else 'ABCDEF' if task == '单选' else 'ABCDEFGHIJKL')
            predicted = labels + [INVALID]
            values = {(a, b): n for a, b, n in cells}
            grid = [[x, y, values.get((a, b), 0)] for y, a in enumerate(labels) for x, b in enumerate(predicted)]
        chart = HeatMap().add_xaxis(predicted)
        chart.add_yaxis('次数', labels, grid, label_opts=opts.LabelOpts(is_show=True))
        chart.set_global_opts(legend_opts=opts.LegendOpts(is_show=False), datazoom_opts=zoom,
                              xaxis_opts=opts.AxisOpts(name='预测'),
                              yaxis_opts=opts.AxisOpts(name='真实', is_inverse=True),
                              visualmap_opts=opts.VisualMapOpts(is_show=False, max_=max(cell[2] for cell in grid)))
        chart.options['grid'] = dict(left=8, top=24, right=50, bottom=42 if zoom else 8, containLabel=True)
        yield task, chart
