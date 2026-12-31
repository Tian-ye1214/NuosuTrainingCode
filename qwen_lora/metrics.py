"""Globally aggregated training metrics and SwanLab reporting."""
from contextlib import ExitStack, closing, contextmanager
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from accelerate.utils import reduce
from sacrebleu.metrics import BLEU, CHRF

from .ablation_metrics import RULE_TASKS, confusion_charts


TRAIN_KEYS = ('loss', 'grad_norm', 'token_acc', 'PPL', 'lr', 'activation_norm',
              'gradient_distribution', 'samples', 'effective_tokens', 'tokens_per_second')
BLEU_DIRECTIONS = {
    'zh_to_yi/BLEU-char': ('请将以下汉语翻译成彝文，只输出译文。', 'char'),
    'yi_to_zh/BLEU-zh': ('请将以下彝文翻译成汉语，只输出译文。', 'zh'),
}
TEST_KEYS = ('chrF', 'chrF++', 'char_accuracy', 'effective_samples', *BLEU_DIRECTIONS)
ALLOWED_KEYS = {f'train/{k}' for k in TRAIN_KEYS} | {f'test/{k}' for k in TEST_KEYS}
ABLATION_TRAIN_KEYS = {f'train/{k}' for k in ('loss', 'PPL', 'token_acc', 'lr', 'grad_norm', 'samples')}
RULE_KEYS = {f'test/{name}_{task}' for task in RULE_TASKS
             for name in ('Accuracy', 'Macro-Precision', 'Macro-Recall', 'Macro-F1')}


class MetricAccumulator:
    def __init__(self, device='cpu'):
        self.totals = torch.zeros(4, dtype=torch.float64, device=device)

    def update(self, nll_sum, correct_tokens, answer_tokens, batch_stats=None):
        values = (nll_sum, correct_tokens, answer_tokens, (batch_stats or {}).get('samples', 0))
        for i, value in enumerate(values):
            self.totals[i].add_(torch.as_tensor(value, device=self.totals.device).detach())

    def compute(self, prefix):
        nll, correct, self.tokens, self.samples = reduce(self.totals, reduction='sum').tolist()
        self.totals.zero_()
        loss = nll / self.tokens
        return {f'{prefix}/loss': loss, f'{prefix}/token_acc': correct / self.tokens,
                f'{prefix}/PPL': float(torch.tensor(loss, dtype=torch.float64).exp())}


def _char_accuracy(prediction, reference):
    if prediction == reference:
        return 1.0
    row = list(range(len(reference) + 1))
    for i, predicted in enumerate(prediction, 1):
        next_row = [i]
        for j, expected in enumerate(reference, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (predicted != expected)))
        row = next_row
    return 1 - row[-1] / max(len(prediction), len(reference))


def generation_scores(token_ids, reference_ids, tokenizer, instructions, max_tokens):
    kept = [i for i, tokens in enumerate(token_ids) if len(tokens) < max_tokens]
    scores = {'test/effective_samples': len(kept)}
    if not kept:
        return scores
    predictions = tokenizer.batch_decode([token_ids[i] for i in kept], skip_special_tokens=True)
    references = tokenizer.batch_decode([reference_ids[i] for i in kept], skip_special_tokens=True)
    instructions = [instructions[i] for i in kept]
    for name, order in (('chrF', 0), ('chrF++', 2)):
        metric = CHRF(char_order=6, word_order=order, beta=2)
        scores[f'test/{name}'] = metric.corpus_score(predictions, [references]).score
    scores['test/char_accuracy'] = math.fsum(map(_char_accuracy, predictions, references)) / len(kept)
    for name, (instruction, tokenize) in BLEU_DIRECTIONS.items():
        indices = [i for i, task in enumerate(instructions) if task == instruction]
        if indices:
            hypotheses = [predictions[i] for i in indices]
            targets = [[references[i] for i in indices]]
            scores[f'test/{name}'] = BLEU(tokenize=tokenize).corpus_score(hypotheses, targets).score
    return scores


def generation_consistency(expected, actual):
    keys = ['seed', 'token_ids', 'scores']
    keys.extend(k for k in ('cumulative_logprobs', 'backend', 'step', 'adapter_tensor_sha256', 'options')
                if k in expected or k in actual)
    checks = {k: k in expected and k in actual and expected[k] == actual[k] for k in keys}
    return dict(checks, passed=all(checks.values()))


class ActivationObserver:
    """RMS over valid tokens in the selected layers; excludes recomputed backward."""
    def __init__(self, model, layers):
        self.mask = None
        self.totals = None
        self.handles = [module.register_forward_hook(self.observe)
                        for name, module in model.named_modules()
                        if any(name.endswith(f'layers.{i}') for i in layers)]

    def observe(self, module, args, output):
        if self.mask is None:
            return
        value = output[0] if isinstance(output, tuple) else output
        if self.totals is None:
            self.totals = torch.zeros(2, dtype=torch.float64, device=value.device)
        with torch.no_grad():
            size = max(1, 1_048_576 // value.shape[-1])
            for start in range(0, value.shape[1], size):
                chunk = value[:, start:start+size].detach().float()
                mask = self.mask[:, start:start+size, None]
                self.totals[0] += torch.where(mask, chunk, 0.).square().sum(dtype=torch.float64)
                self.totals[1] += mask.sum() * value.shape[-1]

    @contextmanager
    def capture(self, mask):
        with ExitStack() as restore:
            restore.callback(setattr, self, 'mask', self.mask)
            self.mask = mask
            yield

    def compute(self):
        squares, count = reduce(self.totals, reduction='sum').tolist()
        self.totals.zero_()
        return math.sqrt(squares / count)

    def close(self):
        for handle in self.handles:
            handle.remove()


def gradient_distribution(parameters, device, partitioned=False):
    """Read globally reduced gradients BEFORE ZeRO's update clears them."""
    if partitioned:
        optimizer = parameters[0]._z3_optimizer
        optimizer.reduce_and_partition_stream.synchronize()
        partitions = optimizer._DeepSpeedZeroOptimizer_Stage3__param_id_to_grad_partition
    gradients = []
    for parameter in parameters:
        gradient = partitions[parameter.ds_id] if partitioned else parameter.grad
        if gradient is not None:
            gradient = gradient.detach().reshape(-1)
            if partitioned:
                size = parameter.ds_tensor.numel()
                length = min(size, max(0, parameter.ds_numel - dist.get_rank() * size))
                gradient = gradient[:length]
            if gradient.numel():
                gradients.append(gradient)
    limits = torch.stack([torch.stack(torch.aminmax(g)) for g in gradients]).to(device, torch.float32)
    extent = limits.abs().max()
    if dist.is_initialized():
        dist.all_reduce(extent, op=dist.ReduceOp.MAX)
    edges = torch.linspace(-extent.clamp_min(1e-30), extent.clamp_min(1e-30), 65, device=device)
    bins = torch.zeros(64, dtype=torch.int64, device=device)
    moments = torch.zeros(4, dtype=torch.float64, device=device)
    for gradient in gradients:
        for chunk in gradient.split(1_048_576):
            chunk = chunk.to(device, torch.float32)
            bins += torch.bincount(torch.bucketize(chunk, edges[1:-1]), minlength=64)
            moments[0] += chunk.numel()
            moments[1] += chunk.sum(dtype=torch.float64)
            moments[2] += chunk.double().square().sum()
            moments[3] += chunk.eq(0).sum()
    count, total, squares, zeros = reduce(moments, reduction='sum').tolist()
    bounds = torch.stack((-limits[:, 0].min(), limits[:, 1].max()))
    if dist.is_initialized():
        dist.all_reduce(bounds, op=dist.ReduceOp.MAX)
    return {'counts': reduce(bins, reduction='sum').tolist(), 'edges': edges.cpu().tolist(),
            'mean': total / count, 'std': math.sqrt(max(0., squares/count-(total/count)**2)),
            'min': -bounds[0].item(), 'max': bounds[1].item(), 'zeros': int(zeros), 'count': int(count)}


class MetricWriter:
    """Rank zero sends structured metrics separately from the distributed console."""
    def __init__(self, path):
        self.stream = open(path, 'w', encoding='utf-8')

    def log(self, metrics, step, confusion=None):
        print(json.dumps(dict(metrics=metrics, step=step, confusion=confusion)), file=self.stream, flush=True)

    def record_adapter(self, rank):
        print(json.dumps(dict(rank=rank)), file=self.stream, flush=True)

    def close(self):
        self.stream.close()


def worker_reporter(cfg):
    if cfg.ablation and 'NUOSU_ABLATION_METRICS' in os.environ:
        return closing(MetricWriter(os.environ['NUOSU_ABLATION_METRICS']))
    return ExperimentReporter(cfg)


def report_selected_result(reporter, result, step):
    reporter.log(result['scores'], step, result['confusion'])


class ExperimentReporter:
    def __init__(self, cfg):
        import swanlab
        self.sdk = swanlab
        self.charts = cfg.monitoring.charts
        self.ablation = cfg.ablation
        name = cfg.monitoring.experiment_name
        options = {}
        config = {'stage': cfg.stage, 'initial_adapter': cfg.model.adapter_name_or_path}
        if cfg.ablation:
            from uuid import uuid4
            path = Path(cfg.training.output_dir) / 'swanlab-id'
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text(uuid4().hex[:16])
            options = dict(id=path.read_text(), resume='allow', group=Path(cfg.vocab.base_model).name)
            config.update(ablation=cfg.ablation, model=cfg.vocab.base_model, finetuning_type=cfg.finetuning_type,
                          algorithm=cfg.vocab.algorithm, added_tokens=cfg.vocab.added_tokens,
                          dataset=Path(cfg.data.train_file).name, seed=cfg.data.seed, enable_thinking=False,
                          evaluation=vars(cfg.evaluation))
            if cfg.stage != 'eval':
                config['optimizer'] = vars(cfg.optimizer)
                config['training'] = {k: v for k, v in vars(cfg.training).items()
                                      if not cfg.fixed_sft or k != 'max_tokens_per_batch'}
            if cfg.finetuning_type == 'lora':
                config['lora'] = vars(cfg.lora)
        probe = not cfg.ablation
        swanlab.init(project=cfg.monitoring.project, workspace=cfg.monitoring.workspace,
            name=name, mode=cfg.monitoring.mode,
            **options,
            log_dir=str(Path(cfg.training.output_dir) / 'swanlab'),
            config=config,
            settings=swanlab.Settings(interactive=False,
                core=swanlab.Settings.Core(skip_store=False, record_interval=.5),
                # The launcher forwards filtered lines on stderr. SDK banners use stdout.
                terminal=swanlab.Settings.Terminal(proxy_type='stderr' if cfg.ablation else 'all'),
                probe=swanlab.Settings.Probe(
                    hardware=probe, runtime=probe, requirements=probe, git=probe, swanlab=probe, monitor=probe)))
        if not cfg.ablation:
            print(f'SwanLab {name}', flush=True)

    def record_adapter(self, rank):
        self.sdk.config.update({'lora_rank': rank})
        if not self.ablation:
            print(f'Training with LoRA rank {rank}', flush=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, traceback):
        if error is None:
            self.sdk.finish()
        elif isinstance(error, KeyboardInterrupt):
            self.sdk.finish(state='aborted')
        else:
            self.sdk.finish(state='crashed', error=str(error))

    def log(self, metrics, step, confusion=None):
        keys = metrics if self.charts is None else self.charts
        allowed = ABLATION_TRAIN_KEYS if self.ablation else ALLOWED_KEYS
        values = {key: metrics[key] for key in keys if key in metrics and key in allowed}
        if self.ablation:
            values.update((k, v) for k, v in metrics.items()
                          if k in RULE_KEYS or k.startswith(('test/chrF', 'test/BLEU', 'train/semantic_'))
                          or k == 'train/total_loss')
            if 'test/repetition_stopped' in metrics:
                values.update({k: metrics[k] for k in ('test/repetition_stopped', 'test/truncated')})
        if confusion:
            for task, chart in confusion_charts(confusion):
                values[f'test/{task}'] = self.sdk.ECharts(chart)
        if not values:
            return
        if 'train/gradient_distribution' in values:
            distribution = values['train/gradient_distribution']
            from pyecharts import options as opts
            chart = self.sdk.echarts.Bar()
            chart.add_xaxis([f'{a:.2e}..{b:.2e}' for a,b in zip(distribution['edges'], distribution['edges'][1:])])
            chart.add_yaxis('gradient elements', distribution['counts'], label_opts=opts.LabelOpts(is_show=False))
            chart.set_global_opts(title_opts=opts.TitleOpts(title='Gradient distribution',
                subtitle=' '.join(f'{key}={distribution[key]:.5g}' for key in ('mean','std','min','max','zeros','count'))),
                datazoom_opts=[opts.DataZoomOpts()])
            values['train/gradient_distribution'] = chart
        self.sdk.log(values, step=step)
