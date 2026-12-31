import logging
import os
import random
import re
import sys
from contextlib import ExitStack


def configure_logging():
    os.environ.update(NCCL_DEBUG='WARN', TORCH_CPP_LOG_LEVEL='WARNING', GLOG_minloglevel='1',
                      LOGLEVEL='WARNING', VLLM_LOGGING_LEVEL='WARNING', TRANSFORMERS_VERBOSITY='warning')
    logging.disable(logging.INFO)


def format_dialogue(prompt, completion):
    lines = []
    for entry, role in ((prompt, 'user'), (completion, 'assistant')):
        messages = [{'role': role, 'content': entry}] if isinstance(entry, str) else entry
        for message in messages:
            speaker = message['role']
            if speaker not in ('user', 'assistant'):
                continue
            content = message.get('content') or ''
            if isinstance(content, list):
                content = ''.join('[图片]' if part['type'] == 'image' else part['text']
                                  for part in content if part['type'] in ('image', 'text'))
            reasoning = message.get('reasoning_content') or message.get('thinking')
            if speaker == 'assistant' and reasoning:
                content = f'<think>\n{reasoning}\n</think>\n{content}'
            lines.append(f'{speaker}: {content}')
    return '\n'.join(lines)


def write_dialogue(prompt, completion):
    from tqdm import tqdm

    tqdm.write(format_dialogue(prompt, completion), file=sys.stderr)


def print_dialogue_samples(prompts, completions, rewards, advantages, step, num_samples=None, extra=None):
    indices = range(len(prompts))
    if num_samples is not None and num_samples < len(indices):
        indices = random.sample(indices, max(0, num_samples))
    for index in indices:
        write_dialogue(prompts[index], completions[index])


def compact_reward_warning(stack: ExitStack, prompt, completion):
    # TRL includes the entire training row in this warning. Use the original messages for display.
    def show_dialogue(record):
        prefix, marker, _ = record.getMessage().partition('All reward functions returned None for the following kwargs:')
        if marker:
            record.msg = f'{prefix}All reward functions returned None.\n{format_dialogue(prompt, completion)}'
            record.args = ()
        return True

    logger = logging.getLogger('trl.trainer.grpo_trainer')
    logger.addFilter(show_dialogue)
    stack.callback(logger.removeFilter, show_dialogue)


_BAR = re.compile(r'^(?P<label>[^|]*?)\s*\d+(?:\.\d+)?%\|[^|]*\|\s*(?P<done>\d+)/(?P<total>\d+)\s*\[[^\]]*\]')
_RECORD_END = re.compile(rb'(\r\n|[\r\n]|\x1b\[A)')
_WARNING_PREFIX = re.compile(
    r'^(?:\S+:\d+:\d+ \[\d+\] \S+ NCCL WARN |WARNING \d+-\d+ [\d:]+ \[[^\]]+\] '
    r'|[^\n]+?\.py:\d+: UserWarning: |WARNING:(?:aiter|liger_kernel.backends.registry|vllm_hcu[^:]*):'
    r'|\[aiter\] |\[transformers\] )')
_STARTUP_MESSAGES = (
    'No IB NIC found,', 'NUMA auto balancing enabled ', 'Missing "iommu=pt" from kernel command line',
    'dlvsym failed on hsa_ext_get_xhcl_link_count', 'Unable to obtain the pciPath[',
    'TRL currently supports vLLM versions ', "You are using 'rollout_func',",
    'Model architecture ', 'The global random seed is set to ', 'Inductor compilation was disabled by user settings,',
    'WARNING: NUMA balancing is enabled', 'Backend impl ', "We are using PCIe's custom allreduce.",
    'The tokenizer has new PAD/BOS/EOS tokens', '`Qwen2VLImageProcessorFast` is deprecated.',
    'The `use_fast` parameter is deprecated',
)
_TRITON_TEMP = re.compile(r'^\[rank\d+\]:W[^\n]*triton_bundler\.py:\d+\] \[\d+/\d+\] '
                          r'Directory (.+)/tmp\.[\da-f-]{36} is not empty - skipping!$')


def startup_warning_key(line):
    prefix = _WARNING_PREFIX.match(line)
    if prefix:
        message = line[prefix.end():].rstrip()
        if message.startswith(_STARTUP_MESSAGES) or (
                'aiter' in prefix[0] and ' config not found at ' in message):
            return message
    temp = _TRITON_TEMP.match(line)
    if temp:
        return ('triton_cache', temp[1])
    if line.startswith('Current Python version ') and 'below the recommended' in line:
        return line
    return None


def _log_lines(stream):
    pending = b''
    redraw = False
    for chunk in iter(lambda: stream.read1(65536), b''):
        fields = _RECORD_END.split(pending + chunk)
        for record, end in zip(fields[::2], fields[1::2]):
            if record or end.endswith(b'\n'):
                yield redraw, record.decode('utf-8', errors='replace')
            redraw = end == b'\r'
        pending = fields[-1]
        # A top-level tqdm refresh has no trailing newline. Show it while the worker is still busy.
        if redraw and pending.endswith(b']') and b'%|' in pending:
            line = pending.decode('utf-8', errors='replace')
            if _BAR.fullmatch(line):
                yield True, line
                pending = b''
                redraw = False
    if pending:
        yield redraw, pending.decode('utf-8', errors='replace')


def compact_log(stream, output):
    seen, progress = set(), {}
    blanks = 0
    rccl_banner = python_warning = False
    for redraw, line in _log_lines(stream):
        if not line.strip():
            blanks += 1
            continue
        bar = _BAR.match(line) if redraw else None
        if bar:
            label = bar['label'].strip()
            done, total = int(bar['done']), int(bar['total'])
            stage = (label, total)
            if progress.get(stage) != done:
                print(bar[0].strip(), file=output, flush=True)
                progress[stage] = done
            blanks = 0
            line = line[bar.end():]
            if not line.strip():
                continue

        if line.startswith('RCCL version :'):
            rccl_banner = True
            blanks = 0
            continue
        if rccl_banner and re.match(r'^(?:HIP version|ROCm version|Hostname|Librccl path)\s+: ', line):
            continue
        rccl_banner = False
        if python_warning and line.startswith('  ') and (
                'is_vllm_available(' in line or 'super().__init__(rollout_func=backend,' in line):
            python_warning = False
            continue
        key = startup_warning_key(line)
        python_warning = key is not None and ': UserWarning: ' in line
        if key is not None:
            blanks = 0
            if key in seen:
                continue
            seen.add(key)
        print('\n' * blanks + line, file=output, flush=True)
        blanks = 0


if __name__ == '__main__':
    compact_log(sys.stdin.buffer, sys.stdout)
