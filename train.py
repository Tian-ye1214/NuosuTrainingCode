"""python train.py --config config.sft.json"""
import argparse
import os
import sys

from qwen_lora.config import load_config
from qwen_lora.runtime import torchrun_command


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.sft.json')
    parser.add_argument('--resume-from-checkpoint', help='The experiment directory containing global_step/ and trainer_state.json')
    return parser.parse_args()


def train(args):
    cfg = load_config(args.config)
    os.environ.setdefault('TRITON_HIP_LLD_PATH', '/opt/dtk/llvm/bin/ld.lld')
    os.environ.setdefault('HSA_FORCE_FINE_GRAIN_PCIE', '1')
    os.environ.setdefault('TRITON_CACHE_AUTOTUNING', '1')
    if cfg.monitoring.progress_only:
        from rl.console import configure_logging
        configure_logging()
    if 'LOCAL_RANK' in os.environ:
        from rl.kernel_cache import install_shared_kernel_cache
        install_shared_kernel_cache()
        from qwen_lora.training import run_training
        run_training(cfg, args.resume_from_checkpoint)
        return
    command = torchrun_command(__file__, *sys.argv[1:])
    if cfg.monitoring.progress_only:
        from tqdm import tqdm
        os.environ['NUOSU_PROGRESS_LOG'] = f'/proc/{os.getpid()}/fd/2'
        tqdm(desc='初始化', bar_format='{desc} [{elapsed}]').close()
    from rl.memory_gate import launch
    return launch(command, os.environ.copy())


if __name__ == '__main__':
    options = parse_options()
    sys.exit(train(options))
