from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from math import ceil

import torch
from torch.distributed.collective_utils import broadcast
from vllm.distributed.parallel_state import get_world_group
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.executor.uniproc_executor import ExecutorWithExternalLauncher


class PipelineResult(Future):
    """Collect sampled output in FIFO order after later stages have been submitted."""

    def __init__(self, output):
        super().__init__()
        self.output = output

    def result(self, timeout=None):
        if not self.done():
            group = get_world_group().cpu_group
            last_rank = group.size() - 1
            if group.rank() != last_rank:
                self.output.result(timeout)
            output = broadcast(lambda: self.output.result(timeout), rank=last_rank, pg=group)
            self.set_result(output)
        return super().result(timeout)


class PipelineExecutor(ExecutorWithExternalLauncher):
    supports_pp = True

    def _init_executor(self):
        super()._init_executor()
        # A stage can prepare the next batch before its previous GPU work finishes.
        self.driver_worker.worker.model_runner.prepare_inputs_event = torch.Event()
        self.worker_queue = ThreadPoolExecutor(max_workers=1, initializer=torch.cuda.set_device,
                                               initargs=(torch.cuda.current_device(),))

    @property
    def max_concurrent_batches(self):
        return self.parallel_config.pipeline_parallel_size

    def execute_model(self, scheduler_output, non_block=False):
        execute = super().execute_model
        if not non_block:
            return execute(scheduler_output)
        self.execution = self.worker_queue.submit(execute, scheduler_output)
        if scheduler_output.total_num_scheduled_tokens:
            return self.execution
        return PipelineResult(self.execution)

    def sample_tokens(self, grammar_output, non_block=False):
        sample = super().sample_tokens
        if not non_block:
            return sample(grammar_output)
        execution = self.execution

        def sample_after_forward():
            execution.result()
            return sample(grammar_output)

        return PipelineResult(self.worker_queue.submit(sample_after_forward))

    def shutdown(self):
        self.worker_queue.shutdown()
        super().shutdown()


class PipelineScheduler(Scheduler):
    def schedule(self):
        # Keep separate decode batches ready while earlier tokens are in flight.
        # Long prefills still use the full token budget.
        if (not self.running
                or ((self.waiting or self.skipped_waiting) and len(self.running) < self.max_num_running_reqs)
                or any(request.num_computed_tokens < request.num_prompt_tokens for request in self.running)):
            return super().schedule()
        width = ceil(len(self.running) / self.parallel_config.pipeline_parallel_size)
        with ExitStack() as restore:
            restore.callback(setattr, self, 'max_num_scheduled_tokens', self.max_num_scheduled_tokens)
            self.max_num_scheduled_tokens = min(self.max_num_scheduled_tokens, width)
            return super().schedule()
