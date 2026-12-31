"""Whole-job host RAM limit for the local torchrun launcher."""

import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from pathlib import Path

from .console import compact_log

MAX_HOST_RAM = 700_000_000_000


def memory_scopes():
    members = {}
    for row in Path('/proc/self/cgroup').read_text().splitlines():
        _, controllers, path = row.split(':', 2)
        if not controllers or 'memory' in controllers.split(','):
            members[1 if controllers else 2] = Path(path)
    paths = []
    for row in Path('/proc/self/mountinfo').read_text().splitlines():
        location, filesystem = row.split(' - ', 1)
        fstype, _, options = filesystem.split()[:3]
        version = 2 if fstype == 'cgroup2' else 1
        if version not in members or (version == 1 and 'memory' not in options.split(',')):
            continue
        root, mount = (Path(field.replace(r'\040', ' ')) for field in location.split()[3:5])
        member = members[version]
        if not member.is_relative_to(root):
            continue
        path = mount / member.relative_to(root)
        limit, usage = ('memory.max', 'memory.current') if version == 2 else (
            'memory.limit_in_bytes', 'memory.usage_in_bytes')
        scopes = [(parent, limit, usage) for parent in (path, *path.parents)
                  if parent.is_relative_to(mount) and (parent / limit).is_file()]
        if len(scopes) > len(paths):
            paths = scopes
    return paths


def limit_bytes(path):
    value = path.read_text().strip()
    return sys.maxsize if value == 'max' else int(value)


def stop_processes(process, children):
    from psutil import NoSuchProcess
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    for child in children:
        with suppress(NoSuchProcess):
            child.kill()


def launch(command, env):
    from psutil import NoSuchProcess, Process

    scopes = memory_scopes()
    if not scopes:
        sys.exit('无法读取作业的 cgroup 主机内存用量。')
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    path, limit, usage = scopes[0]
    current = int((path / usage).read_text())
    room = min(available, MAX_HOST_RAM - current, *(
        limit_bytes(parent / filename) - int((parent / counter).read_text())
        for parent, filename, counter in scopes))
    if room <= 0:
        sys.exit('主机内存准入失败，作业已达到内存上限。')

    with ExitStack() as cleanup:
        process_args = {}
        controller = path / 'cgroup.subtree_control'
        delegated = not controller.is_file() or 'memory' in controller.read_text().split()
        if delegated and os.access(path, os.W_OK):
            group = path / f'nuosu-dapo-{os.getpid()}'
            group.mkdir()
            cleanup.callback(group.rmdir)
            cap = min(MAX_HOST_RAM, room)
            cap -= cap % os.sysconf('SC_PAGE_SIZE')
            (group / limit).write_text(str(cap))
            swap = group / ('memory.swap.max' if limit == 'memory.max' else 'memory.memsw.limit_in_bytes')
            if swap.is_file():
                swap.write_text('0' if limit == 'memory.max' else str(cap))
            if (group / 'memory.oom.group').is_file():
                (group / 'memory.oom.group').write_text('1')
            process_args['preexec_fn'] = lambda: (group / 'cgroup.procs').write_text(str(os.getpid()))
        measured = [(parent / counter, min(MAX_HOST_RAM, limit_bytes(parent / filename))
                     if parent == path and not process_args else limit_bytes(parent / filename))
                    for parent, filename, counter in scopes]
        if not sys.stderr.isatty():
            process_args.update(stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        with subprocess.Popen(command, env=env, start_new_session=True, **process_args) as process:
            root = Process(process.pid)
            children = set()
            writer = None
            if process.stdout is not None:
                pool = cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
                writer = pool.submit(compact_log, process.stdout, sys.stderr)

            def stop(*_):
                stop_processes(process, children)

            cleanup.callback(signal.signal, signal.SIGTERM, signal.signal(signal.SIGTERM, stop))
            cleanup.callback(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, stop))
            while process.poll() is None:
                with suppress(NoSuchProcess):
                    children.update(root.children(recursive=True))
                if any(int(counter.read_text()) >= cap for counter, cap in measured):
                    print('作业已达到主机内存上限，停止全部训练进程。', flush=True)
                    stop()
                    break
                time.sleep(0.2)
            code = process.wait()
            if code:
                stop()
            if writer is not None:
                writer.result()
            return code if code >= 0 else 128 - code
