"""Share HCU Triton binaries across DAPO workers and launches."""
import fcntl
import os
from contextlib import suppress
from functools import lru_cache, wraps
from pathlib import Path
from tempfile import NamedTemporaryFile

import triton
from triton.runtime.autotuner import Autotuner
from triton.runtime.cache import FileCacheManager
from triton.runtime.jit import JITFunction


class DAPOFileCache(FileCacheManager):
    def _local_launcher(self, filename):
        root = os.environ.get('NUOSU_TRITON_LAUNCHER_CACHE')
        if root and filename.endswith('.so'):
            return Path(root) / self.key / filename

    def get_file(self, filename):
        launcher = self._local_launcher(filename)
        if launcher is None:
            return super().get_file(filename)
        if launcher.is_file():
            return str(launcher)
        shared = super().get_file(filename)
        if shared is not None:
            with suppress(OSError):
                return self.put(Path(shared).read_bytes(), filename)

    def put(self, data, filename, binary=True):
        path = self._local_launcher(filename) or Path(self.cache_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        binary = isinstance(data, bytes)
        with NamedTemporaryFile(mode='wb' if binary else 'w',
                                dir=path.parent, delete=False) as tmp:
            tmp.write(data if binary else str(data))
        os.replace(tmp.name, path)
        return str(path)


def dynamic_kernel_args(kernel, *names):
    while not isinstance(kernel, JITFunction):
        kernel = kernel.fn
    for param in kernel.params:
        if param.name in names:
            param.do_not_specialize = True


@lru_cache(maxsize=1)
def install_shared_kernel_cache():
    if triton.knobs.cache.manager_class is None:
        triton.knobs.cache.manager_class = DAPOFileCache
    locks = Path(triton.knobs.cache.dir) / 'compile-locks'
    locks.mkdir(parents=True, exist_ok=True)
    native = triton.compiler.compile
    check_disk_cache = Autotuner.check_disk_cache

    @wraps(native)
    def compile_once(src, *args, **kwargs):
        # The compiler rechecks its full target/options key while holding the lock.
        key = src.hash() if isinstance(src, triton.compiler.ASTSource) else 'ir'
        with (locks / key).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return native(src, *args, **kwargs)

    @wraps(check_disk_cache)
    def tune_once(tuner, key, configs, benchmark):
        with (locks / f'autotune-{tuner.base_fn.__name__}').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return check_disk_cache(tuner, key, configs, benchmark)

    triton.compiler.compile = triton.compile = compile_once
    Autotuner.check_disk_cache = tune_once
