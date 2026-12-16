"""Build a pinned RoutingKit and the standalone OpenMP assignment executable."""
from pathlib import Path
import hashlib
import shutil
import subprocess
from scripts.monitoring import monitored

from mode_choice.routing.native import settings
from mode_choice.defaults import Defaults

REPOSITORY = 'https://github.com/RoutingKit/RoutingKit.git'
COMMIT = '54d49bb0cdea56dde182357522e4e86a03c57852'


def configure(context):
    for name in ('mode_choice_native_source_path', 'mode_choice_native_cxx'):
        context.config(name, settings.DEFAULTS[name])
    context.config('threads', volatile=True)
    threads = context.config('threads')
    if isinstance(threads, bool) or not isinstance(threads, int) or not 0 < threads < 2**31:
        raise ValueError('Native routing threads must be a positive integer')


@monitored
def execute(context):

    # Resolve a private source tree; user-supplied checkouts remain read-only.

    directory = Path(context.path()).resolve()
    source = directory / 'RoutingKit'
    supplied = context.config('mode_choice_native_source_path')
    with (directory / 'build.log').open('w') as log:
        if not source.exists():
            if supplied:
                revision = subprocess.check_output(['git', '-C', supplied, 'rev-parse', 'HEAD'], text=True).strip()
                if revision != COMMIT:
                    raise ValueError(f'Native RoutingKit source must be pinned to {COMMIT}; got {revision}')
                shutil.copytree(supplied, source, ignore=shutil.ignore_patterns('.git', 'build', 'lib'))
            else:
                subprocess.run(['git', 'clone', REPOSITORY, str(source)], check=True, stdout=log, stderr=log)
                subprocess.run(['git', '-C', str(source), 'checkout', '--detach', COMMIT],
                               check=True, stdout=log, stderr=log)

        # Compile the library and adapter in this stage's cache.

        return str(build(source, directory / 'road_assignment', context.config('mode_choice_native_cxx'),
                         context.config('threads'), log))


def build(source, target, compiler=Defaults.mode_choice_native_cxx, threads=1, log=None):
    source, target = Path(source).resolve(), Path(target).resolve()
    executable = shutil.which(compiler)
    if executable is None:
        raise FileNotFoundError(f'C++ compiler not found: {compiler}')
    subprocess.run(['make', '-j', str(min(threads, 6)), 'CC=' + executable,
                    'CFLAGS=-Wall -DNDEBUG -std=c++17 -O3 -fPIC -Iinclude', 'lib/libroutingkit.a'],
                   cwd=source, check=True, stdout=log, stderr=log)
    subprocess.run([executable, '-std=c++17', '-O3', '-DNDEBUG', '-fopenmp',
                    '-I' + str(source / 'include'), str(Path(__file__).parent / 'cpp/main.cpp'),
                    str(source / 'lib/libroutingkit.a'), '-lz', '-lpthread', '-o', str(target)],
                   check=True, stdout=log, stderr=log)
    build_memory(source, target.with_suffix('.so'), compiler, log)
    return target


def build_memory(source, target, compiler=Defaults.mode_choice_native_cxx, log=None):
    """Link the persistent adapter against an existing read-only RoutingKit build."""
    source, target = Path(source).resolve(), Path(target).resolve()
    executable = shutil.which(compiler)
    if executable is None:
        raise FileNotFoundError(f'C++ compiler not found: {compiler}')
    subprocess.run([executable, '-std=c++17', '-O3', '-DNDEBUG', '-fopenmp', '-fPIC', '-shared',
                    '-I'+str(source/'include'), str(Path(__file__).parent/'cpp/memory.cpp'),
                    str(source/'lib/libroutingkit.a'), '-lz', '-lpthread', '-o', str(target)],
                   check=True, stdout=log, stderr=log)
    return target


def validate(context):
    sources = sorted((Path(__file__).parent / 'cpp').glob('*'))
    digest = hashlib.sha256()
    digest.update(Path(__file__).read_bytes())
    for path in sources:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return [COMMIT, digest.hexdigest()]
