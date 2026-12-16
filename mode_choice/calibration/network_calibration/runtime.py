"""Compile the parallel exact-tour expectation kernel in a Synpp stage cache."""
from pathlib import Path
import hashlib
import shutil
import subprocess

from scripts.monitoring import monitored
from mode_choice.defaults import Defaults


def configure(context):
    context.config('mode_choice_network_cxx', Defaults.mode_choice_network_cxx)
    context.config('threads', volatile=True)


@monitored
def execute(context):

    # Build a portable C ABI library without Python, NumPy or JAX headers.

    target = Path(context.path())/'tour_moments.so'
    with (Path(context.path())/'build.log').open('w') as log:
        build(target,context.config('mode_choice_network_cxx'),log)

    # Return the library path; numerical worker counts come from threads.

    return str(target.resolve())


def build(target, compiler=Defaults.mode_choice_network_cxx, log=None):
    executable = shutil.which(compiler)
    if executable is None:
        raise FileNotFoundError(f'C++ compiler not found: {compiler}')
    subprocess.run([executable,'-O3','-std=c++17','-fPIC','-shared','-fopenmp',
                    str(Path(__file__).parent/'cpp/expectations.cpp'),'-o',str(target)],
                   check=True,stdout=log,stderr=log)
    return Path(target)


def validate(context):
    return hashlib.sha256((Path(__file__).parent/'cpp/expectations.cpp').read_bytes()
                          +Path(__file__).read_bytes()).hexdigest()
