"""Bundled calibration for the current production mode-choice model."""

from hashlib import sha256
from pathlib import Path
from shutil import copyfile

_PARAMETER_FILES = ("default_params.yml", "default_cost_params.yml")


def configure(context):
    pass


def execute(context):

    # Copy the bundled calibration into this stage's own cache.

    source = Path(__file__).parent
    destination = Path(context.path())
    paths = tuple(str(destination / name) for name in _PARAMETER_FILES)
    for name, path in zip(_PARAMETER_FILES, paths):
        copyfile(source / name, path)

    # Return the mode and cost parameter files.

    return paths


def validate(context):
    """Rebuild downstream parameters when either bundled snapshot changes."""
    return [sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in _PARAMETER_FILES]
