"""Export shared mode-share outputs into portable analysis reports."""

from pathlib import Path
from shutil import copytree


def export_mode_shares(result, destination):
    """Copy outputs and translate paths without changing the producing stage."""
    source = Path(result["directory"])
    destination = Path(destination)
    if source.resolve() != destination.resolve():
        copytree(source, destination, dirs_exist_ok=True)
    return {
        **result,
        "directory": str(destination),
        "report": str(destination / Path(result["report"]).relative_to(source)),
        "figures": [str(destination / Path(path).relative_to(source))
                    for path in result["figures"]],
    }
