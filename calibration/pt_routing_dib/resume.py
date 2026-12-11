"""Resume an interrupted stage directly, before Synpp deletes its partial cache."""
import argparse
import json
from pathlib import Path

from calibration.pt_routing_dib.calibrate import execute
from calibration.pt_routing_dib.settings import PREFIX


class ResumeContext:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.saved = self.manifest["resume_context"]

    def path(self, name=None):
        if name == "matsim.runtime.eqasim":
            return str(Path(self.manifest["runtime"]["jar"]).parent)
        if name is not None:
            raise KeyError(name)
        return str(self.root)

    def stage(self, name):
        return {"matsim.runtime.eqasim": self.manifest["runtime"]["jar"],
                "matsim.runtime.java": self.saved["java"],
                "pt_routing_dib_config": self.saved["pt_config"],
                "calibration.pt_routing_dib.prepare_input_data": self.saved["inputs"]}[name]

    def config(self, name):
        if name == "pt_routing_dib_config_path":
            return self.saved.get(name, "")
        if name.startswith(PREFIX):
            return self.manifest["settings"][name.removeprefix(PREFIX)]
        return self.saved[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_directory", type=Path)
    args = parser.parse_args()
    result = execute(ResumeContext(args.cache_directory))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
