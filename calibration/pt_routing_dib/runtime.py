"""Persistent workers built locally against the configured production runtime."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import pandas as pd

from matsim.config import tools
from matsim.runtime.java import get_memories

MAIN = "org.eqasim.switzerland.ch_cmdp.rustRouting.PtCalibrationWorker"
ROOT = Path(__file__).parent


def routing_config(context):
    supplied = context.config("pt_routing_dib_config_path")
    return str(Path(supplied).expanduser().resolve()) if supplied else context.stage("pt_routing_dib_config")


def input_identity(config_path):
    """Identify external config and its routing inputs without touching their caches."""
    path = Path(config_path).expanduser().resolve()
    digest = hashlib.sha256(path.read_bytes())
    from urllib.parse import urlparse, unquote
    tree = tools.read_config(path)
    for module, names in {"network": ("inputNetworkFile",), "transit": ("transitScheduleFile", "vehiclesFile")}.items():
        for parameter in tree.findall(f"module[@name='{module}']/param"):
            value = parameter.get("value", "")
            if parameter.get("name") in names and value not in ("", "null"):
                parsed = urlparse(value)
                if parsed.scheme not in ("", "file"):
                    raise ValueError("Calibration routing inputs must be local files")
                source = Path(unquote(parsed.path)) if parsed.scheme else path.parent / value
                stat = source.stat()
                digest.update(f"{source.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def binary(name):
    value = shutil.which(name)
    if value is None:
        raise FileNotFoundError(f"Required tool {name!r} is unavailable; load the corresponding JDK/Rust module")
    return value


def rust_source(settings, config_path):
    if settings.backend != "rust":
        return None
    tree = tools.read_config(config_path) if config_path else None
    params = {p.get("name"): p.get("value") for p in tree.findall("module[@name='swissRustRouting']/param")} if tree is not None else {}
    explicit = settings.rust_source_path or params.get("sourceDirectory", "")
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = (Path(config_path).parent if config_path else Path.cwd()) / path
    else:
        import platform
        machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())
        platform_id = platform.system().lower() + "-" + machine
        installation = Path(params.get("installationDirectory") or Path.home() / ".eqasim" / "rust-router").expanduser()
        if not installation.is_absolute():
            installation = (Path(config_path).parent if config_path else Path.cwd()) / installation
        path = installation / params.get("version", "v0.3.0") / platform_id / "source"
    path = path.resolve()
    if not (path / "java/matsim/native/snapshot.rs").is_file() or not (path / "Cargo.toml").is_file():
        raise FileNotFoundError(f"Rust source checkout not found at {path}; set pt_routing_dib_rust_source_path or select backend=java")
    return path


def code_identity(source=None):
    digest = hashlib.sha256()
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and path.suffix in (".py", ".java", ".rs"):
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(path.read_bytes())
    if source:
        # The adapter reads external code directly. A branch name/mtime alone is
        # insufficient, especially for uncommitted fixes in the Rust checkout.
        for path in sorted(source.rglob("*.rs")):
            if "target" not in path.relative_to(source).parts:
                digest.update(str(path.relative_to(source)).encode())
                digest.update(path.read_bytes())
        for name in ("Cargo.toml", "Cargo.lock"):
            digest.update((source / name).read_bytes())
    return digest.hexdigest()


class PersistentRouter:
    def __init__(self, context, reference, settings):
        self.root = Path(context.path()).resolve()
        self.settings = settings
        self.process = None
        self.log = None
        self.context = context
        self.reference = reference

    def __enter__(self):
        started = time.perf_counter()
        try:
            self.start()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        self.startup_seconds = time.perf_counter() - started
        return self

    def start(self):
        context, settings, root = self.context, self.settings, self.root
        threads = context.config("threads")
        allocation = int(os.environ.get("SLURM_CPUS_PER_TASK", threads))
        if isinstance(threads, bool) or not isinstance(threads, int) or not 0 < threads <= allocation:
            raise ValueError("Routing threads must be positive and fit SLURM_CPUS_PER_TASK")
        runtime = context.stage("matsim.runtime.java")
        java = binary(runtime["binary"])
        javac = shutil.which(settings.javac_binary)
        if not javac and settings.javac_binary == "javac":
            javac = str(Path(java).resolve().with_name("javac"))
        javac = binary(javac or settings.javac_binary)
        jar = (Path(context.path("matsim.runtime.eqasim")) / context.stage("matsim.runtime.eqasim")).resolve()
        config = root / "routing_config.xml"
        tools.copy_config(routing_config(context), config, input_paths={
            "network": ("inputNetworkFile",), "transit": ("transitScheduleFile", "vehiclesFile")})
        # Java's readers consume filenames rather than file: URLs. All inputs are
        # local and read-only; the configuration copy belongs to this stage.
        from urllib.parse import urlparse, unquote
        tree = tools.read_config(config)
        for p in tree.findall("module/param"):
            if p.get("value", "").startswith("file:"):
                p.set("value", unquote(urlparse(p.get("value")).path))
        tools.write_config(tree, config)
        requests = self.reference[["request_index", "origin_x", "origin_y", "destination_x", "destination_y", "departure_time"]]
        (root / "requests.json").write_text(requests.to_json(orient="records"))
        (root / "cost_floor.json").write_text(json.dumps({name: bound[0] for name, bound in settings.bounds.items()}))
        classes = root / "classes"
        classes.mkdir(exist_ok=True)
        self.log = (root / "worker.log").open("a", buffering=1)
        subprocess.run([javac, "-cp", str(jar), "-d", str(classes), str(ROOT / "java/PtCalibrationWorker.java")],
                       check=True, stdout=self.log, stderr=self.log, timeout=settings.startup_timeout)
        xmx, xms = get_memories(context, runtime, context.config("java_memory"))
        command = [java, "-Xmx" + xmx, "-Xms" + xms, "-XX:ActiveProcessorCount=" + str(threads),
                   "-Dmatsim.useLocalDtds=true", "-Djava.awt.headless=true",
                   "-cp", os.pathsep.join([str(classes), str(jar)]), MAIN, str(config), str(root)]
        self.provenance = dict(backend=settings.backend, jar=str(jar), jar_size=jar.stat().st_size,
                               jar_mtime_ns=jar.stat().st_mtime_ns, exact_search=True,
                               threads=context.config("threads"), java=java, javac=javac)
        source = rust_source(settings, config)
        self.provenance["code_identity"] = code_identity(source)
        if source:
            self.provenance["rust_source"] = str(source)
            revision = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
            if revision.returncode == 0:
                self.provenance["rust_revision"] = revision.stdout.strip()
            subprocess.run(command + ["export", str(context.config("threads"))], check=True,
                           stdout=self.log, stderr=self.log, timeout=settings.startup_timeout)
            worker = build_rust(source, root, settings, self.log)
            self.provenance["rust_toolchain"] = json.loads((root / "toolchain.json").read_text())
            command = [str(worker), str(root), str(context.config("threads"))]
        else:
            command += ["java", str(context.config("threads"))]
        ready = root / "ready.json"
        ready.unlink(missing_ok=True)
        environment = os.environ.copy()
        if source:
            # Native workspaces recycle buffers; keep libc from retaining a large
            # independent arena for every routing thread after those buffers drop.
            environment.setdefault('MALLOC_ARENA_MAX', '2')
            environment.setdefault('MALLOC_TRIM_THRESHOLD_', '131072')
        self.process = subprocess.Popen(command, cwd=root, stdin=subprocess.PIPE, text=True,
                                        stdout=self.log, stderr=self.log, env=environment)
        self.wait(ready, settings.startup_timeout)
        self.provenance["worker_startup"] = json.loads(ready.read_text())

    def wait(self, path, timeout):
        started = time.monotonic()
        while not path.exists():
            if self.process.poll() is not None:
                raise RuntimeError(f"PT worker exited with {self.process.returncode}; see {self.root / 'worker.log'}")
            if time.monotonic() - started > timeout:
                raise TimeoutError(f"PT worker timed out; see {self.root / 'worker.log'}")
            time.sleep(.1)

    def evaluate(self, parameters, evaluation):
        output = self.root / f"response_{evaluation}.json"
        output.unlink(missing_ok=True)
        self.process.stdin.write(json.dumps(dict(parameters=parameters, output=str(output)), allow_nan=False) + "\n")
        self.process.stdin.flush()
        self.wait(output, self.settings.evaluation_timeout)
        result = json.loads(output.read_text())
        output.unlink()
        if "error" in result:
            raise RuntimeError("PT routing failed: " + result["error"])
        self.last_diagnostics = result.get("diagnostics", {})
        return pd.DataFrame(result["results"])

    def __exit__(self, *unused):
        if self.process is not None:
            if self.process.stdin:
                try:
                    self.process.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        if self.log is not None:
            self.log.close()


def build_rust(source, root, settings, log):
    project = root / "rust_worker"
    (project / "src").mkdir(parents=True, exist_ok=True)
    (project / "Cargo.toml").write_text(
        '[package]\nname="pt-routing-dib-worker"\nversion="0.1.0"\nedition="2024"\n'
        '[dependencies]\nmultimodal-matsim-router={path=' + json.dumps(str(source)) + '}\n'
        'anyhow="1"\nrayon="1"\nserde={version="1",features=["derive"]}\nserde_json="1"\n'
        '[profile.release]\nlto="thin"\ncodegen-units=1\n')
    module = '#[path=' + json.dumps(str(source / "java/matsim/native/snapshot.rs")) + ']\nmod snapshot;\n'
    shared = "with_costs_using_lower_bounds" in (source / "src/cost.rs").read_text()
    (project / "build.rs").write_text(
        'fn main() { println!("cargo::rustc-check-cfg=cfg(workspace_memory)"); '
        + ('println!("cargo::rustc-cfg=workspace_memory"); ' if 'pub fn memory_usage' in (source / 'src/weighted.rs').read_text() else '')
        + 'println!("cargo::rustc-check-cfg=cfg(shared_cost_bounds)"); '
        + ('println!("cargo::rustc-cfg=shared_cost_bounds"); ' if shared else '')
        + 'std::fs::write(std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("snapshot_module.rs"), '
        + json.dumps(module) + ').unwrap(); }\n')
    if not (project / "Cargo.lock").exists():
        shutil.copyfile(source / "Cargo.lock", project / "Cargo.lock")
    shutil.copyfile(ROOT / "rust/main.rs", project / "src/main.rs")
    cargo, version = cargo_toolchain(settings.cargo_binary)
    (root / "toolchain.json").write_text(json.dumps(dict(cargo=cargo, version=version)))
    command = [cargo, "build", "--release", "--offline", "--jobs", str(min(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")), 12)),
               "--manifest-path", str(project / "Cargo.toml")]
    # Use this Cargo's sibling rustc when a configured toolchain is not on PATH.
    environment = os.environ.copy()
    sibling = str(Path(command[0]).resolve().parent)
    environment["PATH"] = sibling + os.pathsep + environment.get("PATH", "")
    subprocess.run(command, check=True, stdout=log, stderr=log, env=environment, timeout=settings.startup_timeout)
    return project / "target/release/pt-routing-dib-worker"


def cargo_toolchain(configured):
    """Reuse a current installed toolchain when the launch module is too old."""
    candidates = [shutil.which(configured)]
    if configured == "cargo":
        candidates += [str(path) for path in sorted((Path.home() / ".local/share/eqasim/toolchains").glob("rust-*/bin/cargo"), reverse=True)]
    for candidate in candidates:
        if candidate:
            result = subprocess.run([candidate, "--version"], capture_output=True, text=True, timeout=30)
            match = re.search(r"cargo (\d+)\.(\d+)", result.stdout)
            if result.returncode == 0 and match and tuple(map(int, match.groups())) >= (1, 90):
                return candidate, result.stdout.strip()
    raise RuntimeError("RustRouter calibration requires Cargo/Rust 1.90 or newer. Set pt_routing_dib_cargo_binary to a suitable installed toolchain.")
