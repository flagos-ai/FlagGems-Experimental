import hashlib
import importlib.util
import json
import linecache
import os
from pathlib import Path
import sys
import tempfile
import tokenize


def digest(data):
    if isinstance(data, Path):
        result = hashlib.sha256()
        with data.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                result.update(chunk)
        return result.hexdigest()
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def implementation_sha256():
    """Identify the Case API, measurement worker and decision code in this installation."""
    package = Path(__file__).parent
    return {
        filename: digest(package / filename)
        for filename in ("__init__.py", "common.py", "worker.py", "session.py", "control.py")
    }


def write(path, data):
    """Publish only complete files, including a selection made after confirmation."""
    if not isinstance(data, bytes):
        data = data.encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def save(path, value):
    write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_text())


def module_at(path, origin=None, *, source_location=False):
    path = Path(path).resolve()
    location = Path(origin).resolve() if source_location else path
    source_dir = Path(origin or path).absolute().parent
    package_root = source_dir
    package = []
    while (package_root / "__init__.py").is_file():
        package.insert(0, package_root.name)
        package_root = package_root.parent
    name = ".".join([*package, "_ttir_input_" + digest(str(location))[:16]])
    spec = importlib.util.spec_from_file_location(name, location)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    search = [str(source_dir), str(package_root)]
    sys.path[:0] = search
    try:
        if source_location:
            # Triton uses inspect to read the kernel source. Keep the original
            # debug locations while serving the same frozen text to inspect and exec.
            with tokenize.open(path) as f:
                source = f.read()
            linecache.cache[str(location)] = (
                len(source), None, source.splitlines(keepends=True), str(location)
            )
            exec(compile(source, str(location), "exec", dont_inherit=True), module.__dict__)
        else:
            spec.loader.exec_module(module)
    finally:
        for item in search:
            sys.path.remove(item)
    return module
