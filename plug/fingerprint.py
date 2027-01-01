"""Tell two models apart without reading them completely.

This has its own file because loader.py needs PyTorch, which takes seconds to
import. The page in the browser should not wait for that.
"""

import hashlib
import json
from pathlib import Path


def fingerprint(path):
    """A short text that is the same for the same model, and different for any other.

    Two models can have exactly the same shape. A worker with the wrong one
    would answer without an error, only with wrong words. Reading every byte
    would take long, so we look at 64 small pieces of each file.
    """
    seen = hashlib.sha256()
    config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    seen.update(json.dumps(config, sort_keys=True).encode("utf-8"))
    files = sorted(Path(path).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no model in {Path(path).resolve()} (the .safetensors files are missing)")
    for file in files:
        size = file.stat().st_size
        seen.update(str(size).encode())
        with open(file, "rb") as data:
            for piece in range(64):
                data.seek(size * piece // 64)
                seen.update(data.read(1024))
    return seen.hexdigest()[:16]
