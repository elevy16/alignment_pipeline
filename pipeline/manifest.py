"""Provenance: every step writes a manifest.json next to its outputs.

The manifest records what produced a file, so a result found on disk months from
now can be traced back to the exact input, parameters and code version. It is
the answer to "which cutoff was this run at again?".
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return f"sha256:{h.hexdigest()}"


def write_manifest(outdir, step, inputs, parameters, results, outputs, version):
    """Write ``outdir/manifest.json`` describing one step of the pipeline."""
    payload = {
        "tool": "alignment_pipeline",
        "version": version,
        "step": step,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "inputs": [
            {"path": str(p), "name": p.name, "bytes": p.stat().st_size, "checksum": sha256(p)}
            for p in inputs
        ],
        "parameters": parameters,
        "results": results,
        "outputs": sorted(outputs),
    }
    path = outdir / "manifest.json"
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    return path
