"""Buat berkas emas di ``tests/golden/data/`` dari kode ``src/`` sebelum refactor.

Jalankan sekali dari root repo, sebelum mengubah ``src/``::

    python -m tests.golden.make_golden

Berkas yang sudah ada tidak ditimpa kecuali dengan ``--force``. Jangan pernah
menjalankan ulang skrip ini supaya uji emas lolos setelah kode diubah.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from collections.abc import Callable
from functools import partial

import cv2
import numpy as np
import scipy

from tests.golden import cases


def _save(name: str, build: Callable[[], cases.Outputs], force: bool) -> None:
    path = cases.GOLDEN_DIR / f"{name}.npz"
    if path.exists() and not force:
        print(f"{path.name} sudah ada, dilewati")
        return
    outputs = build()
    np.savez_compressed(path, **outputs)
    print(f"{path.name}: {len(outputs)} kunci, {path.stat().st_size / 1024:.0f} KiB")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="timpa berkas yang sudah ada")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cases.GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for name, build in cases.UNIT_GROUPS.items():
        _save(name, build, args.force)
    if cases.dataset_available():
        for name, (set_id, label) in cases.dataset_cases().items():
            _save(name, partial(cases.comofod_outputs, set_id, label), args.force)
    else:
        print("dataset CoMoFoD tidak ditemukan, kasus dataset dilewati")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=cases.ROOT
    ).stdout.strip()
    meta = dict(
        commit=commit,
        python=sys.version.split()[0],
        numpy=np.__version__,
        opencv=cv2.__version__,
        scipy=scipy.__version__,
        platform=platform.platform(),
        dataset_sets=list(cases.DATASET_SETS),
    )
    (cases.GOLDEN_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
