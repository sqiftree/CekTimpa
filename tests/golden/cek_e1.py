"""Bandingkan baris E1 untuk beberapa set uji dengan experiments/paper/results/e1.csv.

Memanggil ``test_job`` yang sama dengan sel E1 di ``02_pengujian.ipynb``, untuk
citra palsu dan asli. Kolom ``waktu_ms`` diabaikan karena bergantung pada mesin.

Pemakaian (dari root repo)::

    python -m tests.golden.cek_e1            # 5 set uji pertama
    python -m tests.golden.cek_e1 009 014    # set tertentu
"""

from __future__ import annotations

import csv
import json
import sys

from experiments.paper.lib.bench_common import (
    METHODS,
    RESULTS_DIR,
    build_conditions,
    method_config,
    parse_comofod_readme,
)
from experiments.paper.lib.runner import TEST_FIELDS, test_job

IGNORED = {"waktu_ms"}


def _as_text(row: dict) -> dict:
    return {k: str(v) for k, v in row.items() if k not in IGNORED}


def main(set_ids: list[str]) -> int:
    best = json.loads((RESULTS_DIR / "best_config.json").read_text())
    configs = {m: method_config(m, best) for m in METHODS}
    category = parse_comofod_readme()
    (cond,) = build_conditions("e1")
    with open(RESULTS_DIR / "e1.csv", newline="") as f:
        expected = {
            (r["set"], r["label"], r["metode"]): _as_text(r) for r in csv.DictReader(f)
        }
    n_rows = n_diff = 0
    for set_id in set_ids:
        for label in (1, 0):
            rows = test_job(set_id, label, category[set_id], cond, 0, configs, METHODS)
            for row in rows:
                got = _as_text({k: row[k] for k in TEST_FIELDS})
                ref = expected[(set_id, str(label), row["metode"])]
                n_rows += 1
                status = "identik" if got == ref else "BEDA"
                if got != ref:
                    n_diff += 1
                    diff = {k: (ref[k], got[k]) for k in ref if ref[k] != got[k]}
                    status += f" {diff}"
                print(f"{set_id} label={label} {row['metode']:4s} {status}")
    print(f"{n_rows} baris dibandingkan, {n_diff} berbeda (kolom diabaikan: {sorted(IGNORED)})")
    return 1 if n_diff else 0


if __name__ == "__main__":
    split = json.loads((RESULTS_DIR / "split.json").read_text())
    sys.exit(main(sys.argv[1:] or split["uji"][:5]))
