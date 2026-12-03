"""Uji emas: keluaran ``src/`` harus identik bit demi bit dengan acuan sebelum refactor.

Acuan dibuat oleh ``tests/golden/make_golden.py``. Setiap kunci dibandingkan dengan
``np.array_equal`` (bukan ``allclose``) dan dtype-nya juga harus sama. Kasus
CoMoFoD dilewati bila dataset lokal tidak tersedia; kasus sintetis selalu jalan.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from tests.golden import cases


def _load(name: str) -> dict:
    path = cases.GOLDEN_DIR / f"{name}.npz"
    if not path.exists():
        pytest.fail(f"berkas emas {path} tidak ada; jalankan python -m tests.golden.make_golden")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _assert_same(expected: dict, actual: cases.Outputs) -> None:
    assert sorted(actual) == sorted(expected), "himpunan kunci keluaran berubah"
    mismatches = []
    for key, want in expected.items():
        got = np.asarray(actual[key])
        if got.dtype != want.dtype:
            mismatches.append(f"{key}: dtype {want.dtype} -> {got.dtype}")
        elif not np.array_equal(got, want, equal_nan=want.dtype.kind in "fc"):
            mismatches.append(f"{key}: isi berbeda (shape {want.shape} -> {got.shape})")
    if mismatches:
        meta = json.loads((cases.GOLDEN_DIR / "meta.json").read_text())
        pytest.fail(
            f"{len(mismatches)} keluaran berbeda dari acuan "
            f"(acuan: numpy {meta['numpy']}, opencv {meta['opencv']}; "
            f"sekarang: numpy {np.__version__}, opencv {cv2.__version__}):\n"
            + "\n".join(mismatches[:40])
        )


@pytest.fixture(autouse=True)
def _single_thread():
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(previous)


@pytest.mark.parametrize("group", sorted(cases.UNIT_GROUPS))
def test_golden_units(group):
    _assert_same(_load(group), cases.UNIT_GROUPS[group]())


def test_src_attacks_match_paper_attacks():
    import src.attacks

    _assert_same(_load("attacks"), cases.attack_outputs(src.attacks))


@pytest.mark.parametrize("name", sorted(cases.dataset_cases()))
def test_golden_comofod(name):
    if not cases.dataset_available():
        pytest.skip("dataset CoMoFoD lokal tidak tersedia")
    set_id, label = cases.dataset_cases()[name]
    _assert_same(_load(name), cases.comofod_outputs(set_id, label))
