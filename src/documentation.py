"""Potongan dokumentasi README yang ditampilkan aplikasi."""

from pathlib import Path


def dataset_reference_markdown() -> str:
    """Ambil bagian referensi dataset README di antara penanda ``dataset-reference``.

    Returns:
        Markdown di antara ``<!-- dataset-reference:start -->`` dan
        ``<!-- dataset-reference:end -->``, tanpa spasi di tepinya.

    Raises:
        ValueError: Bila salah satu penanda tidak ada di README.
    """
    readme = Path(__file__).resolve().parents[1] / "README.md"
    text = readme.read_text(encoding="utf-8")
    start = "<!-- dataset-reference:start -->"
    end = "<!-- dataset-reference:end -->"
    if start not in text or end not in text:
        raise ValueError("README dataset-reference markers are missing")
    return text.split(start, 1)[1].split(end, 1)[0].strip()
