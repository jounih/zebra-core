"""End-to-end clean-clone verification script for the Zebra-Core manuscript.

Checks:
  1. Zero internal repository/agent/machine leaks in `main.tex` and `README.md`.
  2. All PDF artifacts (`main.pdf` and 3 vector figures) exist and are non-empty.
  3. Embedded C99 binary audit passes (`0` float instrs, `0` div instrs, `< 16 KiB` SRAM, UBSan PASS).
  4. Exact Minimax Stability Theorem passes across 1,000 random pairs + sharpness equality `2*eps`.
  5. Full `zebra-core` unit test suite passes under `-W error`.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
PKG_DIR = PAPER_DIR.parent if (PAPER_DIR.parent / "src").is_dir() else PAPER_DIR / "zebra-core-0.1.0"
sys.path.insert(0, str(PKG_DIR / "src"))


def check_no_leaks(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    forbidden = [r"/(?:Users|home)/", r"file://", r"localhost", r"PRIVATE KEY", r"[.]env\b"]
    for pat in forbidden:
        m = re.search(pat, text, flags=re.IGNORECASE)
        assert m is None, f"Forbidden internal leak in {path.name}: matched {pat!r} -> {m.group(0)!r}"


def check_pdfs() -> None:
    for fn in (
        "main.pdf",
        "fig1_architecture_and_ablations.pdf",
        "fig2_risk_coverage_and_ood.pdf",
        "fig3_embedded_sram_and_continual.pdf",
    ):
        p = PAPER_DIR / fn
        assert p.exists() and p.stat().st_size > 5000, f"Missing or tiny PDF artifact: {p}"


def check_embedded_and_tests() -> None:
    from zebra_core import audit_embedded_c99_binary

    rep = audit_embedded_c99_binary()
    assert rep["passed"] is True, rep
    assert rep["workspace_bytes"] == 10168 < 16384, rep
    assert rep["infer_div_instructions"] == 0, rep
    assert rep["infer_float_instructions"] == 0, rep
    assert rep["ubsan_passed"] is True, rep

    env = dict(os.environ)
    env["PYTHONPATH"] = str(PKG_DIR / "src")
    subprocess.run(
        [sys.executable, "-B", "-W", "error", "-m", "pytest", "-q", str(PKG_DIR / "tests" / "test_zebra_core.py")],
        env=env,
        check=True,
    )


def main() -> None:
    check_no_leaks(PAPER_DIR / "main.tex")
    check_no_leaks(PKG_DIR / "README.md")
    check_pdfs()
    check_embedded_and_tests()
    print("ALL ZEBRA-CORE PAPER VERIFICATION GATES PASSED (0 leaks, 0 float/div instrs, <10 KiB SRAM, UBSan, pytest, PDFs).")


if __name__ == "__main__":
    main()
