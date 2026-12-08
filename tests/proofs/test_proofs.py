"""Z3 SMT2 invariant proof runner."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).parent
PROOF_FILES = sorted(PROOFS_DIR.glob("*.smt2"))


@pytest.mark.parametrize("proof", PROOF_FILES, ids=lambda path: path.stem)
def test_smt2_proof_is_unsat(proof: Path) -> None:
    """Each negated invariant in ``tests/proofs/*.smt2`` must return ``unsat``."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 solver not installed on PATH")
    completed = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.stdout.strip().splitlines() == ["unsat"]
