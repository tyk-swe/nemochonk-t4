#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
# Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
set -euo pipefail
umask 077
python3 - "$@" <<'PY'
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

parser = argparse.ArgumentParser(description="Verify the local Maya-S provider using temporary OMP tools.")
parser.add_argument('--workflow', action='store_true', help='read a test and source, edit the source and write a file')
args = parser.parse_args()

arithmetic = '''def plus(left: int, right: int) -> int:
    """Return the sum."""
    return left - right
'''
interval = '''from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    """Half-open interval of nonzero width."""
    start: int
    end: int

    def intersects(self, other: "Interval") -> bool:
        return self.start <= other.end and other.start <= self.end
'''
tests = '''from interval import Interval


def test_overlap() -> None:
    base = Interval(2, 5)
    assert base.intersects(Interval(4, 6))
    assert not base.intersects(Interval(5, 7))
    assert not base.intersects(Interval(1, 2))
'''
if args.workflow:
    initial = {"interval.py": interval, "test_interval.py": tests}
    expected = {**initial, "interval.py": interval.replace("<=", "<"), "STATUS.txt": "half-open\n"}
    tools = "read,edit,write"
    prompt = (
        "Read both interval.py and test_interval.py. Fix the boundary bug using the edit tool. "
        "Only change the two wrong comparison operators in interval.py. Preserve all other bytes. "
        "Keep test_interval.py unchanged. Use the write tool to create STATUS.txt with exactly "
        "the line half-open followed by a newline. Then reply with one brief sentence. Do not run anything."
    )
else:
    initial = {"arithmetic.py": arithmetic}
    expected = {"arithmetic.py": arithmetic.replace(" - ", " + ")}
    tools = "read,edit"
    prompt = (
        "Read arithmetic.py and use edit to fix the one incorrect operator in plus. "
        "Only edit this file. Keep the rest exactly as it is. "
        "Once fixed, reply with a single short sentence."
    )

with TemporaryDirectory(prefix="maya-omp-") as directory:
    for name, data in initial.items():
        Path(directory, name).write_bytes(data.encode())
    start = monotonic()
    subprocess.run([
        "omp-maya", "--no-session", "--no-tools", "--tools", tools,
        "--no-extensions", "--no-lsp", "--max-time", "120s",
        "--approval-mode", "write", "-p", prompt,
    ], check=True, cwd=directory, stdin=subprocess.DEVNULL, timeout=450)
    elapsed = monotonic() - start
    for name, data in expected.items():
        path = Path(directory, name)
        if path.is_symlink() or not path.is_file() or path.read_bytes() != data.encode():
            raise SystemExit(f"Unexpected file contents after the OMP edit of {name}")
print(f"PASS. OMP produced the exact expected bytes in {elapsed:.2f} seconds.")
PY
