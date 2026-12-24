"""The English front end against Python, component by component and end to end. About 2 minutes in total.

Before: cargo build --release --features probes, and for the last two make_corpus_goldens.py and
make_corpus_goldens_kokoro.py. BB_PROBES names another folder with the programs than target/release.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROBES = Path(os.environ.get("BB_PROBES", ROOT / "target/release")).resolve()
DATA = ROOT / "models/en_frontend.ktf"


def check(script, probe, *args):
    program = PROBES / probe
    assert program.exists(), f"{program} is missing: run cargo build --release --features probes"
    p = subprocess.run([sys.executable, HERE / script, program, *args], capture_output=True, text=True)
    print(p.stdout[-3000:])
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout


def need(path):
    if not path.exists():
        pytest.skip(f"{path} is missing")


def test_unicode_matches_cpython():
    assert ", 0 mismatches" in check("check_unicode.py", "unicode_probe")


def test_regex_matches_python_re():
    assert "mismatches: 0 " in check("check_regex.py", "regex_probe")


def test_num2words_matches():
    assert "mismatches: 0\n" in check("check_num2words.py", "n2w_probe")


def test_frontend_matches_goldens_at_every_stage():
    need(DATA)
    need(HERE.parent / "goldens/corpus.jsonl")
    out = check("check_frontend.py", "fe_probe", DATA)
    n = int(out.split(" texts")[0].split()[-1])
    for line in out.splitlines():
        if "match" in line:
            assert f"{n}/{n}" in line, line


def test_kokoro_reads_like_its_own_package():
    need(DATA)
    need(HERE.parent / "goldens/corpus_kokoro.jsonl")
    check("check_kokoro.py", "fe_probe", DATA)
