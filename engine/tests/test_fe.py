"""The English front end against Python, component by component and end to end (pytest).

Needs the Mac build (cmake --build engine/build/mac), engine/models/en_frontend.ktf
(tools/convert_frontend.py) and the goldens (tools/make_fe_corpus.py, tools/make_fe_goldens.py).
About 2 minutes in total.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENG = ROOT / "engine"
# The probes to test: the C++ ones, or e.g. BB_PROBES=rust/target/release
BUILD = Path(os.environ.get("BB_PROBES", ENG / "build" / "mac")).resolve()
PY = sys.executable
KTF = ENG / "models" / "en_frontend.ktf"


def run(args, **kw):
    p = subprocess.run(args, capture_output=True, text=True, cwd=ENG, **kw)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout


def need(path):
    if not Path(path).exists():
        pytest.skip(f"missing {path}")


def test_unicode_matches_cpython():
    need(BUILD / "unicode_probe")
    assert "0 mismatches" in run([PY, "tests/fe/test_unicode.py", str(BUILD / "unicode_probe")])


def test_regex_matches_python_re():
    need(BUILD / "regex_probe")
    out = run([PY, "tests/fe/test_regex.py", str(BUILD / "regex_probe")])
    assert "mismatches: 0" in out


def test_num2words_matches():
    need(BUILD / "n2w_probe")
    assert "mismatches: 0" in run([PY, "tests/fe/test_num2words.py", str(BUILD / "n2w_probe")])


def test_frontend_matches_goldens_at_every_stage():
    need(BUILD / "fe_probe")
    need(KTF)
    need(ENG / "tests" / "fe" / "goldens.jsonl")
    out = run([PY, "tests/fe/test_frontend.py", str(BUILD / "fe_probe"), str(KTF)])
    n = int(out.split(" texts")[0].split()[-1])
    for line in out.splitlines():
        if "match" in line:
            assert f"{n}/{n}" in line, line
