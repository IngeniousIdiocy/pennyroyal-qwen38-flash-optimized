"""SM120 switch plumbing: spellings, defaults, renamed names, and doc coverage.

CPU only and stdlib only: environ.py is loaded by file path, so this runs
without torch or a GPU.
"""

import importlib.util
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[4]
ENVIRON_PY = REPO / "python/sglang/srt/environ.py"
SWITCHES_MD = REPO / "SM120-SWITCHES.md"
SECTION_START = "# SM120 decode fast paths (pennyroyal-qwen38-flash-optimized)"
SECTION_END = "envs = Envs()"
# Resolved by the NVMe reader itself (tools/ple_nvme/.../config.py), not environ.py.
READER_OWNED = {"SGLANG_SSD_STREAM_RAM_TABLE"}
# Upstream Penny Royal v3.1.7 names with the same prefixes; not added by this fork.
UPSTREAM_NAMES = {
    "SGLANG_SM120_ONLINE_MXFP8",
    "SGLANG_SM120_FLASHMLA_BACKEND",
    "SGLANG_SM120_TRITON_FLASHMLA",
    "SGLANG_SSD_STREAM_CONFIG",
    "SGLANG_SSD_STREAM_HOME",
}
ON_SPELLINGS = ["1", "true", "yes", "on", "TRUE", "Yes", "On"]
OFF_SPELLINGS = ["0", "false", "no", "off", "FALSE", "No", "Off"]


def _load_environ():
    spec = importlib.util.spec_from_file_location("_sm120_environ_under_test", ENVIRON_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ENV = _load_environ()


def _fork_section_names() -> list[str]:
    text = ENVIRON_PY.read_text()
    section = text[text.index(SECTION_START) : text.index(SECTION_END)]
    return re.findall(r"^\s+(SGLANG_[A-Z0-9_]+) = Env", section, flags=re.M)


def _doc_table_rows() -> dict[str, str]:
    """Name -> default cell for the four tables that list current variables."""
    text = SWITCHES_MD.read_text()
    rows = {}
    for heading in (
        "## Kernel fast paths",
        "## Tuning values",
        "## NVMe PLE reader",
        "## Speculative decoding (confidence, DL, VT)",
    ):
        start = text.index(heading)
        end = text.find("\n## ", start + 1)
        for line in text[start : end if end > 0 else None].splitlines():
            m = re.match(r"\| `(SGLANG_[A-Z0-9_]+)` \| ([^|]+) \|", line)
            if m:
                rows[m.group(1)] = m.group(2).strip()
    return rows


def _doc_default(cell: str):
    cell = cell.strip("` ")
    if cell.startswith("on"):
        return True
    if cell.startswith("off"):
        return False
    if cell.startswith("automatic") or cell.startswith("unset"):
        return None
    if cell == "empty":
        return ""
    if len(cell) >= 2 and cell[0] == '"' and cell[-1] == '"':
        return cell[1:-1]
    try:
        return int(cell)
    except ValueError:
        return float(cell)


FORK_NAMES = _fork_section_names()
SWITCH_NAMES = [n for n in FORK_NAMES if isinstance(getattr(ENV.Envs, n), ENV.EnvSwitch)]
OPTIONAL_SWITCH_NAMES = [
    n for n in FORK_NAMES if isinstance(getattr(ENV.Envs, n), ENV.EnvOptionalSwitch)
]


@pytest.mark.parametrize("name", SWITCH_NAMES + OPTIONAL_SWITCH_NAMES)
def test_switch_spellings(name, monkeypatch):
    field = getattr(ENV.envs, name)
    for value in ON_SPELLINGS:
        monkeypatch.setenv(name, value)
        assert field.get() is True, (name, value)
    for value in OFF_SPELLINGS:
        monkeypatch.setenv(name, value)
        assert field.get() is False, (name, value)


@pytest.mark.parametrize("name", SWITCH_NAMES)
def test_invalid_switch_value_warns_and_uses_default(name, monkeypatch):
    field = getattr(ENV.envs, name)
    monkeypatch.setenv(name, "maybe")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert field.get() is field.default
    assert any(name in str(w.message) for w in caught)


def test_unset_switches_return_their_defaults(monkeypatch):
    for name in FORK_NAMES:
        monkeypatch.delenv(name, raising=False)
        assert getattr(ENV.envs, name).get() == getattr(ENV.Envs, name).default, name


def test_doc_and_environ_list_the_same_names():
    doc = set(_doc_table_rows()) - READER_OWNED
    assert doc == set(FORK_NAMES), {
        "documented, not in environ.py": sorted(doc - set(FORK_NAMES)),
        "in environ.py, not documented": sorted(set(FORK_NAMES) - doc),
    }


@pytest.mark.parametrize("name", FORK_NAMES)
def test_doc_default_matches_environ(name):
    assert _doc_default(_doc_table_rows()[name]) == getattr(ENV.Envs, name).default


def test_renamed_table_matches_code():
    text = SWITCHES_MD.read_text()
    start = text.index("## Renamed in this commit")
    table = text[start : text.index("\n## ", start + 1)]
    rows = dict(re.findall(r"\| `(SGLANG_[A-Z0-9_]+)` \| [^|]+ \| `(SGLANG_[A-Z0-9_]+)` \|", table))
    assert rows == ENV._RENAMED_SWITCHES


@pytest.mark.parametrize("old,new", sorted(ENV._RENAMED_SWITCHES.items()))
def test_old_name_stops_import_and_names_the_new_one(old, new):
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('e', {str(ENVIRON_PY)!r})\n"
        "spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ENV._RENAMED_SWITCHES}
    env[old] = "1"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode != 0, f"setting {old} did not stop the import"
    assert new in proc.stderr, proc.stderr[-2000:]


def test_no_undocumented_names_are_read():
    pattern = re.compile(r"SGLANG_(?:SM120|SSD_STREAM|RND_DL|RND_VT)_[A-Z0-9_]+")
    found = set()
    for root in (REPO / "python/sglang", REPO / "tools/ple_nvme/ssd_stream/src"):
        for path in root.rglob("*.py"):
            found.update(pattern.findall(path.read_text(errors="ignore")))
    documented = set(_doc_table_rows()) | set(ENV._RENAMED_SWITCHES)
    assert found - documented - UPSTREAM_NAMES == set()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
