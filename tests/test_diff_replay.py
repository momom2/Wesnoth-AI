"""tools/diff_replay.py: its batch driver gives the same report whatever
the number of worker processes, on the committed engine replay and on a
file that cannot be loaded; a command of a kind the core does not know is
a typed divergence."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import diff_replay as dr  # noqa: E402
from tools.replay_extract import extract_replay  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "strict_sync_hamlets_t9.bz2"


@pytest.fixture(scope="module")
def hamlets():
    data = extract_replay(FIXTURE)
    assert data is not None
    return data


def _write(path: Path, data: dict) -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    return path


def test_the_report_is_the_same_whatever_the_number_of_workers(hamlets, tmp_path, capsys):
    """The engine's replay rebuilds with no divergence; a file that is no
    replay is one divergence of the loader's. Under --jobs the replays are
    reported in the files' order, so the report is the serial one."""
    _write(tmp_path / "a_hamlets.json.gz", hamlets)
    (tmp_path / "b_broken.json.gz").write_bytes(b"not a gzip file")
    reports = []
    for jobs in ("1", "2"):
        assert dr.main(["diff_replay", str(tmp_path), "--jobs", jobs]) == 1
        reports.append(capsys.readouterr().out)
    assert reports[0] == reports[1]
    assert "2 replays, 1 clean, 1 with divergence(s)" in reports[0]
    assert "loader:BadGzipFile" in reports[0] and "b_broken.json.gz" in reports[0]


def test_a_command_of_unknown_kind_is_a_typed_divergence(hamlets, tmp_path):
    """The core raises on a kind it does not know, and the sweep reports
    the command where it stands instead of walking past it."""
    at = 3
    commands = list(hamlets["commands"])
    data = dict(hamlets, commands=commands[:at] + [["no_such_kind", 1]] + commands[at:])
    divs = dr.diff_replay(_write(tmp_path / "unknown.json.gz", data))
    assert [(d.cmd_index, d.kind) for d in divs] == [(at, "apply:exception:ValueError")]
    assert "unknown command kind 'no_such_kind'" in divs[0].detail
