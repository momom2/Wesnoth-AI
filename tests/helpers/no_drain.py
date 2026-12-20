"""What the tests of the copies-in-queue mode's card checks share
(training/metrics/no_drain_20261219): the programs loaded from their
folder, a run's folder stopped under a pause's STOP file, and the refusals
both runners make before anything runs."""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FOLDER = REPO / "training" / "metrics" / "no_drain_20261219"


def load(name):
    """The folder's program `name`, as a module of its own."""
    spec = importlib.util.spec_from_file_location(f"no_drain_{name}", FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# A display driver as check_marks.display_drivers reads it, made up.
DRIVERS = [{"key": "0000", "DriverDesc": "a display adapter", "DriverVersion": "1.2.3.4", "DriverDate": "1-2-2026"}]


def listing(folder: Path):
    return sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in folder.iterdir())


class Card:
    """GpuYield's reading, made up: the user's programs hold the card or not."""
    busy = None

    def __init__(self, threshold, memory_mb):
        pass

    def busy_now(self, own):
        return Card.busy


def stop_line(prefix: str) -> str:
    """A pause's STOP text, as the run's session writes it: "<prefix>, <date>: ..."."""
    return f"{prefix}, 2026-12-19: the copies-in-queue mode's card check, registered on main, CI green\n"


def stopped_run(tmp_path: Path, prefix: str = "pause E") -> Path:
    """A teaching's folder with the pause's STOP file (`prefix`); the card free."""
    run = tmp_path / "teaching"
    run.mkdir()
    (run / "STOP").write_text(stop_line(prefix), encoding="utf-8")
    (run / "state.pt").write_bytes(b"x")
    Card.busy = None
    return run


def quiet(module, monkeypatch, events):
    """Nothing of the run alive, the card free, a GPU picked, no wait
    before the resets are read; the machine's hold awake recorded in
    `events`."""
    monkeypatch.setattr(module, "tools_alive", lambda: [])
    monkeypatch.setattr(module, "GpuYield", Card)
    monkeypatch.setattr(module, "keep_awake", lambda: events.append("awake"))
    monkeypatch.setattr(module, "require_visible_gpu", lambda: None)
    monkeypatch.setattr(module, "SETTLE_S", 0.0)


def faults_in_the_run(run: Path, *texts: str) -> None:
    """The run's LAUNCH_WAIT holds each of `texts` (the checks' FAULT
    texts) and no LEG_OPEN stands; LAUNCH_WAIT is then taken away, as the
    run's session would once the cause is recorded."""
    from scripts.teach_legs_local import LAUNCH_WAIT, LEG_OPEN
    held = (run / LAUNCH_WAIT).read_text(encoding="utf-8").splitlines()
    assert held == [t.strip() for t in texts] and not (run / LEG_OPEN).exists()
    (run / LAUNCH_WAIT).unlink()


def refusals(tmp_path, run, module, monkeypatch, call, prefix="pause E"):
    """The refusals both runners share, each before anything runs and with
    nothing written in the run's folder: the run not stopped, or stopped
    under a STOP file that is not the pause's (`prefix`: another pause's, a
    fault's, an empty one, its name with a digit after it), or its tool
    alive, LEG_OPEN standing in the run's folder, an out folder in the
    run's folder, under the pinned
    worktrees or not empty, this checkout under the pinned worktrees, no
    GPU picked, the card the user's. `call(out, pinned_root)` runs the
    runner with `prefix`."""
    from scripts.teach_legs_local import LEG_OPEN
    out = tmp_path / "out"

    def refused(**kw) -> bool:
        return call(kw.get("out", out), kw.get("pinned", tmp_path / "worktrees")) == 2 and listing(run) == before
    (run / "STOP").unlink()
    before = listing(run)
    assert refused()
    other = "pause D" if prefix != "pause D" else "pause C"
    for text in (stop_line(other), "a display reset during the leg to step 5000\n", "", "\ufeff" + stop_line(other),
                 stop_line(prefix.lower()), stop_line(prefix + "2")):
        (run / "STOP").write_text(text, encoding="utf-8")
        before = listing(run)
        assert refused(), text
    (run / "STOP").write_text(stop_line(prefix), encoding="utf-8")
    before = listing(run)
    monkeypatch.setattr(module, "tools_alive", lambda: ["python tools/pg_teach.py ..."])
    assert refused()
    monkeypatch.setattr(module, "tools_alive", lambda: [])
    (run / LEG_OPEN).write_text("2026-12-19 03:00:00\nleg to step 5000\n", encoding="utf-8")
    before = listing(run)
    assert refused()
    (run / LEG_OPEN).unlink()
    before = listing(run)
    assert refused(out=run / "check") and refused(out=tmp_path / "worktrees" / "check")
    assert refused(pinned=REPO.parent)
    out.mkdir()
    (out / "left.txt").write_text("", encoding="utf-8")
    assert refused()
    fresh = tmp_path / "fresh"

    def no_gpu():
        raise SystemExit("no GPU picked")
    monkeypatch.setattr(module, "require_visible_gpu", no_gpu)
    assert refused(out=fresh)
    monkeypatch.setattr(module, "require_visible_gpu", lambda: None)
    Card.busy = "a game at 80% of a GPU engine"
    assert refused(out=fresh) and not fresh.exists()
    Card.busy = None
