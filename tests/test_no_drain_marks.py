"""The markers of the copies-in-queue mode's card checks in the run's folder
(training/metrics/no_drain_20261219/check_marks.py), on the CPU: the run
session's rulings of 2026-12-19, 03:10, (b). LEG_OPEN only under the
pause's STOP file and where none stands, removed only when it is the
check's own; LAUNCH_WAIT and the STOP file never removed; nothing else
written in the run's folder. And the display driver read from the
registry, which the speed check compares with the order test's."""
from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from helpers.no_drain import FOLDER, listing, load, stop_line  # noqa: E402


@pytest.fixture(scope="module")
def marks():
    return load("check_marks")


@pytest.fixture
def run(tmp_path):
    folder = tmp_path / "teaching"
    folder.mkdir()
    (folder / "STOP").write_text(stop_line("pause E"), encoding="utf-8")
    return folder


def test_leg_open_is_written_only_under_the_pauses_stop_and_where_none_stands(tmp_path, marks, run):
    """open_marks writes LEG_OPEN (when, and the check's name: the legs'
    runner reads its two lines) and then OPEN, and gives LEG_OPEN's text.
    It refuses (NotStarted), writing nothing, when the STOP file is gone,
    is another pause's or a fault's, when no pause is named, and when
    LEG_OPEN stands: one is never written over. A byte-order mark before
    the STOP's text is read past."""
    out = tmp_path / "out"
    out.mkdir()
    for n, (stop, prefix) in enumerate([(None, "pause E"), (stop_line("pause D"), "pause E"),
                                        ("a display reset during the leg to step 5000\n", "pause E"), ("", "pause E"),
                                        (stop_line("pause E"), ""), (stop_line("pause E"), "pause F"),
                                        (stop_line("pause E2"), "pause E"), (stop_line("pause Eleven"), "pause E")]):
        (run / "STOP").unlink(missing_ok=True)
        if stop is not None:
            (run / "STOP").write_text(stop, encoding="utf-8")
        before = listing(run)
        with pytest.raises(marks.NotStarted):
            marks.open_marks(out, run, prefix, "a check", "it runs")
        assert listing(run) == before and list(out.iterdir()) == [], n
    (run / "STOP").write_text("\ufeff" + stop_line("pause E"), encoding="utf-8")
    (run / marks.LEG_OPEN).write_text("2026-12-19 03:00:00\nleg to step 5000\n", encoding="utf-8")
    before = listing(run)
    with pytest.raises(marks.NotStarted):
        marks.open_marks(out, run, "pause E", "a check", "it runs")
    assert listing(run) == before and list(out.iterdir()) == []
    (run / marks.LEG_OPEN).unlink()
    text = marks.open_marks(out, run, "pause E", "the extended order test (out x)", "it runs")
    lines = (run / marks.LEG_OPEN).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[1] == "the extended order test (out x)" and text.splitlines() == lines
    assert (out / marks.OPEN).read_text(encoding="utf-8").strip() == f"{lines[0]} it runs"
    assert {p.name for p in run.iterdir()} == {"STOP", marks.LEG_OPEN}
    assert marks.leg_open_is(run, text) and marks.marks_hold(run, "pause E", text) is None


def test_leg_open_appearing_after_the_refusals_were_read_is_not_written_over(tmp_path, marks, run, monkeypatch):
    """LEG_OPEN is created: one that appears between the refusals and the
    write is kept as it is, and the check is not started."""
    out = tmp_path / "out"
    out.mkdir()
    real = marks.marks_refusal

    def late(r, prefix):
        why = real(r, prefix)
        (run / marks.LEG_OPEN).write_text("2026-12-19 03:00:00\nanother\n", encoding="utf-8")
        return why
    monkeypatch.setattr(marks, "marks_refusal", late)
    with pytest.raises(marks.NotStarted):
        marks.open_marks(out, run, "pause E", "a check", "it runs")
    assert (run / marks.LEG_OPEN).read_text(encoding="utf-8") == "2026-12-19 03:00:00\nanother\n"
    assert list(out.iterdir()) == []


def test_a_check_removes_only_its_own_leg_open_and_never_launch_wait_or_the_stop(tmp_path, marks, run):
    """close_marks removes OPEN, and LEG_OPEN only when it holds the
    check's text to the byte; another's is left standing, said in its
    answer. fault_marks writes FAULT and adds its text to LAUNCH_WAIT (a
    line of its own after one that stood), then closes the same way. The
    STOP file and LAUNCH_WAIT stay. marks_hold says when the STOP is no
    longer the pause's or LEG_OPEN not the check's own."""
    out = tmp_path / "out"
    out.mkdir()
    stop = (run / "STOP").read_bytes()
    text = marks.open_marks(out, run, "pause E", "a check", "it runs")
    assert marks.close_marks(out, run, text) is None
    assert not (out / marks.OPEN).exists() and not (run / marks.LEG_OPEN).exists()
    text = marks.open_marks(out, run, "pause E", "a check", "it runs")
    (run / marks.LEG_OPEN).write_text("2026-12-19 03:00:00\nanother\n", encoding="utf-8")
    assert "not the one this check wrote" in marks.marks_hold(run, "pause E", text)
    note = marks.close_marks(out, run, text)
    assert note and "left standing" in note and not (out / marks.OPEN).exists()
    assert (run / marks.LEG_OPEN).read_text(encoding="utf-8") == "2026-12-19 03:00:00\nanother\n"
    (run / marks.LEG_OPEN).unlink()
    text = marks.open_marks(out, run, "pause E", "a check", "it runs")
    (run / marks.LEG_OPEN).write_bytes(text.encode("utf-8") + b" ")        # a byte more: not the check's
    assert marks.close_marks(out, run, text) and (run / marks.LEG_OPEN).exists()
    (run / marks.LEG_OPEN).unlink()
    assert marks.close_marks(out, run, text) is None                       # none standing: nothing to say
    (run / marks.LAUNCH_WAIT).write_text("a driver update\n", encoding="utf-8")
    text = marks.open_marks(out, run, "pause E", "a check", "it runs")
    (run / "STOP").write_text(stop_line("pause F"), encoding="utf-8")
    assert "not the pause's" in marks.marks_hold(run, "pause E", text)
    (run / "STOP").write_bytes(stop)
    assert marks.fault_marks(out, run, "the check ended in a fault: exit status 1", text) is None
    assert (out / marks.FAULT).read_text(encoding="utf-8") == "the check ended in a fault: exit status 1\n"
    assert (run / marks.LAUNCH_WAIT).read_text(encoding="utf-8").splitlines() == [
        "a driver update", "the check ended in a fault: exit status 1"]
    assert {p.name for p in run.iterdir()} == {"STOP", marks.LAUNCH_WAIT} and (run / "STOP").read_bytes() == stop
    text = marks.open_marks(out, run, "pause E", "a check", "it runs")
    (run / marks.LEG_OPEN).write_text("another\n", encoding="utf-8")
    assert marks.fault_marks(out, run, "a second fault", text) and (run / marks.LEG_OPEN).exists()
    assert (run / marks.LAUNCH_WAIT).exists() and (run / "STOP").read_bytes() == stop


@pytest.mark.parametrize("text, refused", [
    ("pause E, 2026-12-19: note 3's order test\n", False), ("pause E: note 3's order test\n", False),
    ("pause E\n", False), ("pause E (note 3)\n", False), ("\ufeffpause E, 2026-12-20: x\n", False),
    ("pause E2, 2026-12-19: x\n", True), ("pause Eleven\n", True), ("pause Ee, x\n", True), ("pause e, x\n", True),
    ("pause F, 2026-12-19: x\n", True), ("Pause E, x\n", True), (" pause E, x\n", False)])
def test_the_stop_is_the_pauses_only_with_no_letter_or_digit_after_its_name(marks, run, text, refused):
    """The STOP file is the pause's when its text begins with the prefix
    and no letter or digit follows it: "pause E2" or "pause Eleven" is
    another's. A byte-order mark, and the spaces the text is stripped of,
    are read past."""
    (run / "STOP").write_text(text, encoding="utf-8")
    assert (marks.stop_refusal(run, "pause E") is not None) is refused


def test_a_line_quoting_a_character_its_console_cannot_hold_prints_escaped(marks, monkeypatch):
    """Redirected to a file, a check's console is the code page's (cp1252
    here) with strict errors: a STOP's text or a process's name with a
    character outside it would make the print raise, ending an ordinary end
    as a crash. After safe_stdout it prints escaped."""
    import io
    raw = io.BytesIO()
    console = io.TextIOWrapper(raw, encoding="cp1252", errors="strict", newline="\n")
    monkeypatch.setattr(marks.sys, "stdout", console)
    with pytest.raises(UnicodeEncodeError):
        print("stopped before k3: the STOP file is 'pause \u0395'")
    marks.safe_stdout()
    print("stopped before k3: the STOP file is 'pause \u0395'")
    console.flush()
    assert raw.getvalue().decode("cp1252").endswith("is 'pause \\u0395'\n")
    monkeypatch.setattr(marks.sys, "stdout", None)                # no console at all: nothing to do
    marks.safe_stdout()


def _calls(path: Path):
    src = path.read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            yield name, ast.get_source_segment(src, node)


def test_no_code_of_the_checks_removes_launch_wait_or_the_stop_or_writes_another_file_in_the_run(marks):
    """Every call in the folder's code that removes or moves a file is one
    of those listed here: none names LAUNCH_WAIT or the STOP file, and the
    one that removes LEG_OPEN is close_marks', behind its check of the
    text. The only writes into the run's folder are LEG_OPEN's creation and
    LAUNCH_WAIT's added line."""
    removing = {"unlink", "remove", "rmdir", "rmtree", "rename", "replace", "truncate", "removedirs"}
    # Each file's removals, each segment as many times as it is written: one allowed in a file is not in another.
    allowed = {"check_marks.py": ["(Path(out) / OPEN).unlink(missing_ok=True)", "path.unlink()"],
               "speed_check.py": ['os.replace(a.out / f"first_{way}.pt.tmp", a.out / f"first_{way}.pt")',
                                  '(a.out / f"first_{way}.pt").unlink(missing_ok=True)']}
    seen, writes = {}, []
    for path in sorted(FOLDER.glob("*.py")):
        for name, segment in _calls(path):
            if name in removing:
                assert "LAUNCH_WAIT" not in segment and "STOP" not in segment, (path.name, segment)
                seen.setdefault(path.name, []).append(segment)
            if name in ("open", "write_text", "write_bytes", "save", "touch", "mkdir") and (
                    "Path(run)" in segment or "a.run" in segment):
                writes.append(segment)
    assert {k: sorted(v) for k, v in seen.items()} == {k: sorted(v) for k, v in allowed.items()}
    assert sorted(writes) == ['open(Path(run) / LAUNCH_WAIT, "a", encoding="utf-8")',
                              'open(Path(run) / LEG_OPEN, "xb")']
    src = (FOLDER / "check_marks.py").read_text(encoding="utf-8")
    close = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "close_marks")
    body = ast.get_source_segment(src, close)
    assert "if leg_open_is(run, text):\n        path.unlink()" in body and src.count("path.unlink()") == 1


def test_the_display_drivers_are_read_from_the_registry(marks, monkeypatch):
    """Each numbered key of the display class, sorted, with its
    description, version and date (None for a value missing, or a key
    that could not be opened); the class's other keys are not read. None
    off Windows, or when the class's key cannot be opened."""
    class Key:
        def __init__(self, names=(), values=None, fails=False):
            self.names, self.values, self.fails = list(names), values or {}, fails

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False
    keys = {"0001": Key(values={"DriverDesc": "a card", "DriverVersion": "1.2.3.4", "DriverDate": "1-2-2026"}),
            "0000": Key(values={"DriverDesc": "a graphics core", "DriverVersion": "1.2.3.4"}),
            "0002": Key(fails=True)}
    root = Key(names=["0001", "Configuration", "0000", "Properties", "0002"])
    opened = []

    def open_key(parent, name):
        opened.append(name)
        if parent == "HKLM":
            if name != marks.DRIVERS_KEY:
                raise FileNotFoundError(name)
            return root
        if keys[name].fails:
            raise PermissionError(name)
        return keys[name]

    def query(key, value):
        if value not in key.values:
            raise FileNotFoundError(value)
        return key.values[value], 1
    fake = types.SimpleNamespace(HKEY_LOCAL_MACHINE="HKLM", OpenKey=open_key, EnumKey=lambda k, i: k.names[i],
                                 QueryInfoKey=lambda k: (len(k.names), 0, 0), QueryValueEx=query)
    monkeypatch.setitem(sys.modules, "winreg", fake)
    monkeypatch.setattr(marks.sys, "platform", "win32")
    assert marks.display_drivers() == [
        {"key": "0000", "DriverDesc": "a graphics core", "DriverVersion": "1.2.3.4", "DriverDate": None},
        {"key": "0001", "DriverDesc": "a card", "DriverVersion": "1.2.3.4", "DriverDate": "1-2-2026"},
        {"key": "0002", "DriverDesc": None, "DriverVersion": None, "DriverDate": None}]
    assert "Properties" not in opened and "Configuration" not in opened
    assert marks.DRIVERS_KEY.endswith("{4d36e968-e325-11ce-bfc1-08002be10318}")
    monkeypatch.setattr(fake, "OpenKey", lambda parent, name: (_ for _ in ()).throw(PermissionError(name)))
    assert marks.display_drivers() is None
    monkeypatch.setattr(marks.sys, "platform", "linux")
    assert marks.display_drivers() is None
