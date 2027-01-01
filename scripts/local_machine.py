"""What the runs on the local Windows machine share (the RX 6600;
docs/new_machine.md step 8): scripts/selfplay_t1_local.py and
scripts/match_local.py import it.

- `below_normal_priority`, `keep_awake`: how a run holds the machine;
- `display_resets_since`: the display-driver resets (Windows System event
  4101) logged since a time;
- `display_driver_starts_since`: the times Windows configured or started a
  display adapter's driver since a time (a driver update);
- `display_drivers`: the display adapters' drivers as Windows' registry
  holds them, which a driver update rewrites;
- `require_visible_gpu`: HIP_VISIBLE_DEVICES (or CUDA_VISIBLE_DEVICES) is
  set;
- `default_tools_python`: the interpreter of the CPU tools;
- `reference_flags`: the reference player's run_elo_batch flags for a side;
- `run_tool`: one tool to its end or its cut, and, given a poll, stopped
  when the poll names a reason; `kill_tree` ends it with every process it
  started, and no way out of run_tool leaves it running. Its kernels run
  serialized except a match driver's (`tool_env`),
  and its log line names the commit it runs (`code_version`);
- `start_early`: a tool started before its turn, which waits for run_tool
  to give it the word (tools/early.py); `end_early` ends those left;
- `run_match`: run_tool for a tool that resumes when run again (a match,
  the teaching): it waits for the GPU while the user's own programs have
  it (scripts/gpu_yield.py), steps aside when they take it, and resumes
  after; `WatchedRunner` counts the display resets of such a part while
  its tool runs, and not while it waits;
- `DriverRideout`: a part that failed at a start of the display driver
  runs again once the driver has settled (the teaching's legs, the
  simple loop, a match);
- `Steps`: a resumable run's parts (scripts/stage_c_local.py,
  scripts/rounds_local.py): `<part>.done` / `<part>.failed` markers, a STOP
  file between steps, and a display reset during a GPU step writing STOP
  and ending the run (`Stopped`); `play_match` runs a run_elo_batch match
  as such a step, its time budget within the cut, played again once when
  short.

Off Windows the priority is `os.nice(5)`, keep-awake does nothing and no
reset is ever logged, so the scripts and their tests run on Linux.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.windows_api import open_appending  # noqa: E402
from tools.early import EARLY  # noqa: E402


def log(out: Path, msg: str, name: str = "runner.log") -> None:
    """`msg` stamped, printed and appended to out/name. It may name a
    program of the user's. A runner's output goes to a file in Windows'
    code page, where printing a letter that the page lacks raises: the
    print is in ASCII, with any other letter escaped."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line.encode("ascii", "backslashreplace").decode("ascii"), flush=True)
    with open(out / name, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def below_normal_priority() -> None:
    """The process at below-normal priority; Windows gives the processes it
    starts the same class (CreateProcess: a child of a below-normal or idle
    process inherits its class)."""
    if sys.platform != "win32":
        os.nice(5)
        return
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE          # the pseudo-handle -1, 64 bits wide
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetPriorityClass.restype = wintypes.BOOL
    if not k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000):     # BELOW_NORMAL_PRIORITY_CLASS
        raise ctypes.WinError(ctypes.get_last_error())


def keep_awake() -> None:
    """Asks Windows not to sleep while the process lives (SetThreadExecutionState
    with ES_CONTINUOUS | ES_SYSTEM_REQUIRED, which a media player or a backup
    makes too): the request ends with the process, and no power setting
    changes. The display may still turn off. On 2026-10-28 the machine slept
    30 minutes after an update's restart. A restart itself is not prevented."""
    if sys.platform != "win32":
        return
    import ctypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
    k32.SetThreadExecutionState.restype = ctypes.c_uint32
    if not k32.SetThreadExecutionState(0x80000000 | 0x00000001):     # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        raise ctypes.WinError(ctypes.get_last_error())


def awake_clock() -> float:
    """Seconds on a clock that stands still while the machine sleeps, for
    the limit on a tool's running (`run_tool`): QueryUnbiasedInterruptTime,
    in units of 100 ns. Windows' time.monotonic() goes on through a sleep;
    Linux's does not."""
    if sys.platform != "win32":
        return time.monotonic()
    import ctypes
    now = ctypes.c_ulonglong()
    ctypes.WinDLL("kernel32").QueryUnbiasedInterruptTime(ctypes.byref(now))
    return now.value / 1e7


RESET_CHECK_TIMED_OUT = -1         # display_resets_since's answer when its query gave no count: the run stops


def display_resets_since(t0: float, strict: bool = False) -> int:
    """Display-driver resets (Windows System event 4101, a TDR) logged since
    t0 (epoch seconds); 0 off Windows. The RX 6600 drives the display, so
    a reset means a kernel stalled the GPU past 2 s: the run stops.
    RESET_CHECK_TIMED_OUT (nonzero, so it stops a run too) when the query
    hung twice. An answer that is no count reads as none, or, under
    `strict`, as a query that hung, and so does a query that could not be
    started: `strict` is for a reading that must not take "unknown" for
    "none" (scripts/teach_legs_local.py, a leg whose launches do not
    wait)."""
    if sys.platform != "win32":
        return 0
    start = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0))
    cmd = (f"(Get-WinEvent -FilterHashtable @{{LogName='System'; Id=4101; StartTime=[datetime]'{start}'}} "
           f"-ErrorAction SilentlyContinue | Measure-Object).Count")
    for _ in range(2):                          # a query that hangs once is asked again
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                               timeout=120)
        except subprocess.TimeoutExpired:
            continue
        except OSError:
            if strict:
                continue
            raise
        answer = r.stdout.strip()
        if answer.isdigit():
            return int(answer)
        if not strict:
            return 0
    return RESET_CHECK_TIMED_OUT


def reset_reason(n: int, during: str) -> str:
    """STOP's text for display_resets_since's nonzero answer `n`."""
    if n == RESET_CHECK_TIMED_OUT:
        return f"the display-reset check gave no count twice after {during}"
    return f"{n} display-driver reset(s) (System event 4101) during {during}"


DISPLAY_CLASS = "{4d36e968-e325-11ce-bfc1-08002be10318}"       # Windows' device class of display adapters
DRIVER_CHECK_FAILED = -1           # display_driver_starts_since's answer when its query gave no count


def display_driver_starts_since(t0: float) -> int:
    """Times Windows configured or started the driver of a display adapter
    since t0 (epoch seconds): events 400 and 410 of the log
    Microsoft-Windows-Kernel-PnP/Configuration for the display class; 0
    off Windows.
    - A driver update logs both, and it ends every job on the card, each
      losing its context: on 2026-12-17 the vendor's installer replaced
      the driver under the teaching, whose tool ended with
      hipErrorLaunchFailure and no display reset.
    - A fault of the card logs none: the one of 2026-12-16 left three
      display resets and no such event.
    DRIVER_CHECK_FAILED when the query gave no count: a caller does not
    take it for a start."""
    if sys.platform != "win32":
        return 0
    start = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(t0))
    xpath = (f"*[System[(EventID=400 or EventID=410) and TimeCreated[@SystemTime>='{start}']] and "
             f"EventData[Data[@Name='ClassGuid']='{DISPLAY_CLASS}']]")
    # In PowerShell's single quotes, a single quote is written twice.
    cmd = ("(Get-WinEvent -LogName 'Microsoft-Windows-Kernel-PnP/Configuration' -FilterXPath '"
           + xpath.replace("'", "''") + "' -ErrorAction SilentlyContinue | Measure-Object).Count")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                           timeout=120)
    except (subprocess.TimeoutExpired, OSError):
        return DRIVER_CHECK_FAILED
    answer = r.stdout.strip()
    return int(answer) if answer.isdigit() else DRIVER_CHECK_FAILED


DRIVERS_KEY = rf"SYSTEM\CurrentControlSet\Control\Class\{DISPLAY_CLASS}"
DRIVER_VALUES = ("DriverDesc", "DriverVersion", "DriverDate")


def display_drivers() -> Optional[List[Dict[str, Optional[str]]]]:
    """The display adapters' drivers as Windows' registry holds them: for
    each numbered key of the display class (DRIVERS_KEY, under
    HKEY_LOCAL_MACHINE), its name and DRIVER_VALUES (None for a value it
    lacks, or a key that could not be opened). A driver update rewrites
    them. Read in process: nothing waits on another program. None off
    Windows, or when no key could be read."""
    if sys.platform != "win32":
        return None
    import winreg
    rows: List[Dict[str, Optional[str]]] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, DRIVERS_KEY) as cls:
            names = [winreg.EnumKey(cls, i) for i in range(winreg.QueryInfoKey(cls)[0])]
            for name in sorted(n for n in names if n.isdigit()):
                row: Dict[str, Optional[str]] = {"key": name}
                try:
                    with winreg.OpenKey(cls, name) as k:
                        for v in DRIVER_VALUES:
                            try:
                                row[v] = str(winreg.QueryValueEx(k, v)[0])
                            except OSError:
                                row[v] = None
                except OSError:
                    row.update({v: None for v in DRIVER_VALUES})
                rows.append(row)
    except OSError:
        return None
    return rows or None


# A part's failed end is the display driver's when Windows logged a start of
# the driver in the part's last DRIVER_WINDOW_MIN minutes: a job dies with
# its context, at the start and not hours after it (on 2026-12-17 the
# teaching's tool had ended 40 s after the first of the update's events).
DRIVER_WINDOW_MIN = 10.0
DRIVER_QUIET_MIN = 2.0            # no start for this long before the part runs again: that update's events spanned 40 s
DRIVER_ENDS_MAX = 3               # such ends in a row, with no progress of the run between them, stop it


class DriverRideout:
    """A runner's reading of a part that failed as Windows configured or
    started the display driver (`display_driver_starts_since`: a driver
    update ends every job on the card). Such an end is not the tool's:
    the part runs again once no start has been logged for
    DRIVER_QUIET_MIN minutes, unless it is the DRIVER_ENDS_MAX-th in a row
    with no progress of the run between them (the card does not come back
    by itself). The runner says which of a tool's ends may be the
    driver's (never the tool's own stops, never a display reset), and
    what stopping means for it. A tool that rides the starts out itself
    (scripts/match_local.py) is not ridden out again by its runner after
    an end that followed one of its own ride-outs, nor after its own
    stops, so no start is ridden out twice and the two counts do not
    multiply. `starts` stands in for display_driver_starts_since (the
    tests replace it). The ends are logged in out/runner.log and
    out/warnings.log."""

    def __init__(self, out: Path, starts: Optional[Callable[[float], int]] = None):
        self.out = out
        self.starts = starts or display_driver_starts_since
        self.ends, self.at = 0, None              # such ends in a row, and where the run was at the last

    def started(self, t0: float) -> int:
        """Starts logged since t0 (when the part began), or since
        DRIVER_WINDOW_MIN minutes ago when that is later. A reading that
        gave no count is DRIVER_CHECK_FAILED, which is no start."""
        return self.starts(max(t0, time.time() - DRIVER_WINDOW_MIN * 60))

    def ended(self, why: str, at, between: str) -> Optional[str]:
        """One more part failed at a start of the driver (`why`), with the
        run at `at` (the step it has taught, the part's name, the games a
        match has played): logged. The STOP text when it is the
        DRIVER_ENDS_MAX-th in a row at the same `at` (`between`: the
        progress there was none of), else None."""
        self.ends = self.ends + 1 if at == self.at else 1
        self.at = at
        halt = self.ends >= DRIVER_ENDS_MAX
        log(self.out, f"{why}: such a start ends every job on the card, so this end is not the tool's, "
                      + (f"but it is the end number {self.ends} in a row with no {between} between them: the part "
                         f"does not run again" if halt else "and the part runs again"))
        log(self.out, why, name="warnings.log")
        if halt:
            return (f"{self.ends} parts in a row failed at a start of the display driver with no {between} between "
                    f"them (the last: {why}): the card does not come back by itself")
        return None

    def settle(self, quiet_s: float, poll_s: float, stop_asked: Callable[[], Optional[str]]) -> Optional[str]:
        """Waits until no start has been logged for quiet_s seconds, reading
        the starts every poll_s (a reading that gives no count is not
        waited on): None then, or the reason `stop_asked` names first."""
        while self.starts(time.time() - quiet_s) > 0:
            why = stop_asked()
            if why:
                return why
            time.sleep(poll_s)
        return None


def stage_c_unfinished(sc: Path) -> Optional[str]:
    """Why stage C's out `sc` is not a finished run (no ALL_DONE, a STOP, a
    failed part), or None. P and the rounds start only on a finished one:
    stage C writes its verdict even when it stops early."""
    if (sc / "STOP").exists():
        return f"stage C holds a STOP ({sc / 'STOP'})"
    failed = sorted(p.name for p in sc.glob("*.failed"))
    if failed:
        return f"stage C has failed parts ({', '.join(failed)})"
    if not (sc / "ALL_DONE").exists():
        return f"stage C has not finished ({sc / 'ALL_DONE'} is missing)"
    return None


def require_visible_gpu() -> None:
    """Refuses to go on unless the GPU is picked: on this machine device 0
    is the iGPU, which the gfx1032 wheel has no kernels for."""
    if "HIP_VISIBLE_DEVICES" not in os.environ and "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise SystemExit("set HIP_VISIBLE_DEVICES to the GPU's index (1 for the RX 6600 here: device 0 is the iGPU)")


def default_tools_python(repo: Path = REPO) -> str:
    """The repository's .venv, whose CPU torch is faster than the ROCm
    build's; this interpreter when there is none."""
    venv = repo / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    return str(venv) if venv.exists() else sys.executable


def reference_flags(side: str, python: str, repo: Path = REPO) -> List[str]:
    """`tools/reference_player.py --flags side`, split: the reference's
    label, checkpoint, memory slots and decode in run_elo_batch's flags."""
    r = subprocess.run([python, "tools/reference_player.py", "--flags", side], cwd=repo,
                       capture_output=True, text=True, check=True)
    return r.stdout.split()


def kill_tree(p: subprocess.Popen, grace_s: float = 10.0) -> None:
    """Ends `p` and every process under it. On Windows a venv's python.exe is
    a launcher that starts the interpreter as its child, so killing `p` alone
    would leave the tool (run_elo_batch, its servers and its workers)
    running. Each process is terminated, and what is left after grace_s is
    killed; without psutil, `taskkill /T /F` on Windows, `p` alone elsewhere."""
    try:
        import psutil
    except ImportError:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, timeout=120)
        p.kill()
        p.wait()
        return
    try:
        root = psutil.Process(p.pid)
        procs = [root] + root.children(recursive=True)     # listed before the root goes
    except psutil.NoSuchProcess:
        procs = []
    for q in procs:
        try:
            q.terminate()
        except psutil.NoSuchProcess:
            pass
    _gone, alive = psutil.wait_procs(procs, timeout=grace_s)
    for q in alive:
        try:
            q.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=grace_s)
    p.wait()


class ToolStopped(Exception):
    """run_tool's poll named a reason to stop: the tool was killed."""


# The RX 6600 faults (a launch failure and a display reset) when the pg
# tools' kernels run unserialized, and runs them clean serialized
# (training/metrics/pg_fp16_20261030, "After the reboot"). So every tool
# runs with SERIALIZE_ENV, except the match drivers below: their inference
# server ran stage 1's 13 h unserialized without a fault.
SERIALIZE_ENV = {"AMD_SERIALIZE_KERNEL": "3"}
UNSERIALIZED_TOOLS = frozenset({"tools/run_elo_batch.py", "scripts/selfplay_t1_local.py", "scripts/match_local.py",
                                "scripts/simple_loop_play.py"})
# A tool that looks for the axes of many small matrices at a time (wesnoth_ai/soap_after_adam.py): numpy's linear
# algebra keeps to the thread that calls it there.
ONE_THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1"}
ONE_THREAD_TOOLS = frozenset({"tools/critic.py"})
# The fault needs the copies between the host and the card to go unwaited:
# with a wait at each copy and nowhere else, the walk that faults ran clean
# (training/metrics/wait_cause_20261216). A serialized tool whose command
# carries WAIT_COPIES_ONLY runs with COPIES_WAIT_ENV in SERIALIZE_ENV's
# place: a launch does not wait, and the runtime waits for everything queued
# before each copy command and again after it, whatever its direction (that
# README, "The runtime's source").
COPIES_WAIT_ENV = {"AMD_SERIALIZE_COPY": "3"}
WAIT_COPIES_ONLY = "--wait-copies-only"
# The copies in the kernels' queue (training/metrics/no_drain_20261219; the
# run's legs since departure 16): with PAL_DISABLE_SDMA=1 the runtime
# makes no copy engine, so every copy between the host and the card is made in
# the kernels' own queue between two barriers, and no command waits for the
# queue; wesnoth_ai/host_copy.py drains it before each read from the card. A
# serialized tool whose command carries COPIES_IN_QUEUE runs with
# COPIES_IN_QUEUE_ENV in SERIALIZE_ENV's place.
COPIES_IN_QUEUE_ENV = {"PAL_DISABLE_SDMA": "1"}
COPIES_IN_QUEUE = "--copies-in-queue"
UNWAITED_LAUNCHES = (WAIT_COPIES_ONLY, COPIES_IN_QUEUE)    # a tool given either: its launches do not wait
# The runtime's settings a tool under COPIES_IN_QUEUE holds exactly the
# mode's of, as the speed check measured it: the waits, the copy engine,
# direct dispatch (which changes where a command waits: wesnoth_ai/
# host_copy.py), and the runtime's own logging, which writes at each call.
RUNTIME_MODE_SETTINGS = ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY", "PAL_DISABLE_SDMA", "HIP_LAUNCH_BLOCKING",
                         "AMD_DIRECT_DISPATCH", "AMD_LOG_LEVEL", "AMD_LOG_MASK", "AMD_LOG_LEVEL_FILE")


def tool_waits(env: dict) -> str:
    """What the tool run in `env` waits for, in the log's words."""
    for words, waits in (("serialized", SERIALIZE_ENV), ("copies waited for", COPIES_WAIT_ENV),
                         ("copies in the kernels' queue", COPIES_IN_QUEUE_ENV)):
        if all(env.get(k) == v for k, v in waits.items()):
            return words
    return "unserialized"


def put_in_place(part: Path, path: Path) -> None:
    """The finished file `part` under the name `path`: its bytes are on the
    disk before the name is, so that a power cut leaves no torn file there."""
    with open(part, "r+b") as f:
        os.fsync(f.fileno())
    os.replace(part, path)


def tool_env(cmd: List[str], serialize: Optional[bool] = None) -> dict:
    """The environment a tool runs in: this process's, with the waits the
    tool is to have and no other. `serialize` None: serialized unless
    cmd[0] is in UNSERIALIZED_TOOLS. A serialized tool gets SERIALIZE_ENV,
    or COPIES_WAIT_ENV when its own arguments (before any `--`) carry
    WAIT_COPIES_ONLY, or COPIES_IN_QUEUE_ENV when they carry
    COPIES_IN_QUEUE (ValueError for both); an unserialized one gets
    none. One in ONE_THREAD_TOOLS gets ONE_THREAD_ENV besides."""
    if serialize is None:
        serialize = not cmd or cmd[0] not in UNSERIALIZED_TOOLS
    own = cmd[:cmd.index("--")] if "--" in cmd else cmd
    if all(flag in own for flag in UNWAITED_LAUNCHES):
        raise ValueError(f"{' and '.join(UNWAITED_LAUNCHES)} are two ways of waiting: one at a time")
    waits = ({} if not serialize else COPIES_WAIT_ENV if WAIT_COPIES_ONLY in own
             else COPIES_IN_QUEUE_ENV if COPIES_IN_QUEUE in own else SERIALIZE_ENV)
    env = dict(os.environ)
    for k in (*SERIALIZE_ENV, *COPIES_WAIT_ENV, *COPIES_IN_QUEUE_ENV):
        env.pop(k, None)
    env.update(waits)
    if cmd and cmd[0] in ONE_THREAD_TOOLS:
        env.update(ONE_THREAD_ENV)
    return env


def copies_in_queue_refusal(env, torch_module=None) -> Optional[str]:
    """Why a start under --copies-in-queue must not go on, or None: the
    runtime reads its settings once, so `env` must hold the mode's exactly
    of RUNTIME_MODE_SETTINGS, the settings the speed check refuses a take
    beside (PAL_DISABLE_SDMA=1; neither the copies' wait nor the launches',
    nor direct dispatch nor the runtime's log), and the device's runtime
    must not have started under another (`torch_module`: torch, when it is
    loaded already)."""
    held = {k: env.get(k) for k in RUNTIME_MODE_SETTINGS if env.get(k)}
    if held != COPIES_IN_QUEUE_ENV:
        return f"{COPIES_IN_QUEUE}: the runtime's settings are {held}, not {COPIES_IN_QUEUE_ENV} alone"
    if torch_module is not None and torch_module.cuda.is_initialized():
        return f"{COPIES_IN_QUEUE}: the device's runtime started before its settings were made"
    return None


def code_version(cwd: Path = REPO) -> str:
    """The commit a tool runs from cwd, "+dirty" when tracked files differ
    from it; "unknown" without git."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True,
                              text=True, timeout=30).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "-uno"], cwd=cwd, capture_output=True,
                               text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return (head or "unknown") + ("+dirty" if dirty else "")


def write_stop(out: Path, why: str) -> None:
    """`why` in the STOP file of `out`, for a stop that a plain restart must
    not ignore. What stands there already stays above it, be it an empty file
    that a person wrote since the last look. The words between tell it from
    the run's own, which scripts/move_pin.py may remove."""
    stop = out / "STOP"
    before = "\nA STOP stood here when the run wrote: " if stop.exists() else ""
    with open(stop, "a", encoding="utf-8") as f:
        f.write(f"{before}{why}\n")


# The tools started before their turn, by run and name: what each was asked to do, and its process.
_early: Dict[Tuple[str, str], Tuple[tuple, subprocess.Popen]] = {}
GIVE_WAY = 25       # s: a tool started early starts its own processes only then (tools/early.py); a part takes two minutes at least


def start_early(out: Path, name: str, cmd: List[str], log_name: str, python: str, *, cwd: Path = REPO,
                serialize: Optional[bool] = None) -> None:
    """Starts the tool that run_tool will be asked for under `name`, while
    the one before it still runs. It makes ready what needs neither the card
    nor what that one is going to write, and waits (tools/early.py: only for
    a tool that calls `wait_for_turn`; any other would just run). run_tool
    gives it the word; asked for anything else under that name, or finding
    it ended, it starts the tool as ever."""
    full = [python, "-u"] + cmd
    with open_appending(out / log_name) as f:
        f.write(f"\n---- {time.strftime('%Y-%m-%d %H:%M:%S')} started early: {' '.join(full)}\n")
        f.flush()
        p = subprocess.Popen(full, cwd=cwd, stdin=subprocess.PIPE, stdout=f, stderr=subprocess.STDOUT,
                             env={**tool_env(cmd, serialize), EARLY: str(GIVE_WAY)})
    left = _early.pop((str(out), name), None)
    _early[str(out), name] = ((full, cwd, serialize), p)
    if left is not None:
        kill_tree(left[1])


def _given_the_word(out: Path, name: str, asked: tuple) -> Optional[subprocess.Popen]:
    """The tool that waits under `name` for just what is `asked`, on its way
    now; None without one, and one asked for something else is ended."""
    of, p = _early.pop((str(out), name), (None, None))
    if p is None:
        return None
    if of == asked and p.poll() is None:
        try:
            p.stdin.write(b"\n")
            p.stdin.close()
            return p
        except OSError:
            pass                                   # it ended just now
    kill_tree(p)
    return None


def end_early(out: Path) -> None:
    """Ends the tools of the run in `out` that still wait for their turn."""
    for key in [k for k in _early if k[0] == str(out)]:
        kill_tree(_early.pop(key)[1])


def run_tool(out: Path, name: str, cmd: List[str], log_name: str, timeout_min: float, python: str, *,
             poll: Optional[Callable[[], Optional[str]]] = None, poll_s: float = 60.0,
             cwd: Path = REPO, serialize: Optional[bool] = None) -> int:
    """One tool to its end or its cut, its output appended to out/log_name:
    its exit status, 124 when cut after timeout_min of its running (a night
    that the machine slept is not in them). Given `poll`, it is asked
    every poll_s seconds while the tool runs; when it returns a reason, the
    tool is killed and ToolStopped(reason) raised, unless the tool ended by
    itself while the poll was asked: its status is then returned, so that a
    failure is not taken for a stop and the tool run again as it was. A cut
    or a stop kills the tool's whole process tree (kill_tree), and so does
    anything else that leaves this function while the tool runs (an error
    of the poll's, an interruption): no tool is left running unwatched,
    for a restart to start a second beside it. The tool's environment is
    `tool_env(cmd, serialize)`; the step's log line names the commit it runs
    and what it waits for (`tool_waits`). One that waits for this turn
    (`start_early`) is given the word in place of a new start."""
    full = [python, "-u"] + cmd
    env = tool_env(cmd, serialize)
    with open_appending(out / log_name) as f:
        f.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(full)}\n")
        f.flush()
        early = _given_the_word(out, name, (full, cwd, serialize))
        p = early or subprocess.Popen(full, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env)
        deadline = awake_clock() + timeout_min * 60
        try:
            log(out, f"{name}: {' '.join(cmd[:2])} ... (cut at {timeout_min:.0f} min, {log_name}; "
                     f"code {code_version(cwd)}, {tool_waits(env)}{', started early' if early else ''})")
            while True:
                left = deadline - awake_clock()
                if left <= 0:
                    log(out, f"{name}: past {timeout_min:.0f} min, cut")
                    kill_tree(p)
                    return 124
                try:
                    return p.wait(timeout=left if poll is None else min(left, poll_s))
                except subprocess.TimeoutExpired:
                    why = poll() if poll is not None and awake_clock() < deadline else None
                    if why:
                        rc = p.poll()
                        if rc is not None:
                            return rc
                        log(out, f"{name}: {why}: stopped")
                        kill_tree(p)
                        raise ToolStopped(why)
        finally:
            if p.poll() is None:                # an error of the poll's or of the log's, an interruption
                kill_tree(p)


SETTLE_S = 10.0                    # between the two readings that hold a tool's start back


def run_match(out: Path, name: str, cmd: List[str], log_name: str, timeout_min: float, python: str, *,
              poll: Optional[Callable[[], Optional[str]]] = None, gpu_yield=None,
              poll_s: float = 60.0, cwd: Path = REPO, runner: Callable[..., int] = None,
              while_waiting: Optional[Callable[[], Optional[str]]] = None) -> int:
    """run_tool for a tool that resumes in its directory when run again (a
    match, the teaching, the loop's pass). With `gpu_yield`
    (gpu_yield.GpuYield), the GPU use of every process outside this one's
    tree is read before the tool starts and at each poll. The tool does
    not start while the GPU is the user's (read twice, a few seconds apart:
    a tool that has just ended may not have left the counters yet). When
    their programs take it, the tool is stopped, the run waits until they
    have been quiet for the policy's minutes, and the same command runs
    again, losing only what the tool had not saved (a match's games in
    flight, a pass's groups since its partial save). A stop for `poll`'s
    reason raises ToolStopped as run_tool does. `while_waiting` is asked at each
    sample of a wait (`poll` when it is not given): a reason it returns
    ends the wait with ToolStopped. `runner` stands in for run_tool (the
    scripts pass their own name for it, which their tests replace)."""
    runner = runner or run_tool
    if gpu_yield is None:
        return runner(out, name, cmd, log_name, timeout_min, python, poll=poll, poll_s=poll_s, cwd=cwd)
    from scripts.gpu_yield import tree_pids
    yielded: List[str] = []

    def own() -> set:
        return tree_pids(os.getpid())

    def watch() -> Optional[str]:
        why = poll() if poll is not None else None
        if why:
            return why
        busy = gpu_yield.step_aside(own())
        if busy:
            yielded.append(busy)
            return f"the GPU yielded to the user ({busy})"
        return None

    busy = gpu_yield.busy_now(own())
    if busy:
        time.sleep(min(poll_s, SETTLE_S))
        busy = gpu_yield.busy_now(own())
    if busy:
        log(out, f"{name}: not started, the GPU is the user's ({busy}): waiting")
    while True:
        if busy:
            t0 = time.monotonic()
            why = gpu_yield.wait_until_quiet(own, every_s=poll_s, log=lambda m: log(out, f"{name}: {m}"),
                                             stop=while_waiting if while_waiting is not None else poll)
            if why:
                log(out, f"{name}: {why}: stopped while waiting for the GPU")
                raise ToolStopped(why)
            log(out, f"{name}: the GPU has been quiet for {gpu_yield.quiet_s / 60:.0f} min after "
                     f"{(time.monotonic() - t0) / 60:.0f} min of waiting: the tool runs")
        yielded.clear()
        try:
            return runner(out, name, cmd, log_name, timeout_min, python, poll=watch, poll_s=poll_s, cwd=cwd)
        except ToolStopped:
            if not yielded:
                raise
        busy = yielded[-1]


class WatchedRunner:
    """`runner` (run_tool, or a stand-in) with the display resets logged
    while its tool runs counted in `n`, over every start of the tool and
    whatever ends it (RESET_CHECK_TIMED_OUT when a reading failed). It is
    the runner to give run_match when a part's resets stop a run: a reset
    while the part waits for the card is not its tool's, since the user's
    programs have the card then."""

    def __init__(self, runner: Callable[..., int], resets: Callable[[float], int]):
        self.runner, self.resets, self.n = runner, resets, 0

    def __call__(self, out: Path, name: str, cmd: List[str], log_name: str, timeout_min: float, python: str,
                 **kw) -> int:
        t0 = time.time()
        try:
            return self.runner(out, name, cmd, log_name, timeout_min, python, **kw)
        finally:
            self.n = self.n or self.resets(t0)


class Stopped(Exception):
    """A run ends here: a STOP file, or a display reset during a step."""


# A match's time budget is its cut less this: the games in flight when the
# budget ends drain before the cut (a game took about 80 s at 96 workers,
# stage 1's 5,000 in 4,103-4,170 s). run_elo_batch's own default budget, 55
# min, would stop a match of more than about 3,000 games short.
MATCH_DRAIN_MIN = 15
MATCH_SHORT = (1, 3, 124)       # a failed game, the time budget, the cut: run_elo_batch resumes from games on disk


class Steps:
    """A resumable run's parts in `out` (module docstring). `runner` stands
    in for run_tool and `resets` for display_resets_since (their tests
    replace both); GPU steps run on `py`, CPU steps on `tools_py`."""

    def __init__(self, out: Path, py: str, tools_py: str, runner: Callable[..., int] = None,
                 resets: Callable[[float], int] = None):
        self.out, self.py, self.tools_py = Path(out), py, tools_py
        self.runner = runner or run_tool
        self.resets = resets or display_resets_since
        self.state: List[str] = []

    def done(self, part: str) -> bool:
        return (self.out / f"{part}.done").exists()

    def failed_before(self, part: str) -> Optional[str]:
        f = self.out / f"{part}.failed"
        return f.read_text(encoding="utf-8").strip() if f.exists() else None

    def mark(self, part: str, why: Optional[str] = None) -> None:
        name = f"{part}.failed" if why else f"{part}.done"
        (self.out / name).write_text((why or time.strftime("%Y-%m-%d %H:%M:%S")) + "\n", encoding="utf-8")
        self.state.append(f"{part}: {'FAILED, ' + why if why else 'done'};")

    def skip(self, part: str) -> bool:
        """True when `part` is done or failed at an earlier start."""
        if self.done(part):
            self.state.append(f"{part}: done;")
            return True
        why = self.failed_before(part)
        if why:
            self.state.append(f"{part}: FAILED at an earlier start, {why};")
            return True
        return False

    def check_stop(self, before: str) -> None:
        if (self.out / "STOP").exists():
            raise Stopped(f"STOP found before {before}")

    def step(self, name: str, cmd: List[str], log_name: str, cut_min: float, gpu: bool = True,
             out: Optional[Path] = None) -> int:
        """One tool to its end or its cut, its output in `out`/log_name (out:
        the run's by default); after a GPU step, a display reset writes STOP
        in the run's directory and raises Stopped."""
        t0 = time.time()
        rc = self.runner(out or self.out, name, cmd, log_name, cut_min, self.py if gpu else self.tools_py)
        if gpu:
            n = self.resets(t0)
            if n:
                why = reset_reason(n, name)
                if rc == 0:                     # its product may be whole: the lead decides, never a plain rerun
                    why += f"; {name} returned 0, so check its product before running it again"
                write_stop(self.out, why)
                raise Stopped(why)
        return rc

    def play_match(self, name: str, cmd: List[str], log_name: str, cut_min: float,
                   out: Optional[Path] = None) -> int:
        """A run_elo_batch match (cmd) as a GPU step, its time budget the cut
        less MATCH_DRAIN_MIN, played again once when it ends short
        (MATCH_SHORT), as scripts/match_local.py plays one: the last exit
        status."""
        argv = [*cmd, "--time-budget-min", f"{cut_min - MATCH_DRAIN_MIN:g}"]
        rc = self.step(name, argv, log_name, cut_min, out=out)
        if rc in MATCH_SHORT:
            log(self.out, f"{name}: ended rc={rc}, short: played again once from the games on disk")
            rc = self.step(f"{name} again", argv, log_name, cut_min, out=out)
        return rc
