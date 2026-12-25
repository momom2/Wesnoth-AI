"""loop_trial.py: one round of the simple loop at the larger network's size, at a stop of the teaching, then the run
again. README.md beside this file registers it; the departure is in docs/large_network_prereg_20261204.md.

    <.venv python> loop_trial.py <teaching folder> <step> <pinned worktree> <its commit> <new commit> <out, new>

Started outside any session before the leg's match at <step>, from a clean checkout of <new commit>:

1. It writes a STOP in the teaching's folder once that match has started, so the legs' runner ends after it.
2. The chain's own command for the network's own games (chain_20261207.py, `own_games`) runs in <out>/loop for one
   round, from the average of the weights that played the match. Its first match is marked done: the teaching has just
   played it. Its one past self is the average that played the leg's match before, so that two networks of this size
   are on the card at once.
3. The loop's own pass runs three more times on two games of that round: waiting at each launch, in the mode that
   waits for no copy, waiting at each launch again. Their gradients are compared.
4. The pinned worktree goes to <new commit> and the run's task starts (scripts/move_pin.py, `go_on`), whatever came
   of 2 and 3.

The teaching runs in the same mode as the loop's pass. So a fault here, a display reset, or a gradient of the mode's
own writes LAUNCH_WAIT in the teaching's folder; and while 2 and 3 run, LEG_OPEN stands there in place of the STOP:
if the machine goes down, the run's own task starts the run at the sign-in, from <its commit>, and that file makes it
wait at each launch. The trial's programs step aside for the user's as the run's do. They end after MOST_HOURS or
MOST_WAIT_MIN of waiting for the card, or when someone writes a STOP in the teaching's folder; only then does the run
stay stopped.

<out>: loop/ (the loop's own folder), takes/, card.jsonl (the card's memory every SAMPLE_S seconds), result.json.
Exit status: move_pin.py's (0: the run goes on from the new commit), 1 when refused or when another STOP stood.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from scripts import move_pin  # noqa: E402
from scripts.gpu_yield import GpuYield, card_adapter, gpu_memory, parse_memory, tree_pids  # noqa: E402
from scripts.local_machine import (  # noqa: E402
    COPIES_IN_QUEUE, display_resets_since, keep_awake, kill_tree, reset_reason, run_match, run_tool,
)
from scripts.unwaited import LAUNCH_WAIT, LEG_OPEN  # noqa: E402
from scripts.windows_api import counter_lines  # noqa: E402
from tools.eval_provenance import file_sha256  # noqa: E402
from training.metrics.large_network_20261204 import chain_20261207 as chain  # noqa: E402

MOST_HOURS = 5.0                  # by the clock, for the round and the takes: about 2.5 are expected
# On end: twice the quiet time a tool waits for before it goes on. The loop needs more of the card than the teaching
# (OWN_MB against TEACH_MB in chain_20261207.py), so it may wait where the teaching would go on.
MOST_WAIT_MIN = 20.0
SAMPLE_S = 5.0
SETTLE_S = 5.0                    # after the last tool: Windows logs a reset once the card has not answered for 2 s
CARD_MB, SPARE_MB = 8176, 500     # the card, and what the levels leave free (chain_20261207.py)
FULL_MB = CARD_MB - 150           # from here on, what does not fit may have gone to main memory
# The one parameter whose gradient the card has not repeated to the bit (pause_f_20261219/README.md, "Its reading, by
# its rule"), and how far apart two takes of a parameter may be, as a share of its size, to be a rounding's doing.
TOKEN_ROW, ROUNDING = "encoder.end_turn_token", 1e-3
SHARED = (r"\GPU Process Memory(*)\Shared Usage",)
PART = re.compile(r"^(\S+ \S+) round 1 (games \(self\)|games \(past\)|pass|step)[^:]*: "
                  r"(?:(?:tools|scripts)/|(not started, the GPU|the GPU yielded))")
WAITS = re.compile(r"(\S+ \S+) .*?: (?:not started, the GPU|the GPU (?:yielded|is in use again))")
say = move_pin.say


def when(stamp: str) -> float:
    return time.mktime(time.strptime(stamp, "%Y-%m-%d %H:%M:%S"))


def waited_min(log: Path) -> float:
    """For how many minutes the tool that writes `log` has waited for the card on end: 0 while it runs. A wait writes
    nothing but the lines of WAITS until its tool starts again."""
    since = time.time()
    for line in reversed(log.read_text(encoding="utf-8", errors="replace").splitlines() if log.exists() else []):
        waits = WAITS.match(line)
        if waits is None:
            break
        since = when(waits.group(1))
    return (time.time() - since) / 60


def card(own) -> Optional[Dict]:
    """What the processes `own` and the others hold of the card, and what `own` hold of main memory for it, in MB."""
    adapters, held = gpu_memory()
    name = card_adapter(adapters)
    if name is None:
        return None
    mine = {pid: mb for (a, pid), mb in held.items() if a == name and pid in own and mb > 0}
    shared = parse_memory(counter_lines(SHARED, 60.0) or "")[1]
    return {"own_mb": round(sum(mine.values())), "others_mb": round(adapters[name] - sum(mine.values())),
            "own_shared_mb": round(sum(mb for (a, pid), mb in shared.items() if a == name and pid in own)),
            "by_process": {pid: round(mb) for pid, mb in sorted(mine.items())}}


class Trial(chain.Chain):
    """The chain's step 7 on <out>/loop for one round, the card's memory read while it runs."""

    def __init__(self, out: Path, over: Callable[[], Optional[str]]):
        super().__init__(out)
        self.over = over

    def run(self, part: str, python: str, cmd: List[str], env: Optional[dict] = None) -> int:
        with open(self.out / "loop.log", "a", encoding="utf-8") as f, \
                open(self.out / "card.jsonl", "a", encoding="utf-8") as rows:
            p = subprocess.Popen([python, "-u", *cmd, "--max-rounds", "1"], cwd=REPO, stdout=f,
                                 stderr=subprocess.STDOUT)
            try:
                while True:
                    try:
                        return p.wait(timeout=SAMPLE_S)
                    except subprocess.TimeoutExpired:
                        pass
                    why = self.over()
                    if why:
                        say(f"{why}: the round is cut")
                        return 124
                    row = card(tree_pids(p.pid))
                    if row is not None:
                        rows.write(json.dumps({"t": round(time.time()), **row}) + "\n")
                        rows.flush()
            finally:
                if p.poll() is None:
                    kill_tree(p)


def one_round(teaching: Path, step: int, out: Path, over: Callable[[], Optional[str]]) -> int:
    """The loop's folder as its start and its first match would leave it, then the chain's own command."""
    legs = json.loads((teaching / "legs.json").read_text(encoding="utf-8"))
    if legs[-1]["step"] != step or not legs[-1].get("complete"):
        raise RuntimeError(f"the match at step {step} has no complete result")
    if any(line.get("weights") != f"the {chain.MATCH_AVERAGE} average" for line in legs[-2:]):
        raise RuntimeError("the last two matches were not both played by the average")
    loop, first = out / "loop", out / "loop" / "round_0000"
    first.mkdir(parents=True)
    shutil.copyfile(legs[-1]["checkpoint"], first / "pi.pt")
    past = Path(legs[-2]["checkpoint"])
    (loop / "pool.json").write_text(json.dumps([{"step": 0, "checkpoint": str(past), "sha256": file_sha256(past)}]),
                                    encoding="utf-8")
    for part in ("r0000_step", "m0000_match"):
        (loop / f"{part}.done").write_text("made by loop_trial.py\n", encoding="utf-8")
    view = out / "teaching_as_ended"                # own_games() starts once the teaching has ended
    view.mkdir()
    shutil.copyfile(teaching / "legs.json", view / "legs.json")
    (view / "ENDED").write_text("for loop_trial.py\n", encoding="utf-8")
    chain.TEACH, chain.BIG_LOOP = view, loop
    return Trial(out, over).own_games()


def takes(out: Path, over: Callable[[], Optional[str]]) -> Dict:
    """The loop's own pass on two games of the round, three times over."""
    text = (out / "loop" / "round_0001.log").read_text(encoding="utf-8", errors="replace")
    ran = [line for line in text.splitlines() if line.startswith("==== ") and "tools/pg_game_pass.py" in line][-1]
    cmd = ran[ran.index("tools/pg_game_pass.py"):].split(" ")
    python = ran[:ran.index(" -u ")].split(" ")[-1]
    cmd = [a for a in cmd if a != COPIES_IN_QUEUE] + ["--limit-games", "2"]
    folder = out / "takes"
    folder.mkdir()
    rows = {}
    for name, flags in (("waits_1", []), ("in_queue", [COPIES_IN_QUEUE]), ("waits_2", [])):
        cmd[cmd.index("--out") + 1] = str(folder / f"{name}.pt")
        t0 = time.time()
        rc = run_match(folder, name, [*cmd, *flags], f"{name}.log", 30.0, python, poll=over, runner=run_tool,
                       gpu_yield=GpuYield(threshold=25.0, memory_mb=float(chain.OWN_MB)))
        rows[name] = {"rc": rc, "seconds": round(time.time() - t0)}
        if rc != 0:
            break
    return rows


def compared(folder: Path) -> Dict:
    """The mode's gradient and the second serialized one, each against the first serialized one."""
    import torch

    def load(name: str):
        return (torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)["total"],
                json.loads((folder / f"{name}.json").read_text(encoding="utf-8")))

    first, reading = load("waits_1")
    # What the forward alone gives: the same to the bit in every take, or the mode computes something else.
    sums = ("decisions", "game_sides", "replay", "value", "weight")
    out: Dict = {"decisions": reading["decisions"], "parameters": len(first)}
    for name in ("waits_2", "in_queue"):
        grad, again = load(name)
        apart = {n: float((grad[n].double() - a.double()).norm() / max(float(a.double().norm()), 1e-300))
                 for n, a in first.items() if not torch.equal(a, grad[n])}
        out[name] = {"sums_same": all(reading[k] == again[k] for k in sums), "apart": apart}
    return {**out, "verdict": verdict(out["waits_2"], out["in_queue"])}


def verdict(waits: Dict, mode: Dict) -> str:
    """The mode's take against the first serialized one, `waits` being the second serialized one against it. SAME: the
    sums and every parameter to the bit, but for TOKEN_ROW and what the serialized takes do not repeat either, by a
    rounding at most (ROUNDING)."""
    let_off = set(waits["apart"]) | {TOKEN_ROW}
    same = mode["sums_same"] and all(name in let_off and share <= ROUNDING for name, share in mode["apart"].items())
    return "SAME" if same else "OTHER"


def parts(out: Path) -> Dict:
    """Each part of the round, and `waiting` for the card: its minutes by the loop's log, and the card's memory over
    them."""
    lines = (out / "loop" / "runner.log").read_text(encoding="utf-8", errors="replace").splitlines()
    marks = [(when(m.group(1)), "waiting" if m.group(3) else m.group(2)) for m in map(PART.match, lines) if m]
    if not marks:
        return {}
    card_rows = [json.loads(x) for x in (out / "card.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    ends = [when(ln[:19]) for ln in lines if re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ", ln)]
    marks.append((max(ends + [r["t"] for r in card_rows]) + 1, "end"))          # a round that was cut logs no end
    got: Dict[str, Dict] = {}
    for (t0, name), (t1, _) in zip(marks, marks[1:]):
        rows = [r for r in card_rows if t0 <= r["t"] < t1]
        g = got.setdefault(name, {"starts": 0, "minutes": 0.0, "own_mb": 0, "own_shared_mb": 0, "card_mb": 0,
                                  "others_mb": [10 ** 6, 0]})
        g["starts"] += 1
        g["minutes"] = round(g["minutes"] + (t1 - t0) / 60, 1)
        for r in rows:
            g["own_mb"] = max(g["own_mb"], r["own_mb"])
            g["own_shared_mb"] = max(g["own_shared_mb"], r["own_shared_mb"])
            g["card_mb"] = max(g["card_mb"], r["own_mb"] + r["others_mb"])
            g["others_mb"] = [min(g["others_mb"][0], r["others_mb"]), max(g["others_mb"][1], r["others_mb"])]
    return got


def wait_for_launches(teaching: Path, why: str) -> None:
    say(f"{LAUNCH_WAIT} for the teaching:", why)
    with open(teaching / LAUNCH_WAIT, "a", encoding="utf-8") as f:
        f.write(f"loop_trial.py, {time.strftime('%Y-%m-%d %H:%M:%S')}: {why}\n")


def trial(teaching: Path, step: int, out: Path) -> None:
    result: Dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S")}
    end = time.time() + MOST_HOURS * 3600

    def over() -> Optional[str]:
        if (teaching / "STOP").exists():
            return "a STOP stands in the teaching's folder"
        if any(waited_min(out / part / "runner.log") > MOST_WAIT_MIN for part in ("loop", "takes")):
            return f"past {MOST_WAIT_MIN:g} minutes of waiting for the card on end"
        return f"past {MOST_HOURS:g} hours" if time.time() > end else None

    def write(**more) -> None:
        result.update(more)
        (out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    rc = one_round(teaching, step, out, over)
    say(f"the round ended rc={rc}")
    write(round_rc=rc)
    fault = out / "loop" / LAUNCH_WAIT
    if fault.exists():
        wait_for_launches(teaching, "the loop's own: " + fault.read_text(encoding="utf-8").strip()[:600])
    elif (out / "loop" / LEG_OPEN).exists():
        wait_for_launches(teaching, "the loop's pass was cut while its launches did not wait")
    done = out / "loop" / "progress.jsonl"
    write(parts=parts(out),
          round=json.loads(done.read_text(encoding="utf-8").splitlines()[0]) if done.exists() else None)
    peak = max((p["own_mb"] for p in result["parts"].values()), default=0)
    if peak:
        write(peak_mb=peak, level_mb=(CARD_MB - peak - SPARE_MB) // 100 * 100,
              peak_is_a_floor=any(p["card_mb"] >= FULL_MB for p in result["parts"].values()))
    if rc != 0 or fault.exists():
        return
    rows = takes(out, over)
    write(takes=rows)
    say("the takes:", json.dumps(rows))
    if any(row["rc"] for row in rows.values()):
        wait_for_launches(teaching, f"a take of the loop's pass failed or was cut: {json.dumps(rows)}")
    else:
        write(compared=compared(out / "takes"))
        say("the mode's gradient against the serialized one:", result["compared"]["verdict"])
        if result["compared"]["verdict"] != "SAME":
            wait_for_launches(teaching, "the loop's pass gives another gradient in the mode than waiting")
    write(ended=time.strftime("%Y-%m-%d %H:%M:%S"))


def hold(teaching: Path, step: int, new: str, out: Path) -> None:
    """The trial, between the run's end and its restart, or why there is none."""
    mark = teaching / LEG_OPEN
    stands = [name for name in (LAUNCH_WAIT, LEG_OPEN) if (teaching / name).exists()]
    if move_pin.not_to_remove(teaching, going_back=False):
        stands.append("a STOP that is not this program's")
    if not move_pin.at(REPO, new):
        stands.append(f"this checkout is no longer the clean {new}")
    if stands:
        say("no trial:", ", ".join(stands))
        return
    began = time.time()
    mark.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\nloop_trial.py\n", encoding="utf-8")
    (teaching / "STOP").unlink(missing_ok=True)
    try:
        trial(teaching, step, out)
    finally:
        time.sleep(SETTLE_S)
        resets = display_resets_since(began, strict=True)       # no answer counts as one: the pass ran in the mode
        if resets:
            wait_for_launches(teaching, reset_reason(resets, "the trial"))
        mark.unlink()


def started(teaching: Path, step: int) -> bool:
    """Whether the runner's log holds the line of the match's start (run_tool's; a wait for the card has another)."""
    return f"match at step {step}: scripts/" in move_pin.tail(teaching / "runner.log")


def stop_after_match(teaching: Path, step: int, text: str) -> bool:
    """The STOP, once the match has started, so that the legs' runner ends after it. False when another one stands."""
    stop = teaching / "STOP"
    while not move_pin.wait(lambda: stop.exists() or started(teaching, step), move_pin.SAY_S):
        pass
    try:
        with open(stop, "x", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
    except FileExistsError:
        say("a STOP that is not this program's stands: no trial, and nothing is touched")
        return False
    say(f"the match at step {step} has started: STOP written")
    return True


def refused(worktree: Path, old: str, new: str, teaching: Path, step: int, out: Path) -> Optional[str]:
    if out.exists() and any(out.iterdir()):
        return f"{out} is not empty"
    if started(teaching, step):
        return f"the match at step {step} has started already"
    if not move_pin.at(REPO, new):
        return f"this checkout is not the clean {new}"
    return move_pin.refusal(worktree, old, new, teaching, legs_end=True)


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")       # no character of an error's may stop the run's restart
    teaching, step, worktree, old, new, out = (Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4],
                                               sys.argv[5], Path(sys.argv[6]).resolve())
    why = refused(worktree, old, new, teaching, step, out)
    if why:
        say("refused, nothing touched:", why)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    keep_awake()
    text = (f"{move_pin.WORDS} {time.strftime('%Y-%m-%d %H:%M')}: a round of the loop is tried after the match at step "
            f"{step} (loop_trial.py); it removes this file and starts the run again on {new}")
    if not stop_after_match(teaching, step, text):
        return 1
    while not move_pin.wait(move_pin.ended, move_pin.SAY_S):
        say("the run's programs are alive: waiting on")
    say("the run's programs have ended")
    try:
        hold(teaching, step, new, out)
    except BaseException:                   # noqa: BLE001 - whatever failed, the run must start again
        say("an error of the trial's, the run starts again:\n" + traceback.format_exc())
    return move_pin.go_on(worktree, old, new, teaching)


if __name__ == "__main__":
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "1")
    raise SystemExit(main())
