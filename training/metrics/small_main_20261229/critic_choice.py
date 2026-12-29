"""Which critic comes into the line's lesson, if any (docs/small_main_prereg_20261229.md, departure 2).

    python critic_choice.py RUN OUT.json --before CRITIC.pt --after CRITIC.pt --taught-to ROUND --last ROUND --copies-in-queue

Both critics, before and after their last teaching, estimate every decision of the games that the run played to their real
end whatever the estimates said (`play_out`, a fifth of all): of rounds 1 to --last for the one before, which has seen none of
them, and of the rounds after --taught-to for the one after. The one with the lower squared error on the rounds that neither
has seen is taken. It comes in if on the games it has not seen its squared error lies LEAST under that of the mean of both
sides' estimates, which the lesson goes by now.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tools")]

from tools.critic import CriticReader, estimates_of, estimates_of_both, idle_processes  # noqa: E402
from tools.pg_positions import RECORD_SUFFIX, read_record  # noqa: E402
from tools.turn_data import copies_in_queue_option, hold_the_mode  # noqa: E402
from wesnoth_ai.pg_records import decisions_of  # noqa: E402

LEAST = 0.03                        # about half of what the one before had on the old loop's last ten rounds: 0.4493 against 0.5059


def played_out(run: Path, rounds: range) -> dict:
    """The run's games that no estimate ended or would have been let end: record path -> its round."""
    out = {}
    for k in rounds:
        for path in sorted((run / f"round_{k:04d}").glob("games_*/*" + RECORD_SUFFIX)):
            if read_record(path).get("play_out"):
                out[path] = k
    return out


def errors(path: Path, critic: np.ndarray) -> tuple:
    """(decisions, the summed squared error of the critic, of both sides' mean, of the players' own)."""
    rec = read_record(path)
    decisions = decisions_of(rec)
    sign = np.array([1.0 if d.side == 1 else -1.0 for d in decisions])
    z = {1: 1.0, 2: -1.0}.get(rec["winner"], 0.0) * sign
    if len(critic) != len(z):
        raise SystemExit(f"{path.name}: {len(critic)} estimates for {len(z)} decisions")
    return (len(z), *(float(((x - z) ** 2).sum()) for x in (critic * sign, estimates_of_both(decisions), np.array([d.v for d in decisions]))))


def less(rows: np.ndarray, a: int, b: int) -> tuple:
    """How much lower the squared error of column a is than column b's, over all decisions, and its standard error by game."""
    n, d = rows[:, 0], rows[:, b] - rows[:, a]
    mean = d.sum() / n.sum()
    return float(mean), float(np.sqrt(((d - mean * n) ** 2).sum()) / n.sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--taught-to", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    copies_in_queue_option(ap)
    a = ap.parse_args()
    hold_the_mode(a)
    if a.copies_in_queue:
        from wesnoth_ai.host_copy import let_copies_run
        let_copies_run()
    t0, pool, device = time.time(), idle_processes(a.workers), torch.device(a.device)
    games = played_out(a.run, range(1, a.last + 1))
    new = {p for p, k in games.items() if k > a.taught_to}
    print(f"{len(games)} games played out, {len(new)} of them after round {a.taught_to}; {time.time() - t0:.0f} s", flush=True)
    rows = {}
    for name, critic, some in (("before", a.before, list(games)), ("after", a.after, sorted(new))):
        ck = torch.load(critic, map_location="cpu", weights_only=True)
        reader = CriticReader(ck, device, fp16=device.type == "cuda")
        rows[name] = {p: errors(p, v) for p, v in estimates_of(reader, ck, some, pool)}
        print(f"{name}: read {len(some)} games, {time.time() - t0:.0f} s", flush=True)
    told = {}
    for what, name, some in (("before, on every game", "before", list(games)), ("before, on the new", "before", sorted(new)),
                             ("after, on the new", "after", sorted(new))):
        r = np.array([rows[name][p] for p in some], dtype=np.float64)
        se = r[:, 1:].sum(0) / r[:, 0].sum()
        told[what] = {"games": len(some), "decisions": int(r[:, 0].sum()), "critic": se[0], "both": se[1], "own": se[2], "under_both": less(r, 1, 2)}
        print(f"{what:22s}: {len(some):4d} games, squared error {se[0]:.4f}, both sides' {se[1]:.4f}, own {se[2]:.4f}; "
              f"{told[what]['under_both'][0]:+.4f} ± {told[what]['under_both'][1]:.4f} under both sides'", flush=True)
    pair = np.array([(*rows["after"][p][:2], rows["before"][p][1]) for p in sorted(new)], dtype=np.float64)
    told["after under before"] = less(pair, 1, 2)
    chosen = "after" if told["after under before"][0] > 0 else "before"
    lead = told["after, on the new" if chosen == "after" else "before, on every game"]["under_both"]
    told.update(chosen=chosen, comes_in=lead[0] >= LEAST)
    print(f"after {told['after under before'][0]:+.4f} ± {told['after under before'][1]:.4f} under before on the new games: {chosen} is taken; it "
          f"{'comes in' if told['comes_in'] else 'stays out'} ({lead[0]:.4f} ± {lead[1]:.4f} for {LEAST} asked)", flush=True)
    a.out.write_text(json.dumps(told, indent=1) + "\n", encoding="utf-8")
    if pool is not None:
        pool.shutdown(cancel_futures=True)


if __name__ == "__main__":
    main()
