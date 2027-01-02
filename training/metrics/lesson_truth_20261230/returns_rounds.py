"""For rounds of a line, the gradient of the returns alone, also where moves were drawn beside the one played.

    python returns_rounds.py OUT LINE LAMBDA KL ROUND[,ROUND...]     (from the root of the tree whose pass is to run)

Each round's pass is the one that the line's log names, with every decision's weight the return at LAMBDA, and a natural
step of KL (0: none): OUT/ret_LAMBDA_ROUND.pt. What stands is left out; a file STOP in OUT ends it between two rounds.
With `--alone` first, it is that pass: the rest are the arguments of tools/pg_game_pass.py.
"""
import subprocess
import sys
import time
from pathlib import Path

# The options of a line's own lesson and step, each with the number of words after it: replaced or left out.
OWN = {"--came-after": 1, "--near-hexes": 1, "--near-share": 1, "--dear-share": 1, "--value-sweeps": 1, "--value-lam": 1,
       "--played-memories": 0, "--natural-kl": 1, "--lam": 1, "--rows-under": 1, "--out": 1}


def alone(args):
    sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tools")]
    import tools.pg_game_pass as pass_

    weights = pass_.GamePass._weights

    def played_only(self, side, rows):
        for p in rows:
            p.beside = None
        return weights(self, side, rows)

    pass_.GamePass._weights = played_only
    return pass_.main(args)


def command(line: Path, k: int) -> list:
    """The arguments of round k's pass but for OWN."""
    log = (line / f"round_{k:04d}.log").read_text(encoding="utf-8", errors="replace").splitlines()
    words = [x for x in log if x.startswith("====") and "tools/pg_game_pass.py" in x][-1].split()
    words, kept = words[words.index("tools/pg_game_pass.py") + 1:], []
    while words:
        word = words.pop(0)
        if word in OWN:
            del words[: OWN[word]]
        else:
            kept.append(word)
    return kept


def main() -> int:
    if sys.argv[1] == "--alone":
        return alone(sys.argv[2:])
    out, line, lam, kl, rounds = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5].split(",")
    out.mkdir(parents=True, exist_ok=True)
    for k in map(int, rounds):
        path = out / f"ret_{lam}_{k:04d}.pt"
        if (out / "STOP").exists():
            break
        if path.exists():
            continue
        args = [*command(line, k), "--lam", lam, "--natural-kl", kl, "--rows-under", "0.002", "--no-value-loss", "--out", str(path)]
        begun = time.time()
        with open(path.with_suffix(".log"), "w") as log:
            code = subprocess.run([sys.executable, "-u", __file__, "--alone", *args], stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"round {k}: rc {code} after {(time.time() - begun) / 60:.1f} min", flush=True)
        if code:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
