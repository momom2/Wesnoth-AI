"""How far apart two networks play, in nats a decision: the exact KL between their choices over every legal action, on
the first four of the teaching's held-out games (reading 1 of docs/own_games_rate_prereg_20261225.md).

    set K1_REPO and K1_RUNS (../players_kl_20261219/k1_paths.py), then
    python kl.py <A>=<checkpoint> <B>=<checkpoint> [...]

Each B is read against A, one row of 2,642 decisions each in pairs.jsonl here: `kl_ab` is the KL from A to B. It is
`../players_kl_20261219/k1_pair.py` with our own names for the networks and this folder for its rows; that program says
how it reads and what it checks. A network that fails leaves no row, and the program goes on. On the CPU in float32, on
4 threads (start it at idle priority), beside the run: it waits while a STOP stands in the teaching's folder.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "players_kl_20261219"))
import k1_guard as guard  # noqa: E402
import k1_pair as pair  # noqa: E402
import k1_read as read  # noqa: E402


def main() -> int:
    files, listed = dict(n.split("=", 1) for n in sys.argv[1:]), read.probe_games

    def first_games(config):
        records, players, held_out = listed(config)
        return records, players, held_out[:4]

    read.probe_games, read.THREADS = first_games, 4
    read.checkpoint_path = lambda name: Path(files[name])
    guard.blocked = read.blocked = lambda: "a STOP stands" if (guard.RUN / "STOP").exists() else None
    pair.write_reading = lambda *_: None            # each network's own reading is not asked for here
    pair.HERE = HERE
    return pair.main([*files, "--start-by", "2400"])


if __name__ == "__main__":
    sys.exit(main())
