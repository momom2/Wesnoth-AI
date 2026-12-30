"""A network with nothing added but the noise of a line's own steps: what does a nat of it cost? (README.md)

    cd <a tree at the line's commit>; <ROCm python> noise_net.py BANK FIRST LAST KL OUT.pt [SIDES]

BANK holds the line's rounds (grad_NNNN.pt with the step each took, pi_NNNN.pt, games/round_NNNN). The steps of rounds FIRST to LAST, an even
number of them, are added with random signs that sum to 0: what they share cancels, and each step's noise stays as it was. The sum is
scaled to KL a decision, read on games of round LAST that other networks played, and laid on pi_LAST.
"""
import json
import os
import random
import sys
from pathlib import Path

import torch

TREE = Path.cwd()
sys.path[:0] = [str(TREE), str(TREE / "tools")]
from tools.eval_provenance import file_sha256  # noqa: E402
from tools.pg_game_pass import deal_groups, game_records  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import PositionLoader, record_facts, start_processes  # noqa: E402
from tools.policy_curvature import PolicyCurvature, PolicyWalk  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run  # noqa: E402
from wesnoth_ai.natural_step import Flat  # noqa: E402
from wesnoth_ai.param_groups import OWN_LOSS, group_of, named_model_parameters  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402

SIDES = int(sys.argv[6]) if len(sys.argv) > 6 else 80     # game-sides that read the KL


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def main() -> None:
    bank, first, last, asked, out = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and os.environ.get("PAL_DISABLE_SDMA") == "1":
        let_copies_run()
    pool, rounds = start_processes(min(6, SIDES)), list(range(first, last + 1))
    signs = [1.0, -1.0] * (len(rounds) // 2)
    assert len(signs) == len(rounds), "an even number of rounds, for what they share to cancel"
    random.Random(20261230).shuffle(signs)
    noise, squares = None, 0.0
    for k, s in zip(rounds, signs):
        step = load(bank / f"grad_{k:04d}.pt")["step"]
        noise = {n: s * t.float() + (0 if noise is None else noise[n]) for n, t in step.items()}
        squares += float(sum((t.double() ** 2).sum() for t in step.values()))
    print(f"the sum's square over the steps' own: {float(sum((t.double() ** 2).sum() for t in noise.values())) / squares:.3f}", flush=True)
    net = bank / f"pi_{last:04d}.pt"
    kept = load(net)
    encoder, model = network_of(kept, device)
    params = {n: p for n, p in named_model_parameters(model, encoder) if group_of(n) not in OWN_LOSS}
    config = json.loads((bank / f"grad_{last:04d}.json").read_text(encoding="utf-8"))["config"]
    sha, records = file_sha256(net), game_records([bank / f"games/round_{last:04d}/games_past", bank / f"games/round_{last:04d}/games_self"])
    facts = record_facts(dict(records), pool=pool)
    lengths = {GameSide(g, s): int(f["decisions"]) for g, of in facts.items() for s, f in of.items()
               if f["checkpoint_sha256"] != sha and int(f["decisions"]) > 0}
    drawn = sorted(lengths)
    random.Random(sha).shuffle(drawn)
    loader = PositionLoader(records, dict(encoder.unit_type_to_id), dict(encoder.faction_to_id), unit_row_version=encoder.unit_row_version,
                            near=model.turn_form, pool=pool)
    loader.prefetch({g.file for g in drawn[:SIDES]})
    walk = PolicyWalk(encoder, model, device, autocast=torch.float16 if device.type == "cuda" else None, slots=config["slots"],
                      recompute=False, value_loss=False, rows=config["turn_rows"])
    groups = deal_groups({g: lengths[g] for g in drawn[:SIDES]}, config["streams"], config["group_decisions"])
    reader = PolicyCurvature(walk, params, [[loader.side(g.file, g.side) for g in of] for of in groups])
    assert set(noise) <= set(params), "the steps are of other parameters"
    flat, scale = Flat({n: p.shape for n, p in params.items()}), (asked / (0.003 * len(rounds))) ** 0.5
    z = flat.vector(noise)
    for _ in range(6):
        kl = reader.kl(scale * z)
        print(f"{scale:.4f} of the sum: a KL of {kl:.4f} a decision on {reader.decisions} decisions", flush=True)
        if abs(kl / asked - 1) < 0.02:
            break
        scale *= (asked / kl) ** 0.5
    new = {**kept, "model_state": dict(kept["model_state"]), "encoder_state": dict(kept["encoder_state"])}
    for n, d in flat.tensors(scale * z).items():
        where, _, key = n.partition(".")
        old = new[where + "_state"][key]
        new[where + "_state"][key] = old + d.reshape(old.shape).to(old.dtype)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new, out)
    out.with_suffix(".json").write_text(json.dumps({"net": str(net), "rounds": [first, last], "signs": signs, "scale": scale, "kl": kl,
                                                    "decisions": reader.decisions}) + "\n", encoding="utf-8")
    pool.shutdown()


if __name__ == "__main__":
    main()
