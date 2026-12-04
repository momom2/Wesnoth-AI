"""The network's scores of a waiting unit's advancement options, at positions
taken from a round's stored games (reads only, on the CPU).

Usage: advancement_scores.py <checkpoint> <games dir> [positions]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import torch  # noqa: E402

from tools.game_record import read_records, walk  # noqa: E402
from tools.raw_player import enumerate_legal_actions_with_priors  # noqa: E402
from tools.sim_demo_game import load_player  # noqa: E402
from wesnoth_ai.encoder import MAX_UNIT_TYPES, type_row  # noqa: E402

ckpt, games_dir = Path(sys.argv[1]), Path(sys.argv[2])
want = int(sys.argv[3]) if len(sys.argv) > 3 else 8
player = load_player(ckpt, torch.device("cpu"), mcts_sims=0, temperature=1.0, end_turn_offset=0.0,
                     seed=1, memory=None)
base = player._base
enc = base._inference_encoder
vocab = getattr(enc, "unit_type_to_id", None) or getattr(getattr(enc, "encoder", None), "unit_type_to_id", {})
print("vocabulary:", len(vocab), "types; overflow row", MAX_UNIT_TYPES - 1)
seen = 0
for path in sorted(games_dir.glob("*.game.jsonl.gz")):
    for rec in read_records(path):
        if not any(c[0] == "advance" for c in rec["commands"]):
            continue
        for k, gs, cmd in walk(rec, verify=False):
            if cmd[0] != "advance":
                continue
            with torch.no_grad():
                encoded = enc.encode(gs)
                output = player._forward(base, encoded, f"probe_{seen}", gs)
                legal = enumerate_legal_actions_with_priors(encoded, output, gs)
            U = output.num_units
            types = list(encoded.recruit_types)
            logits = [float(output.actor_logits[0, U + r]) for r in range(len(types))]
            print(f"\n{rec['game_label']} command {k}: took option {cmd[1]}; {len(legal)} legal actions")
            for name, logit in zip(types, logits):
                prior = sum(la.prior for la in legal if la.action.get("unit_type") == name)
                print(f"   {name:24s} type row {type_row(name, vocab):3d}  actor logit {logit:+8.4f}  probability {prior:.4f}")
            feats = encoded.recruit_tokens[0]
            if feats.size(0) >= 2:
                d01 = float((feats[0] - feats[1]).norm())
                print(f"   the first two options' input tokens differ by {d01:.3f} "
                      f"(norms {float(feats[0].norm()):.2f}, {float(feats[1].norm()):.2f})")
            seen += 1
            if seen >= want:
                sys.exit(0)
