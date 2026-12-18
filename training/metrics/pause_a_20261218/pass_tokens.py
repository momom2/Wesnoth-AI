"""pass_tokens.py: part (b)'s pass (README.md): tools/pg_game_pass.py's
own main, with main's code as it is, and the tokens of each step counted
on the way, so that the pass's card peak can be set against the heaviest
step step 7 will meet (departure 9's formula, readings.py).

    <rocm python> training/metrics/pause_a_20261218/pass_tokens.py --tokens-out <json> -- <pg_game_pass arguments>

Nothing of the pass changes. Two names are wrapped in this process alone:
- `wesnoth_ai.model`'s `packed_trunk` (the module calls the packed trunk
  by that name, model.py:950 and :991): the first dimension of its input,
  the packed tokens of the step, is noted; it is host metadata, read
  without any wait for the card;
- `GamePass._forward_group`: a group's notes are closed when it ends (a
  group whose gradient overflows is run again, and noted again).
The notes go to --tokens-out, written also when the pass fails. The exit
status is the pass's.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[3]


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv or argv[:1] != ["--tokens-out"] or argv.index("--") != 2:
        print("usage: pass_tokens.py --tokens-out <json> -- <pg_game_pass arguments>", flush=True)
        return 2
    out, rest = Path(argv[1]), argv[3:]
    sys.path.insert(0, str(REPO))
    sys.dont_write_bytecode = True
    import tools.pg_game_pass as pass_module
    import wesnoth_ai.model as model_module

    real_trunk, real_forward = model_module.packed_trunk, pass_module.GamePass._forward_group
    groups: List[Dict] = []
    current = {"most": 0, "calls": 0}

    def counted(encoder, x, index, *args, **kwargs):
        tokens = int(x.shape[0])
        current["most"] = max(current["most"], tokens)
        current["calls"] += 1
        return real_trunk(encoder, x, index, *args, **kwargs)

    def forward_group(self, group):
        current.update(most=0, calls=0)
        try:
            return real_forward(self, group)
        finally:
            groups.append({"game_sides": len(group), "decisions": sum(self.lengths[g] for g in group),
                           "most_tokens": current["most"], "trunk_calls": current["calls"]})

    model_module.packed_trunk = counted
    pass_module.GamePass._forward_group = forward_group
    try:
        return pass_module.main(rest)
    finally:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"groups": groups, "most_tokens": max((g["most_tokens"] for g in groups),
                                                                         default=None)}, indent=1) + "\n",
                       encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
