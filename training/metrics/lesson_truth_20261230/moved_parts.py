"""moved_parts.py OUT.npz GAMES_DIR[,DIR ...] N START.pt NAME=NET.pt ... [--workers 6] [--cpu] [--copies-in-queue]: `moved_to.py`
of ../many_steps_20270101, but what it writes of each decision is the log probability of the move played in the parts that it was
chosen by (`part_log_probs`), as `place` 0 to 3. For first orders give networks a tenth of a way ahead of START: along a whole way
a few rare moves, whose chances change by factors of a hundred, drown the rest. Run it from the root of a tree."""

import sys

import torch

sys.path[:0] = [".", "tools", "training/metrics/lesson_truth_20261230", "training/metrics/many_steps_20270101"]
import moved_beside  # noqa: E402
from tools.turn_walk import turns_of  # noqa: E402
from wesnoth_ai.host_copy import to_device, to_host  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.own_loss import legal_log_probs, part_log_probs  # noqa: E402


class PartsReader(moved_beside.Reader):
    @torch.no_grad()
    def read(self, positions):
        sides = [turns_of(p, [[0.0] * (1 + len(q.beside or ())) for q in p]) for p in positions]
        memory = self.model.initial_memory(self.slots).to(self.device)[None].expand(len(sides), -1, -1)
        got = []
        for t in range(max(len(s) for s in sides)):
            for part in self._parts(sides, [i for i, s in enumerate(sides) if t < len(s)], t):
                turns, more = [sides[i][t] for i in part], any(t + 1 < len(sides[i]) for i in part)
                staged, index, batch, *_ = self._staged(turns, [0.0] * len(part), closing=more)
                at = to_device(torch.tensor(part), self.device, pin=False)
                held = MemoryBatch(padded=memory.index_select(0, at), counts=[self.slots] * len(part))
                with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
                    out, written = self.model.forward_turns(self.encoder.embed_staged(staged), index, held)
                if written is not None:
                    memory = memory.index_copy(0, at, written)
                out = out.float32()
                rows = to_host(part_log_probs(out, batch, legal_log_probs(out, batch)[:, 0]).float()).numpy()
                asked = [(i, p) for i, turn in zip(part, turns) for p in turn.positions]
                got += [(i, p.index, row.copy()) for (i, p), row in zip(asked, rows)]
        return got


if __name__ == "__main__":
    moved_beside.Reader = PartsReader
    import moved_to

    moved_to.main()
