"""The card's idle a time step on pause A's counting take, as the
runtime's submission path predicts it (DESIGN.md, "How the card gets its
work"): today, and with classes of drains taken away.

On the desktop's path (Windows, no direct dispatch) a launch is recorded
into a command buffer that reaches the card only at a drain's marker or
past 256 commands. A drain empties the queue, so after it returns the
card idles while the host records the next stretch of launches:
- a stretch of at most 256 launches: for all of its host time;
- a longer one: for the host time of its first 256 launches, pro rata;
  the card is then taken to stay busy to the stretch's end.
Not counted: the host time inside a drain (the card's work, or a wait on
an empty queue), a drain's own cost once the queue has run dry, and a
host copy's own time on an empty queue. A drain taken away keeps the
host time around it and loses its inside time.

Drains: every copy and fill (AMD_SERIALIZE_COPY=3), and a
synchronization that waited (over 20 us inside; one with nothing queued
returns at once).

Usage: buffer_model.py <steps.json of api_log_steps.py> <pause A's results.json>"""
from __future__ import annotations

import json
import sys
from typing import Callable, Dict, List, Set, Tuple

MAX_COMMANDS = 256      # palvirtual.hpp:73, VirtualGPU::Queue::MaxCommands
WAITED_US = 20          # a synchronization longer than this had work queued
COPIES_AND_FILLS = ("h2d", "d2h", "d2d", "memset")
TRUNK_RUN = 200         # launches: the first stretch this long is the trunk's

Event = list            # api_log_steps.py's event: [kind, name, bytes, t_in, t_out, ...]
Keep = Callable[[str, int, Event], bool]


def is_drain(event: Event) -> bool:
    kind, t_in, t_out = event[0], event[3], event[4]
    return kind in COPIES_AND_FILLS or (kind == "sync" and t_out - t_in > WAITED_US)


def note1_copies(label: str, events: List[Event]) -> Set[int]:
    """The indices of the 14 card-to-card copies that DESIGN.md's note 1
    removes: in a forward segment its last five (the four laws'
    `masked_fill` clones and `sums[1]`); in a backward segment the run of
    nine after the trunk's recomputation whose sizes read the four
    clones, the select's copy and the four clones in reverse order."""
    copies = [i for i, e in enumerate(events) if e[0] == "d2d"]
    if ":f" in label:
        return set(copies[-5:])
    trunk = next(i for i, e in enumerate(events) if e[7] >= TRUNK_RUN)
    after = [i for i in copies if i > trunk]
    sizes = [events[i][2] for i in after]
    for j in range(len(after) - 8):
        if sizes[j:j + 4] == sizes[j + 5:j + 9][::-1]:
            return set(after[j:j + 9])
    raise ValueError(f"{label}: no run of nine card-to-card copies after the trunk")


def predicted_idle(sequence: List[Tuple[Event, bool]]) -> Tuple[float, Dict[str, float]]:
    """The idle (us) over the take, and its split by the kind of the drain
    that opens each stretch."""
    idle, host, launches, opener = 0.0, 0.0, 0, None
    by_opener: Dict[str, float] = {}
    for i, (event, drains) in enumerate(sequence):
        if drains:
            if opener is not None:
                part = host if launches <= MAX_COMMANDS else host * MAX_COMMANDS / launches
                idle += part
                by_opener[opener] = by_opener.get(opener, 0.0) + part
            host, launches, opener = 0.0, 0, event[0]
        if i + 1 < len(sequence):
            host += sequence[i + 1][0][3] - event[4]
            launches += event[7]
    return idle, by_opener


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as f:
        segments = json.load(f)["segments"]
    with open(sys.argv[2], encoding="utf-8") as f:
        timing = json.load(f)["a"]["timing"]
    take = timing["takes"][timing["read_take"] - 1]
    step_s = take["seconds"] / take["time_steps"]
    work_ms = take["card"]["busy_share"] * step_s * 1e3
    timing_idle_ms = step_s * 1e3 - work_ms

    order = sorted(segments, key=lambda k: segments[k]["t0"])
    labels = [k for k in order if k.startswith("1:")]
    T = sum(1 for k in labels if ":f" in k)
    after_last = order[order.index(labels[-1]) + 1]
    span_ms = (segments[after_last]["t0"] - segments[labels[0]]["t0"]) / T / 1e3
    counting_idle_ms = span_ms - work_ms
    scale = timing_idle_ms / counting_idle_ms

    events = [(k, i, e) for k in labels for i, e in enumerate(segments[k]["events"]) if e[4] is not None]
    first_h2d = {k: next(i for i, e in enumerate(segments[k]["events"]) if e[0] == "h2d") for k in labels}
    note1_at = {k: note1_copies(k, segments[k]["events"]) for k in labels}

    def r9(k: str, i: int, e: Event) -> bool:
        return not (e[0] in ("h2d", "sync") and i != first_h2d[k])

    def note1(k: str, i: int, e: Event) -> bool:
        return i not in note1_at[k]

    def note3(k: str, i: int, e: Event) -> bool:
        return e[0] not in ("d2d", "memset")

    scenarios: List[Tuple[str, Keep]] = [
        ("today", lambda k, i, e: True),
        ("R9: one staging copy a segment", r9),
        ("staging that costs nothing", lambda k, i, e: e[0] not in ("h2d", "sync")),
        ("note 1: the 14 card-to-card copies", note1),
        ("R9 and note 1", lambda k, i, e: r9(k, i, e) and note1(k, i, e)),
        ("note 3: fills and card-to-card copies", note3),
        ("R9 and note 3", lambda k, i, e: r9(k, i, e) and note3(k, i, e)),
    ]
    print(f"{T} time steps. The counting take: {span_ms:.1f} ms a time step, the card's work {work_ms:.1f} "
          f"(take {take['take']}), so {counting_idle_ms:.1f} ms idle; the timing take {timing_idle_ms:.1f} ms idle "
          f"of {step_s * 1e3:.1f} (scale {scale:.3f})")
    print(f"note 1's copies found: {sum(len(v) for v in note1_at.values()) / T:.2f} a time step")
    today = None
    for name, keep in scenarios:
        sequence = [(e, is_drain(e) and keep(k, i, e)) for k, i, e in events]
        idle, by_opener = predicted_idle(sequence)
        idle_ms = idle / T / 1e3
        if today is None:
            today = idle_ms
            split = ", ".join(f"{kind} {v / T / 1e3:.1f}" for kind, v in sorted(by_opener.items()))
            print(f"  {name:40s} {idle_ms:5.1f} ms predicted (by the drain opening the stretch: {split})")
            continue
        # The log only lengthens the host's stretches, so the counting take's
        # saving, capped at the timing take's idle, bounds the timing take's.
        saved = today - idle_ms
        most = min(saved, timing_idle_ms)
        print(f"  {name:40s} {idle_ms:5.1f} ms predicted, {saved:4.1f} saved; in the timing take "
              f"{saved * scale:4.1f} to {most:4.1f} ms, {saved * scale / (step_s * 1e3):.1%} to "
              f"{most / (step_s * 1e3):.1%} of its step")


if __name__ == "__main__":
    main()
