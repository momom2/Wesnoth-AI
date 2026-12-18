"""readings.py: pause A's readings from its files, and the decision rules
its registration wrote before it ran (README.md, "What decides"). Torch-free.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Dict, List, Optional

import card_sampler

CARD_MB = 8176.0                       # the RX 6600's memory as Windows counts it
STEP7_LEVEL_MB = 3300.0                # step 7's level for the other programs (chain_20261207.py, OWN_MB)
MARGIN_MB = 500.0                      # the levels' rule (departure 5 of the registration)
PEAK_LIMIT_MB = CARD_MB - STEP7_LEVEL_MB - MARGIN_MB       # 4,376: a part's peak above it resets the level
REPLAY_LIMIT = 1e-4                    # tools/pg_pass.py REPLAY_KL_LIMIT, held by pg_game_pass.py:501-504
REPLAY_REFUSAL = "exceeds its limit"   # the words of pg_game_pass's refusal for the replay (run())
FULL_CARD_MB = CARD_MB - 150.0         # the card held this much in all: a part may have spilled
STEP7_MAX_BATCH = 32                   # step 7's forwards of the play (chain_20261207.py, --max-batch 32)
# Departure 9 (docs/large_network_prereg_20261204.md, 2026-12-14): a step's backward with its layers kept
# together peaks at 1,680 MB plus 0.37 MB a token in torch's allocated count; torch reserves 1.185 times
# what it uses. So a token more is about 0.44 MB more in Windows' count. The heaviest step of the 14 chunks
# counted that day held 3,542 tokens; step 7's own games are not counted, so it stands for their heaviest.
MB_PER_TOKEN = 0.37 * 1.185
HEAVIEST_TOKENS = 3542
R9_FILLS_LEAST = 3.0                   # not-staged copies and fills a time step that R9 must take in
R9_LOW_END = 0.04                      # R9's stated gain: about 4-10% (plan R9)
REFERENCE_2026_12_15 = {"seconds": 66.18, "busy_share": 0.83, "time_steps": 178, "state_step": 2300}
COPIES_ONLY_FROM_STEP = 3112           # the run waits at copies only from this step on (departure 11, 2026-12-17)
LIKE_SHARE = 0.15                      # the run's steps compared with a take: time steps within 15% of its own


def _stats(values: List[float]) -> Dict:
    if not values:
        return {}
    return {"mean": sum(values) / len(values), "median": median(values), "least": min(values),
            "most": max(values), "n": len(values)}


def _attempt(labels: List[str]) -> Optional[str]:
    tried = {label.split(":")[0] for label in labels if ":" in label}
    return max(tried, key=int) if tried else None


def step_times(stamps: List[List]) -> Dict:
    """From one take's stamps ([label, seconds since its start]): the wall
    time of each time step (its forward segment and its recomputation with
    its backward; profile_group.py), and the shares of the take spent in
    the head (start to the first forward), the forwards and the backward."""
    durations = {label: nxt - t for (label, t), (_, nxt) in zip(stamps, stamps[1:])}
    labels = [label for label, _ in stamps]
    attempt = _attempt(labels)
    wall = dict((label, t) for label, t in stamps).get("end", stamps[-1][1])
    if attempt is None or wall <= 0:
        return {"wall_s": wall}
    fwd = {int(x.split(":f")[1]): x for x in labels if x.startswith(f"{attempt}:f")}
    rec = {int(x.split(":r")[1]): x for x in labels if x.startswith(f"{attempt}:r")}
    last = len(fwd) - 1
    per_step = [durations.get(fwd[t], 0.0) + durations.get(rec.get(last - t, ""), 0.0) for t in sorted(fwd)]
    forward_s = sum(durations.get(x, 0.0) for x in fwd.values())
    backward_s = sum(durations.get(x, 0.0) for x in rec.values())
    return {"wall_s": wall, "time_steps": len(fwd), "per_step_s": _stats(per_step),
            "head_share": durations.get("start", 0.0) / wall, "forward_share": forward_s / wall,
            "backward_share": backward_s / wall}


def host_copies(copies: Dict[str, List[int]], steps: int, wall: float) -> Dict:
    """wesnoth_ai/host_copy.py's to_device over one take (`copies`: label
    -> [calls, bytes, ns inside]): calls and bytes a time step, apart for
    the forward and the backward, and the share of the take's wall spent
    inside the calls (each waits for the card before and after its copy)."""
    total = [sum(v[i] for v in copies.values()) for i in range(3)]
    fwd = sum(v[0] for k, v in copies.items() if ":f" in k)
    bwd = sum(v[0] for k, v in copies.items() if ":r" in k)
    n = max(1, steps)
    return {"calls_per_step": total[0] / n, "forward_calls_per_step": fwd / n, "backward_calls_per_step": bwd / n,
            "bytes_per_step": total[1] / n, "share_of_wall_inside": (total[2] / 1e9) / wall if wall > 0 else None}


def take_reading(row: Dict, samples: List[Dict]) -> Dict:
    times = step_times(row["stamps"])
    window = card_sampler.in_window(samples, row["epoch_start"], row["epoch_end"])
    return {"take": row["take"], "seconds": row["seconds"], "decisions": row["decisions"],
            "time_steps": row["time_steps"], "loss": row["loss"], "grad_sum_abs": row["grad_sum_abs"],
            "scale": row["scale"], "finite": row["finite"], "attempts": row["attempts"],
            "seconds_per_step": row["seconds"] / max(1, row["time_steps"]),
            "seconds_per_decision": row["seconds"] / max(1, row["decisions"]), "stamps": times,
            "host_copies": host_copies(row["copies"], row["time_steps"], times["wall_s"]),
            "card": card_sampler.summary(window), "peak_reserved_mb": row["peak_reserved_mb"],
            "peak_allocated_mb": row["peak_allocated_mb"]}


def timing_reading(rows: List[Dict], samples: List[Dict], head: Path) -> Dict:
    """The timing take's reading: each take's, and whether the takes gave
    the same loss and gradient."""
    takes = [take_reading(r, samples) for r in rows]
    out = {"head": json.loads(head.read_text(encoding="utf-8")) if head.is_file() else None, "takes": takes,
           "read_take": takes[-1]["take"]}
    if len(takes) > 1:
        a, b = takes[0], takes[-1]
        out["same_loss"] = a["loss"] == b["loss"]
        out["grad_sum_abs_relative_difference"] = abs(a["grad_sum_abs"] - b["grad_sum_abs"]) / max(
            abs(a["grad_sum_abs"]), 1e-300)
    return out


def run_steps_like(log_path: Path, time_steps: int, seconds: float) -> Dict:
    """The run's own copies-only steps (log.jsonl, from
    COPIES_ONLY_FROM_STEP, layers kept together, 4 game-sides) whose time
    steps are within LIKE_SHARE of the take's: their seconds a time step
    against the take's, and the difference. The take's conditions are the
    run's only if the two agree."""
    rows = []
    if log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (int(r.get("step", 0)) >= COPIES_ONLY_FROM_STEP and r.get("layers_together")
                    and r.get("game_sides") == 4 and r.get("time_steps")
                    and abs(r["time_steps"] - time_steps) <= LIKE_SHARE * time_steps):
                rows.append(r["seconds"] / r["time_steps"])
    take = seconds / max(1, time_steps)
    out = {"steps": len(rows), "take_s_per_time_step": take, "run_s_per_time_step": _stats(rows)}
    if rows:
        out["relative_difference"] = take / median(rows) - 1.0
    return out


def counts_reading(summary: Dict, rows: List[Dict], rc: int, source: str) -> Dict:
    """The counting take's reading: the runtime's calls a time step
    (amd_api_log.summarize) beside host_copy's own count, and the take's
    loss (the same computation as the timing take's, under the log)."""
    row = rows[0] if rows else None
    keys = ("complete", "markers", "expected_markers", "cut_at_line", "unpaired_returns", "time_steps",
            "time_steps_with_backward", "per_step", "forward", "backward", "window_per_step",
            "window_copy_and_fill_per_step", "window_not_staged_per_step", "window_copy_sizes",
            "window_copy_bytes", "window_host_us", "top_names")
    out = {"rc": rc, "source": source, "log_lines": summary["lines"], **{k: summary.get(k) for k in keys}}
    if row is not None:
        hc = host_copies(row["copies"], row["time_steps"], row["seconds"])
        out.update({"take_seconds_under_log": row["seconds"], "loss": row["loss"],
                    "grad_sum_abs": row["grad_sum_abs"], "host_copy_calls_per_step": hc["calls_per_step"]})
        h2d = (summary["per_step"].get("h2d") or {}).get("mean")
        if h2d is not None:
            out["h2d_outside_host_copy_per_step"] = h2d - hc["calls_per_step"]
    return out


def _replay_rule(p: Dict) -> Dict:
    replay = (p.get("replay") or {}).get("half_mean_square")
    refusal = p.get("refusal")
    if refusal and REPLAY_REFUSAL not in refusal:
        return {"half_mean_square": replay, "refusal": refusal,
                "verdict": (f"BLOCKER: the pass refused for another reason than the replay ({refusal[:300]}); step "
                            f"7's pass would refuse its rounds the same way: root-cause it now")}
    if replay is None:
        return {"verdict": "not read"}
    over = not replay <= REPLAY_LIMIT
    return {"half_mean_square": replay, "limit": REPLAY_LIMIT, "refusal": refusal,
            "verdict": ("ABOVE the limit: step 7 cannot start as registered; root-cause it now" if over
                        else "within the limit: step 7's replay check clears at this leg")}


def _memory_rule(b: Dict) -> Dict:
    """One-sided: a peak above the limit resets the level; no reading here
    says it holds, since the forms step 7 runs that were not read are
    named beside it."""
    peaks, play, pss = {}, b.get("play") or {}, b.get("pass") or {}
    for part, s in (("play", play), ("pass", pss)):
        if s.get("own_mb_peak") is not None:
            peaks[part] = {"own_mb_peak": s["own_mb_peak"], "card_mb_max": s.get("card_mb_max"),
                           "full_card": (s.get("card_mb_max") or 0.0) >= FULL_CARD_MB}
    unread = ["the past-self form (two 160M servers on the card at once: 26 of step 7's 128 games a round)"]
    largest = play.get("largest_batch")
    if largest is None or largest < STEP7_MAX_BATCH:
        unread.append(f"forwards of {STEP7_MAX_BATCH} positions (the play's largest was "
                      f"{'not read' if largest is None else largest})")
    extrapolated = None
    tokens = pss.get("most_tokens")
    if "pass" in peaks and tokens:
        extrapolated = peaks["pass"]["own_mb_peak"] + MB_PER_TOKEN * (HEAVIEST_TOKENS - tokens)
        unread.append(f"step 7's heaviest step: the pass's heaviest held {tokens:,} tokens; at {HEAVIEST_TOKENS:,} "
                      f"(departure 9's count) its peak would be about {extrapolated:,.0f} MB by departure 9's "
                      f"{MB_PER_TOKEN:.2f} MB a token, "
                      + ("ABOVE" if extrapolated > PEAK_LIMIT_MB else "under") + f" {PEAK_LIMIT_MB:,.0f}")
    elif "pass" in peaks:
        unread.append("step 7's heaviest step (the pass's tokens were not read)")
    over = [p for p, s in peaks.items() if s["own_mb_peak"] > PEAK_LIMIT_MB]
    full = [p for p, s in peaks.items() if s["full_card"] and p not in over]
    if over:
        verdict = ("RESET: step 7's memory level must be reset by the levels' rule ("
                   + ", ".join(f"{p} {peaks[p]['own_mb_peak']:,.0f} MB" for p in over) + ")")
    elif full:
        verdict = "not read: the card was full during " + ", ".join(full) + ", so a peak is a floor"
    elif len(peaks) == 2:
        verdict = (f"not exceeded by the parts read (play {peaks['play']['own_mb_peak']:,.0f} MB, pass "
                   f"{peaks['pass']['own_mb_peak']:,.0f} MB, limit {PEAK_LIMIT_MB:,.0f}); not read: "
                   + "; ".join(unread))
    else:
        verdict = "not read"
    return {"limit_mb": PEAK_LIMIT_MB, "peaks": peaks, "unread": unread, "pass_at_heaviest_step_mb": extrapolated,
            "largest_group": pss.get("largest_group"), "most_tokens": tokens, "verdict": verdict}


def decisions(results: Dict) -> Dict:
    """The registration's three rules on the readings (README.md, "What
    decides")."""
    b, a = results.get("b", {}), results.get("a", {})
    out: Dict = {"replay": _replay_rule(b.get("pass") or {}), "memory": _memory_rule(b)}
    counts = a.get("counts") or {}
    per_step = counts.get("per_step") or {}
    fills = (per_step.get("not_staged") or {}).get("median")
    takes = (a.get("timing") or {}).get("takes") or []
    busy = (takes[-1]["card"].get("busy_share") if takes else None)
    r9: Dict = {"not_staged_per_step": fills, "busy_share": busy, "idle_share": None if busy is None else 1.0 - busy,
                "host_us": {k: (counts.get("window_host_us") or {}).get(k) for k in
                            ("h2d", "d2h", "d2d", "h2h", "memset", "memcpy_default", "memcpy_unknown")}}
    if fills is None:
        r9["design"] = "not read"
    elif fills >= R9_FILLS_LEAST:
        r9["design"] = (f"{fills:g} not-staged copies and fills a time step (card-to-card, host-to-host, fills and "
                        f"copies of unread kind; >= {R9_FILLS_LEAST:g}): R9 must take them in (named in "
                        f"a_counts/counts.json, top_names; their host times in host_us) or it cannot reach 2-3 "
                        f"drains a step")
    else:
        r9["design"] = (f"{fills:g} not-staged copies and fills a time step (< {R9_FILLS_LEAST:g}): R9 goes ahead "
                        f"on the host's data alone")
    if busy is None:
        r9["ceiling"] = "not read"
    elif 1.0 - busy < R9_LOW_END:
        r9["ceiling"] = (f"the card idles {1 - busy:.1%} of a step, under R9's stated low end of "
                         f"{R9_LOW_END:.0%}: R9 is not built in D13")
    else:
        r9["ceiling"] = f"the card idles {1 - busy:.1%} of a step: R9's gain is at most that"
    out["copies"] = r9
    return out


def summary_lines(results: Dict) -> List[str]:
    """The short summary: what ended the pause, the readings and the rules."""
    lines = [f"pause A, {results.get('started')} to {results.get('ended')}: {results.get('why')}"]
    code = (results.get("preflight") or {}).get("code") or {}
    if code and not code.get("pinned_is_registered"):
        lines.append(f"(a) ran the run's worktree at {code.get('pinned_head')}, not 698442d7 as registered "
                     f"(changed files: {code.get('pinned_changed_files') or 'none'})")
    ends = results.get("not_ordinary") or []
    if results.get("exit") == 5 or ends:
        lines += [("FAULT: nothing more ran on the card. " if results.get("exit") == 5 else "")
                  + ("Ends not read as ordinary, of takes whose launches were not waited for: " + " | ".join(ends)
                     + ". " if ends else "")
                  + "Before the teaching goes on: write LAUNCH_WAIT in the run's folder with this text (the run "
                    "then runs serialized until the cause is found and recorded); check the card with a small "
                    "serialized product; if HIP is wedged, restart the machine (2026-12-16 ruling), the STOP file "
                    "in place."]
    timing = (results.get("a") or {}).get("timing") or {}
    for t in timing.get("takes", []):
        card = t["card"]
        lines.append(f"(a) take {t['take']}: {t['seconds']:.1f} s for {t['time_steps']} time steps "
                     f"({t['seconds_per_step']:.3f} s a step), the card busy "
                     f"{card.get('busy_share', float('nan')):.0%} ({card.get('readings', 0)} readings); "
                     f"to_device {t['host_copies']['calls_per_step']:.1f} calls a step, "
                     f"{(t['host_copies']['share_of_wall_inside'] or 0):.1%} of the wall inside them "
                     f"(2026-12-15 at state 2,300: {REFERENCE_2026_12_15['seconds']} s, busy "
                     f"{REFERENCE_2026_12_15['busy_share']:.0%})")
    like = timing.get("run_steps_like") or {}
    if like.get("relative_difference") is not None:
        lines.append(f"(a) the read take against the run's own {like['steps']} copies-only steps of its size: "
                     f"{like['relative_difference']:+.1%} a time step")
    counts = (results.get("a") or {}).get("counts") or {}
    if counts.get("per_step"):
        med = {k: (counts["per_step"].get(k) or {}).get("median") for k in
               ("h2d", "d2h", "d2d", "memset", "not_staged", "copy_and_fill", "sync", "launch")}
        lines.append("(a) counts a time step (median, forward and backward): " + ", ".join(
            f"{k} {v:g}" for k, v in med.items() if v is not None)
            + f"; complete log: {counts.get('complete')}")
    for part in ("a", "b"):
        why = (results.get(part) or {}).get("why_not")
        if why:
            lines.append(f"({part}) not read: {why}")
        for k, v in (results.get(part) or {}).items():
            if isinstance(v, dict) and v.get("why_not"):
                lines.append(f"({part}) {k} not read: {v['why_not']}")
    p = (results.get("b") or {}).get("pass") or {}
    if p.get("replay") or p.get("refusal"):
        hms = (p.get("replay") or {}).get("half_mean_square")
        lg = p.get("largest_group") or {}
        lines.append(f"(b) pass: {p.get('game_sides')} game-sides, {p.get('decisions')} decisions, "
                     f"{p.get('groups')} groups (the largest {lg.get('decisions')} decisions, {lg.get('steps')} "
                     f"time steps; heaviest step {p.get('most_tokens')} tokens); replay half mean square "
                     f"{float('nan') if hms is None else hms:.3g}; "
                     f"peak {p.get('own_mb_peak', float('nan')):,.0f} MB (Windows), "
                     f"{p.get('torch_peak_allocated_mb') or float('nan'):,.0f} MB (torch)"
                     + (f"; refused: {p['refusal'][:200]}" if p.get("refusal") else ""))
    play = (results.get("b") or {}).get("play") or {}
    if play:
        lines.append(f"(b) play: {play.get('records')} games in {play.get('seconds', 0):.0f} s, peak "
                     f"{play.get('own_mb_peak', float('nan')):,.0f} MB (Windows), forwards of at most "
                     f"{play.get('largest_batch')} positions")
    d = results.get("decisions") or {}
    for k in ("replay", "memory"):
        if d.get(k):
            lines.append(f"rule {k}: {d[k]['verdict']}")
    if d.get("copies"):
        lines.append(f"rule copies (R9 design): {d['copies']['design']}")
        lines.append(f"rule copies (R9 ceiling): {d['copies']['ceiling']}")
    return lines
