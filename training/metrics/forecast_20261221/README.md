# A forecast of the sixth leg's match (2026-12-21, before it plays)

Written at about 02:30 local on 2026-12-21, the run at step 5,434, about
13 hours before the sixth leg's match (`raw:t1` against the reference's
`raw:t0+eo-1.5`, 800 decisive games, at step 6,000). Information, not a
rule: nothing ends the teaching.

**The forecast: about +6 Elo, one standard deviation about 22** (two
deviations −37 to +49), a gain of about 11 over the fifth leg's −4.3.

## How

The method of `training/metrics/forecast_20261219/` (the fifth leg's
forecast, +8 ± 31, which the match read −4.3), carried one leg on, with
the changes the fifth leg and a review asked for.

- **The KL's level at the match, x:** the decision-weighted mean of the
  step rows' `teacher_kl` over steps 5,901 to 6,100. As before, it is the
  midpoint of two curves fitted on the 100-step means to step 5,400: the
  exponential with a floor (0.6891) and the slope's decay over the legs'
  windows (0.6231). **x(6,000) = 0.6561 ± 0.0395.**
  - Its error is the midpoint's own hindcast rms at this horizon
    (0.0264, 23 hindcasts), widened because the two curves disagree
    today (0.066) more than they did in the hindcasts (rms 0.030).
  - The latest 200 steps (5,225 to 5,424) read 0.6652; the 100 steps
    5,301 to 5,400 read 0.6489.
  - Asides: the midpoint moved by its mean hindcast error (−0.0076,
    not applied: the hindcasts overlap and that mean has an error of
    about 0.01) reads 0.6485; the two curves weighted by their hindcast
    rms read 0.6675.
- **The map from x to Elo is no longer one straight line over every
  leg.** At the fifth leg the 2026-12-19 map (560.5 − 754.9 x, legs 1 to
  4) said +40.4 at the window's observed 0.6891, and the match read −4.3.
  The slope fell from leg to leg: 615 Elo a nat between legs 3 and 4,
  327 between legs 4 and 5.
  - The map is now the line through legs 4 and 5 and the teachers' own
    point: rounds 736 to 1040's networks read a KL of 0.090 on the
    probe (`training/metrics/players_kl_20261219/README.md`, K_teacher),
    and the seven of them with a match of the same form read +190.3 on
    average (± 5.4). The secant from leg 5 to that point is 325 Elo a
    nat, the same as legs 4 to 5's, so the three points lie on one line:
    219.5 − 325.0 x (slope's error 24).
  - That point assumes a student that copied the teachers as closely
    would play at their level. It anchors a line between two ends, not a
    local relation: among the teachers themselves, KL and Elo do not
    line up.
  - The teachers' KL is on the probe's scale, and the windows read below
    the probe at the student (by 0.044 to 0.07), so it carries an error
    of 0.033.
  - The form's part of the deviation is half the distance between a
    parabola through legs 3 to 5 (more bend: +0.7) and a line through
    them (none: +17.0). The parabola peaks at x 0.622 and says a lower
    KL plays worse past it, so it bounds the bend, not a map.
- **The deviation's parts:** the map and x redrawn together 15.6, the
  form 8.1, the match's own error 12.3. The window's scatter about the
  weights the match plays is inside x's hindcast rms.

## Conditional on the window, once step 6,100 is logged

The anchored line, with the match's band (one deviation: the line's
parameters, the form, the window about the snapshot, the match):

| x(6,000) | Elo |
|---|---|
| 0.60 | +24.5 ± 26.8 |
| 0.62 | +18.0 ± 22.8 |
| 0.64 | +11.5 ± 19.9 |
| 0.66 | +5.0 ± 17.9 |
| 0.68 | −1.5 ± 16.9 |
| 0.70 | −8.0 ± 16.6 |

The match plays the weights at step 6,000 alone, one draw of their
step-to-step noise (the probe moves by up to 0.13 nats between steps a
few apart). The averaged weights' match, if it is played
(`training/metrics/ema_match_20261221/prereg.md`), reads what that noise
costs.

## The fifth leg's forecast, scored

- The curves forecast x 0.7320 ± 0.0245; the window read 0.6891: 1.75
  of the curve's deviation lower, 1.38 with the window's scatter.
- The map's miss went the other way: 44.7 Elo, against +32.4 from x.
  The two cancelled in part, and the match read 0.40 deviations under
  the forecast.

## The review

A read-only review of the first version (2026-12-21, before anything
was recorded) found:
- the curve's error counted twice: its parameter spread and its
  hindcast rms;
- the window's scatter counted twice: inside the hindcast rms and as a
  term of its own.

Both are now counted once, which took the deviation from 24.9 to 21.5.
The teachers' point now uses their own networks' matches rather than
the small loop's series level (+195.6), and the fifth leg is scored on
its forecast's own map. The central value moved from +9.5 to +6.3:
about −2.6 because the mean hindcast error is no longer applied, and
−0.6 from the teachers' point.

## Files

- `f1_forecast.py`: the forecast; `f1_forecast.cmd` runs it at Idle
  priority on one thread (about 5 s); `f1_forecast.txt`: its output.
- `kl_rows.csv`: a frozen copy of the teaching's `log.jsonl` (step,
  decisions, `teacher_kl`, time) to step 5,424, written by the first run
  at 02:16. Every run reads only it, so the output reproduces.
