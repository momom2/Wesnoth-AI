# Wesnoth AI

A reinforcement-learning AI for *Battle for Wesnoth* 1.18.x, trained by
self-play in a simulator of the game's rules, after a warm start from
human replays (where it stands: [docs/status.md](docs/status.md)). Two
goals shape it:

1. **Strong** against human players. Strength comes first.
2. **Readable** enough that humans can study its strategies. That comes
   later, once a strong player exists.

Behaviour is learned: nothing hand-set beside the network decides play or
shapes its training signal, which is the game's outcome
([CLAUDE.md](CLAUDE.md), Principle 3).

## Quickstart

A new development machine also needs credentials, the secret guard,
Claude's state and the local data: see
[docs/new_machine.md](docs/new_machine.md).

```powershell
# 1. Environment: Python 3.11 or later (the desktop and CI run 3.13).
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
# The simulator's rules are a Rust core, installed as a wheel (needs a
# Rust toolchain, https://rustup.rs; docs/new_machine.md, step 5). The
# simulator does not run without it.
pip install ./rust/wesnoth_core

# 2. The test suite's fast tier, after every change.
pytest

# 3. Watch the reference player play one game against itself. The game
#    is exported as a .bz2 replay that Wesnoth opens with Load Game.
python tools/reference_player.py --ensure
python tools/sim_demo_game.py --checkpoint $(python tools/reference_player.py --path)
```

On a GPU box, torch comes with the CUDA image instead
(`pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`, docs/box_specs.md).

The checkpoints and the replay corpus live in the Hugging Face
repository `momom2/wesnoth-model-checkpoints`, which is private:
`reference_player.py --ensure` and the box scripts need an account with
access to it, logged in with `huggingface-cli login`.

CI (`.github/workflows/tests.yml`) runs the full suite, `pytest -m ""`,
on every push: the fast tier, the slow tier (which plays self-play
games) and the Rust tests against a wheel built from the pushed commit.

Matches run in the simulator (no Wesnoth needed), on a rented GPU box
(docs/box_specs.md) or on the desktop (below). On a box, a match of 40
decisive games between a checkpoint
and the reference player (`configs/reference_player.json`), both
players at the reference's decode (temperature 0, end_turn logit offset
-1.5):

```bash
python tools/reference_player.py --ensure      # fetch the reference checkpoint if missing
python tools/run_elo_batch.py \
    --label-a cand --spec-a training/checkpoints/cand.pt --raw-end-turn-offset-a -1.5 \
    $(python tools/reference_player.py --flags b) \
    --outdir eval_games/cand_vs_ref --games 40 --mcts-sims 0 \
    --raw-temperature-a 0 --raw-temperature-b 0 \
    --device cuda --jobs 20 --persistent-workers --shared-inference
python tools/elo_collect.py eval_games/cand_vs_ref --no-catalog
```

Every match game is drawn from the 21-map Ladder pool with fog, and both
factions are drawn uniformly from the six default-era factions
(`FORCED_FACTION` in `wesnoth_ai/rules/scenario_pool.py`; CLAUDE.md,
"Strength claims").

Imitation training is `tools/supervised_train.py` (its docstring gives
the reference recipe). Self-play runs on the desktop:
`scripts/simple_loop_local.py` for the rounds, and
`scripts/teach_legs_local.py` for the larger network's teaching from
stored games. Each script's docstring gives its command; their
registrations are `docs/simple_loop_prereg_20261117.md` and
`docs/large_network_prereg_20261204.md`.

A bare `git clone` can train: the simulator's runtime WML inputs are
committed, so no Wesnoth install is required for self-play. Wesnoth
itself is needed only for the eval bridge (below) and to watch exported
replays; `python main.py --check-setup` verifies that install.

### On the local Windows machine (RX 6600)

The desktop's RX 6600 plays the same match at no cost: 800 decisive
games in about 13 minutes (the small loop's match at round 1040; setup in
docs/new_machine.md, step 8). `scripts/match_local.py` is the whole
procedure in one command:
- the reference on side B, from `configs/reference_player.json`;
- the candidate on side A at the reference's decode and memory slots;
  another decode or memory is refused unless `--allow-decode-change`;
- 800 decisive games from seed 900000 on the local pool (96 games in
  flight, fp16 serving), at below-normal priority;
- then the PURE fit, the reference at 0, in `<out>/result.json`.

A re-run of the same command resumes, and a display-driver reset stops
the match. An attempt that a driver update ends is played again once the
driver has settled; three such ends in a row with no game played between
them stop it as a reset does (exit 5, a STOP file).
`--per-game-timeout-min` sets how long a game may run
before it is killed (run_elo_batch's own 20 minutes by default).
`--yield-gpu PCT` steps aside while another program uses the GPU and
resumes after quiet minutes (docs/local_machine_use_20261029.md).
The games record their fp16 serving (`infer_fp16`), so they never pool
with a box's bf16 games.

`--against LABEL CHECKPOINT` puts that checkpoint on side B in the
reference's place, at the reference's decode and memory slots. It reads
one candidate against another and says nothing against the reference, so
it is no strength claim.

```powershell
$env:HIP_VISIBLE_DEVICES = "1"    # device 0 is the CPU's integrated GPU
$py = "$env:USERPROFILE\venvs\wesnoth_rocm\Scripts\python.exe"
& $py scripts/match_local.py --label cand --checkpoint training/checkpoints/cand.pt --out "$env:USERPROFILE\wesnoth_runs\match_cand"
```

## Overview

**The simulator is the training path.**
[`tools/wesnoth_sim.py`](tools/wesnoth_sim.py) plays Wesnoth 1.18.4's
rules in-process, with no rendering and no engine subprocess. Every rule
lives in the Rust core (`rust/wesnoth_core`): commands, events, combat,
reach, vision, the observation and the encoding. Combat is bit-exact,
checked strike-for-strike against Wesnoth's `[mp_checkup]` oracle on
strict-sync replays, and replay reconstruction is checked against the
whole corpus command by command (`tools/diff_replay.py`).

**Self-play is a plain policy-gradient loop**
([`scripts/simple_loop_local.py`](scripts/simple_loop_local.py), since
2026-11-17). A round is some thousand games played by the current network,
sampling from its policy. A second network, the judge
([`tools/critic.py`](tools/critic.py)), then goes over them: it sees the
whole board, as no player does, and says before and after every decision who
is winning; it can do the same for a few more moves that the policy drew there
and did not play (`--beside`). Then it learns from them. One backward pass weighs each decision by what
the judge says it changed (`tools/pg_game_pass.py`), and one step of a set
length, measured by how much it changes the policy, is taken
(`tools/pg_adam_step.py`). Matches
read the network against the reference player. A network ten times larger is being taught
on that loop's stored games (`tools/pg_teach.py`, run by
[`scripts/teach_legs_local.py`](scripts/teach_legs_local.py)). It reads a
side's turn as one sequence, the board once and then what each decision
changes ([`wesnoth_ai/turn_form.py`](wesnoth_ai/turn_form.py)), and learns
the small network's whole law over the moves. The
search-based self-play (`tools/az_loop.py`, `tools/sim_self_play.py`,
`tools/mcts.py`) is no longer used for training.

**The model** is a transformer over tokenized state (per-unit, per-hex,
recruit-phantom, and global features). One forward produces the action
distribution (unit/recruit/end-turn slots, per-actor type, target hex,
weapon) plus a categorical **C51** value distribution over 51 atoms in
[-1, +1]; its mean is the value estimate and its standard deviation is
exposed as `cliffness`.

**Warm-start** comes from behavior cloning of 1.18.x human replays via
[`tools/supervised_train.py`](tools/supervised_train.py). Every
reference checkpoint so far is such an imitation product
(`configs/reference_player.json` names the current one), and self-play
started from it.

**Real Wesnoth is for evaluation and rule checks only.**
[`tools/live_vs_rca.py`](tools/live_vs_rca.py) plays a checkpoint live
against Wesnoth's default AI, the simulator mirroring the game from the
engine's log (plus `wesnoth_ai.wesnoth_interface` and the Lua add-on
under [`add-ons/wesnoth_ai/`](add-ons/wesnoth_ai/)). Training never
touches real Wesnoth.

## Layout

```
wesnoth_ai/       Core library: GameState/encoder/model/trainer, the
                  adapter to the Rust core, visibility, policy adapters,
                  the self-play rounds' step and loss (pg_*), the
                  RX 6600's kernels (imported as
                  `from wesnoth_ai.X import ...`).
tools/            Programs + the simulator: imitation, the self-play
                  passes, matches, replay extraction/reconstruction;
                  tools/analysis/ reads the measurements.
rust/             The simulator's rules (wesnoth_core).
tests/            pytest suite: the simulator, encoder, model, trainer
                  and tools on synthetic inputs and committed data; no
                  test launches Wesnoth. conftest.py bootstraps sys.path.
scripts/          Runners: the desktop's (the self-play rounds, the
                  teaching, matches) and the box's (rent_box.py,
                  *_box.sh).
configs/          The reference player, the imitation recipe, the bench
                  positions, ...
docs/             Plans, pre-registrations, measurements and the
                  Wesnoth rules catalog (index: docs/README.md).
training/         checkpoints/ (a few small tracked .pt files; the rest
                  on Hugging Face) and metrics/ (measurement records).
eval_games/       Records of past matches.
quarantine/       The training mechanisms set aside on 2026-09-03, and
                  their inventory.
signal_profiler/  Instruments that break the training signal down into
                  gradient amplitudes per part of the training system.
main.py           Setup/maintenance CLI (--check-setup, --clean-games).
wesnoth_src/      WML-only copy of the Wesnoth 1.18.7 data tree (runtime
                  subset tracked; CLAUDE.md, "Wesnoth data and rules").
add-ons/wesnoth_ai/   Lua side of the eval bridge.
```

## Where to look next

- **[docs/status.md](docs/status.md)** — where the project stands: what
  trains now, how it got here, the reference player, the open questions.
- **[CLAUDE.md](CLAUDE.md)** — the instructions: principles, rulings,
  the code map, and the working agreements.
- **[BACKLOG.md](BACKLOG.md)** — open items and older rulings.
- **[docs/README.md](docs/README.md)** — what each document in docs/ is,
  and the environment variables the code reads.
- **[docs/wesnoth_rules.md](docs/wesnoth_rules.md)** — catalog of
  Wesnoth-engine rules with verbatim source citations.
- **[docs/simple_loop_prereg_20261117.md](docs/simple_loop_prereg_20261117.md)**
  and **[docs/large_network_prereg_20261204.md](docs/large_network_prereg_20261204.md)**
  — the training that runs: the simple loop, and the larger network's
  teaching and own games;
  **[docs/plan_20260904.md](docs/plan_20260904.md)** — the standing
  rules of the 2026-09-04 plan;
  **[docs/box_specs.md](docs/box_specs.md)** — box shapes and measured
  throughput.
- **[docs/design_constants.md](docs/design_constants.md)** — where the
  derived magic numbers come from.

## Two things to get right

- **Coordinates:** Wesnoth is 1-indexed (WML, replays, Lua); Python is
  0-indexed internally. The ±1 conversion happens only where Wesnoth
  data enters or leaves Python: the WML and replay readers and writers
  and the live tools under `tools/` (listed in CLAUDE.md,
  "Wesnoth data and rules"). Game logic, the
  encoder and the model work in 0-indexed coordinates only.
- **Version pin:** `unit_stats.json` / `terrain_db.json` are committed
  1.18.4 scrapes. Unit stats might drift between releases and break combat
  parity — never re-scrape from a different Wesnoth version.
