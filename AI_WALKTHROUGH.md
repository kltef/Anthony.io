# State.io AI: a walkthrough of the current code

Written from the code as it is now (web build 61, Rust engine). Every file named here was read in full.
**Who's who.** "Anthony" in the docs is you, the developer; your play data was used to train the old
models. "Chris," "the play-tester," and "Fader" in the code and docs are the same person: your
play-tester, who renamed himself. The `fader` names in `tools/` and `BEAT_FADER.md` and the `chris`
names in `engine/` are all him. Where this doc says "the play-tester," it means him.

This doc replaces the older design docs (FINDINGS, BEAT_FADER, nightmare*.md, wasm_integration.md),
which describe the removed neural-net AI.

---

## 1. The big picture

1. The game (`src/web/index.html`) holds the real board. Once per AI decision, it packs the board into a
   shared buffer and sends it to a Web Worker.
2. The Worker runs a WebAssembly build of the Rust engine (`engine/`). The engine returns a list of orders.
3. The game applies those orders through the same checks a human's orders go through.

The engine has three parts:
- **Rules** (`rules.rs`): the single source of truth for how the game plays. The planner and the rollouts
  both run on it.
- **Opponent and policy code** (`policy.rs`, `chris.rs`): fast rule-of-thumb players. They're used as
  opponents inside rollouts and as the scripted tiers.
- **Decision makers** (`planner.rs` for Nightmare and Nightmare+; `search.rs` as an older option that no
  shipped tier uses).

### Which brain each tier uses (verified in the code)

| Tier | Brain in `LEVELS` (index.html ~839) | What actually plays |
|---|---|---|
| Easy | `base`, think 2.6 s | Scripted policy `base` (`policy.rs`) |
| Medium | `base`, think 1.4 s | Scripted policy `base` |
| Hard | `t2`, think 0.85 s | Scripted policy `t2` (from `data/policies.txt`) |
| Grandmaster | `t4`, think 0.5 s | Scripted policy `t4` |
| Nightmare | `plan:nightmare`, think 0.4 s | Planner, human input limits on |
| Nightmare+ | `plan:nightmare+`, think 0.05 s | Planner, no input limits, heavy settings |

Easy through Grandmaster do **not** use the planner. The planner tier entries for them exist in
`roster.rs` but aren't wired up (the commit that added the planner says they'll stay as they are until
their planner settings are calibrated).

A developer-only override in `index.html` (~line 1298) lets one phone swap Nightmare+'s planner options
using a saved `aiOverride` value. Players can't reach it.

---

## 2. The game side (`src/web/index.html`)

**`LEVELS`** (~839): one row per tier. Each has the brain, a `think` time (seconds between decisions) and
economy numbers (start troops, neutral troops, growth). Nightmare+ is marked `noAuto`, so the automatic
difficulty ladder never picks it.

**`engineStart`** (~1689): creates the Worker and loads the WASM bytes (`ENGINE_WASM_B64`, which
`engine/build.py` writes into the file). If WebAssembly or Workers are missing, it sets `engFailed` and
the game uses the fallback heuristic in `updateAI`.

**`engineSyncWorld`** (~1709): tells the engine about the map once per match. It sends the state count,
rule switches (Depth, adjacency, terrain, upgrades), the orb speed, each owner's growth rate, and every
state's position and neighbours. It then creates one brain per AI owner from `cfg.brain`.

**`engineRequest`** (~1721): packs the current board into the buffer. That's each state's owner, troops,
growth progress, cap tier, tile, invest tier and supply flag, plus up to 2000 orbs in flight. It also
tags the request with an `epoch`, which invalidates old replies when the match resets.

**`engineApply`** (~1731): unpacks the orders. Each one is checked against the current board (the owner
must still be the same) and then passed to `sendTroops`, `doInvest` or `doUpgrade`, the same functions a
human uses.

**`updateAI`** (~1752): for each AI owner, counts down a timer. When it fires, the timer resets to
`think` times a random 0.85–1.15 (so the rhythm isn't perfectly readable). It then sends a request if the
Worker is ready and nothing is already pending for that owner. The fallback heuristic lives here too:
it picks the adjacent target with the best score, favouring neutrals, rival AIs and special tiles.

**`window.__sioDebug`** is a read-only probe for automated tests. It can't change the game.

---

## 3. The interface between JavaScript and Rust (`ffi.rs`)

All data crosses in one shared array of 64-bit floats. `sio_world` loads the map and rules.
`sio_agent` creates a brain from a spec string such as `plan:nightmare+`. `sio_decide` runs one decision
and writes the orders back into the array. `sio_last_rollouts` reports how many simulations the last
decision ran.

---

## 4. The rules (`rules.rs`)

This is the game's physics. Everything else is built on it.

**Owners and cap.** Owner 0 is neutral. Owner 1 is the human. 2 and up are AI teams. Each owner's cap
starts at 150 troops and can be raised by upgrades to 175, 200, 225 or 250. A capital tile adds +40 to
the cap, and so does a fortress tile.

**Costs.** An upgrade costs `40 + 30 × level` troops. An invest costs `25 + 15 × tier` troops, up to tier 3.
Each invest tier adds 40% to that state's growth.

**Growth.** Owned states grow at their owner's rate, multiplied by the tile (capital 1.35, factory 1.6)
and the invest bonus. Neutrals don't grow, but they slowly restock up to 30 troops. Troops above the cap
bleed away quadratically (`0.06 × excess² / cap` per second).

**Supply.** Every 0.5 s, each owner's states are split into connected groups. The largest group is the
core. Any state outside it is off-supply: it defends at 85% strength and grows at 40% speed.

**Movement.** Sends follow Risk rules. You can attack only a state that borders yours. You can reinforce
only a state you reach through a chain of your own states. Orbs (troop groups in flight) travel in a
straight line at the orb speed. Once issued, an order can't be recalled.

**Combat.** Attack and defence use a Lanchester-style formula with exponent 1.5, so a big stack beats a
small one by more than the troop count alone. Terrain gives defenders a bonus (1.4× with two or fewer
neighbours, 1.2× with three). A fortress absorbs 25% of an incoming attack. `land_calc` resolves each
landing.

**Ordering.** Orbs that land in the same step resolve newest first, like the game.

**Helper functions the AI uses.**
- `project` predicts a state's owner and troops at a future time, counting growth and every orb already
  in flight.
- `need_to_take` gives the smallest whole troop count that captures a defended state.
- `legal` checks a move against the rules above.

---

## 5. The scripted policy (`policy.rs`)

A fast rule-of-thumb player. It's used three ways: as the Easy–Grandmaster brains, as the opponents
inside planner rollouts, and as the planner's built-in "portfolio" plans.

Each call runs four steps, in order:

1. **Defend.** If an enemy orb will take one of its states, it reinforces that state with a stack that
   arrives in time. If it can't hold the state, it evacuates the troops.
2. **Attack.** Each border state looks at its neighbours and scores each target as
   `capture value − troops lost − travel cost`. It attacks the best one if the score clears `theta`
   and the force is at least `margin` times what's needed. A guard keeps back part of the strongest
   adjacent enemy stack.
3. **Economy.** Safe states (no contact, nothing incoming) buy invests, and upgrades if the policy allows.
4. **Logistics.** Interior stacks above `forward_min` move toward the border state that needs them most.

The named styles (`PolicyParams`): **rush** (thin margins, all-out early), **economist** (invests, attacks
only with a big surplus), **farmer** (banks troops and only strikes at 2.5× the enemy's total), **turtle**
(never attacks the enemy). The tuned ones (`t0`–`t4`) are in `data/policies.txt`, produced by the league
tuner in `bin/tune.rs`.

---

## 6. The play-tester bot (`chris.rs`)

Built from the play-tester's exported games (the header of this file lists what it reproduces). It's an
opponent, not a tier. The same person is also called "Fader" in `tools/` and `BEAT_FADER.md`.

- **Strikes:** cheapest enemy or neutral target first. Neutrals need 1.3× what it takes. Enemies need
  6× (or 3× in the fitted version used by the planner). He can attack from several of his states at once
  (joint attacks), and can send half a stack instead of all of it.
- **Consolidation:** every other state in a connected territory sweeps its troops into one of two hub
  states on the front line.
- **Funnel:** the style he used to win on November 9. One spearhead stack takes the cheapest neighbour
  with everything it has, and every other state feeds the spearhead. The spearhead moves forward with
  each capture.

The planner's default opponent pool includes both styles, so Nightmare plans are tested against them.

---

## 7. The planner (`planner.rs`): what Nightmare and Nightmare+ run

This is the largest file, and the one that matters most. It makes each decision in five steps.

### Step 1: build the candidate list

Each candidate is a **plan**: a list of orders with firing times. The candidates are:

- **Wait** (do nothing). Always included as the baseline.
- **Continue**: whatever is left of the plan chosen last time, if its premises still hold.
- **Script plans**: the whole order set from each portfolio policy (`t4`, `rush`, `base`).
- **Strikes**: the main kind. A few feeder states send troops into a staging state next to a target. After
  a wait, the staging state hits the target with its whole stack. Waits come from `waits` (0, 3 and 7 s
  by default). Two extra variants send only what the capture needs plus a margin. Strikes are the core
  idea: under Lanchester combat, one big landing beats the same troops arriving in pieces.
- **Chains** (off by default): after a capture, the surviving stack rolls on into a second target.
- **Two-front plans** (off by default): two strikes that use separate states, combined into one plan.
- **Hold** (off by default): keep the biggest border stacks where they are, as a deterrent.
- **Direct orders**: single immediate sends, invests and upgrades. A send that the target can't survive
  is skipped (`no_hopeless`).

Anti-dither rules filter out moves that send troops straight back the way they came, or loop among your
own states. Stacks that just landed are "parked" for a while.

### Step 2: screen

Every candidate is played forward in the real rules against the first `screen` opponent samples.
Each rollout runs for `horizon` seconds (14 s by default). The decisions inside the rollout are made by
the scripted policy (`self_model`) for the planner's own side and by the sampled opponent for the
other side. The score checks the position at 25%, 50%, 75% and 100% of the horizon, weighted 0.1, 0.2,
0.3 and 0.4. The score blends the average result with the worst result (`pessimism`, 0.5 by default).

### Step 3: finals

The best `final_k` candidates, plus wait and the continued plan, are played against `samples` opponents.
A continued plan gets `commit_bonus` added to its score. A new plan has to beat waiting by `min_gain`.
If the AI has been stuck for `stall` seconds while the strongest opponent is stronger, it stops hedging
against the worst case and takes a capture plan that comes close to waiting.

Two selections can add randomness. `temperature` picks among near-equal finalists at random (weaker
tiers). `vary` does the same for new plans (Nightmare+).

### Step 4: refine

The chosen plan gets up to `refine` extra single orders. An extra order is kept only if it beats the plan
by `min_gain`.

### Step 5: fire and remember

Orders due now go out, subject to human input limits if they're on. The rest stay in the plan. Each
reinforcement and each big landing is recorded, for the anti-dither checks.

### Opponent sampling

Each decision draws `samples` opponents from the pool: a tuned policy, the Chris bot, rush, farmer,
default and economist. Samples after the pool is exhausted get randomised parameters (`noise`, 25%
by default). Each sample also gets a random starting phase, so the rollouts don't re-decide in lockstep.
`resample` keeps the same samples for a while (Nightmare+ keeps them for 1 s), so the choice doesn't flip
on sampling noise.

### The three planner tiers, side by side

| Setting | Nightmare | Nightmare+ | Notes |
|---|---|---|---|
| Decision cadence | 0.4 s | 0.05 s (`think` in the game is 0.05, the planner's own cadence is also 0.05) | |
| Human input limits | on | off | Nightmare: ≤2 targets per 0.5 s, ≤7 sends per 0.5 s, ≤10 per 1 s, ≤45 per 10 s; amounts snapped to All / Half / Quarter |
| Opponent samples | 6 (planner default) | 64 | |
| Finalists | 6 | 24 | |
| Sample reuse | none | 1 s | |
| Commit bonus | 0.04 | 0.08 | |
| Plan variety | none | `vary` 0.01 | |
| Strike timing jitter | none | 0–2 s | |
| Anti-dither | off | `settle` 6 s, `loop` on, `park` off | |
| Anti-stall | off | 20 s | |

Note: the planner's default `samples` is 6, and the Nightmare tier doesn't override it.

---

## 8. The search agent (`search.rs`)

An older, simpler decision maker. It tries each candidate order by rolling it forward against the
opponent models and keeps the best. No shipped tier uses it. It's useful as a comparison in the arena.

---

## 9. Setup, map, RNG (`setup.rs`, `map.rs`, `rng.rs`)

**`setup.rs`** reproduces the game's board generation. Neutrals get random troops in the range set by the
tier. The human's start goes on a random state. Each AI's start goes on the state farthest from all the
starts already placed. About 12% of neutrals get a special tile: 40% factory, 35% fortress, 25% capital.

**`map.rs`** holds state positions, the border graph, and the distance between every pair of states. The
map is capped at 64 states.

**`rng.rs`** is a small seeded random generator (xoshiro256**), so runs are repeatable.

---

## 10. The other programs in `engine/`

- `bin/arena.rs`: plays two brains head-to-head on a map with both seats swapped, so one side's position
  doesn't decide the result.
- `bin/hunt.rs`: searches for exploits by pitting a candidate against a set of opponents and recording
  the strategies that beat it. This is the tool for the "find the next hole" work.
- `bin/tune.rs`: league-based tuner for the scripted policies.
- `bin/conformance.rs`: replays recorded traces from the original JavaScript simulation through the
  engine, to check that the rules match the game exactly.
- `bin/bench.rs`, `bin/profile.rs`, `bin/watch.rs`: timing, profiling and a live decision viewer.

---

## 11. Where the "whack-a-mole" comes from

Several of the planner's Nightmare+ settings were added to close a specific win by the play-tester, not as
general fixes:

- **`loop=1`** blocks loops of any length, after he cycled stacks A→B→C→A on November 9.
- **`settle=6`** (anti-dither) blocks sending a stack straight back, after the same funnel games.
- **`stall=20`** (anti-stall) makes the AI attack when it's stuck, after he won by freezing it for 6 minutes.
- **The Chris and funnel opponents** in the pool are fitted to his November games, not to the current
  version of his style.

Each patch closes one hole. Nothing in the code searches for the next one. The planner's own commitments
also make it hard to see why it chose a move (the decision log only records the candidate's kind, stage
and target).

Other things that limit how strong it can get, from the code itself:

- The opponent models are scripted, not learned, and there's no model of a human player.
- The planner's own follow-up moves inside rollouts come from a fixed policy (`self_model`), not from a search.
- The evaluation is a formula (troops plus 45× growth), not learned.
- Nightmare+ has no input limits, so it can act faster than a person.

---

## 12. Reading order

If you want to go through the code in order, start with:

1. `engine/src/rules.rs`: the physics. Everything depends on it.
2. `engine/src/policy.rs`: the simplest player, to see the vocabulary.
3. `engine/src/chris.rs`: the play-tester bot.
4. `engine/src/planner.rs`: the decision maker. Read `decide` (the five steps) first, then `rollout`,
   then `strikes`.
5. `engine/src/roster.rs`: the tier settings, to match the table in section 7.
6. `engine/src/ffi.rs` and `src/web/index.html` (`engineSyncWorld`, `engineRequest`, `engineApply`,
   `updateAI`): how it's wired into the game.
