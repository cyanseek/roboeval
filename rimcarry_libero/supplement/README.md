# RimCarry on all 50 canonical starts per task

This supplementary evaluation uses the [original policy](https://github.com/cyanseek/roboeval/tree/014770911e1eb258009a6f22904dfa3bf34edc21/rimcarry_libero) unchanged. It covers 10 public LIBERO-Spatial tasks, the same 220-step budget and 50 initial states per task. The [leaderboard submission](https://github.com/sim-too-real/roboeval/pull/2) stays at 100 episodes.

| Group | Episodes | First success | Held after release | Control steps | Mean steps |
|---|---:|---:|---:|---:|---:|
| Additional starts reserved for this study | 300 | 300 | 300 | 47,825 | 159.42 |
| Starts in the 100-episode submission | 100 | 100 | 100 | 15,857 | 158.57 |
| Development indices, conservatively counted | 100 | 100 | 100 | 15,888 | 158.88 |
| All three groups | 500 | 500 | 500 | 79,570 | 159.14 |

The [group definitions](roboeval-extra.json) were fixed before evaluating the additional starts. Each task has 50 distinct initial-state hashes. The development group excludes the same ten offsets on every task from the additional assessment, including one offset used only for a smoke test on two tasks. All groups share the tasks, instructions and general layouts. These results cover this simulator and suite.

## What changed between runs

The upstream runner uses seed 0 and increments the per-episode seed in traversal order. Increasing starts per task changes that counter for the 90 overlapping episodes on tasks 1 through 9. Those 90 first-observation digests and traces differed. All 100 overlapping outcomes stayed successful. They took 15,857 control steps here and 15,861 in the original submission.

The expanded run took 79,570 control steps, ranging from 130 to 203 per episode. A separate replay matched each input digest, every action and each terminal step. After the first success, the replay continued the simulation for 60 more steps per episode. These 30,000 steps are separate from the score.

The scoring run completed in one pass. An interruption during replay left 418 complete records. The continuation script verified their hashes and outcomes before running the same replay function on the remaining 82 starts. The original audit then checked all 500 records together. The archive contains the continuation script, the digest of the first 418 records and the final summary digest.

## What counts as a held release

For each of the final 20 steps the suite must still report success, the two finger positions must indicate an opening above 65 mm and the end effector must be higher than 1,005 mm. Across those 10,000 observations the minimum opening was 78.96 mm and the minimum height was 1,017.55 mm. Under that definition 500/500 episodes passed. The [original replay script](../replay.py) implements the test.

During the first nine extra steps, 86 episodes temporarily lost the suite's success signal. The other 414 kept it for all 60 steps. By extra step 29, every episode met all three conditions continuously through step 60. Step numbers start at one.

## Check the published records

From the `rimcarry_libero` directory with Python 3.12, run the following command. It uses only the standard library.

```bash
python -I -B supplement/audit.py
```

This checks [episode and initialization hashes](verification.json), all 500 continuation records in [records.zip](records.zip), the grouping and the [replay summary](summary.json). The archive includes the exact experiment wrappers under `recorded/`. The Python files beside this guide have sorted imports. The audit checks the recorded hashes, imports and remaining syntax trees. The published records contain hashes of the initial states and traces. They omit simulator assets and camera images.

## Run the simulation

Use the [setup instructions](../README.md#reproduce) in this checkout. Finish the initial 100-episode run first. Stay in `rimcarry_libero` with that environment and `setup.sh` active. Keep the JSON and its adjacent directory of per-episode traces.

```bash
set -eu
export PYTHONPATH="$PWD:$PYTHONPATH"
trial=$(mktemp -d)
python supplement/extended.py inventory --output "$trial/full"
python supplement/extended.py run --output "$trial/full"
python supplement/extended.py check --output "$trial/full" --original results/rimcarry_libero_spatial.json
python supplement/check_release.py "$trial/full" --out "$trial/replay"
python supplement/check_release.py "$trial/full" --out "$trial/replay" --audit
```

Use the same software stack for a run and its replay. The check compares a replay with its own local run. Platform differences can affect rendering and physics across machines.
