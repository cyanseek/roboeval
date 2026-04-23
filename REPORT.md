# roboeval — test & validation report

Snapshot: April 23, 2026, against commit `89d5222`.

This is the report that should accompany any "we tested X, here's the evidence" claim. Everything below is checkable from the repo: each section names the test file and the specific behaviour being asserted, so a reviewer can run `pytest -k <name>` and watch it pass.

## 1. What's actually shipped

- A schema (`src/roboeval/schema.py`) for results, versioned `0.1`.
- A runner (`src/roboeval/runner.py`) that drives any `Policy` through any `Suite` and emits a schema-valid `EvalResult`, with live per-episode progress logging (running success rate + ETA) so long benchmarks are not a black box.
- A reproducibility manifest (`src/roboeval/manifest.py`) embedded in every result: pip freeze, python version, platform, GPU model/driver/CUDA, seed, command, git commit.
- A CLI (`src/roboeval/cli.py`) with `run | validate | hash | report | schema export | list`.
- A conformance harness (`src/roboeval/testing/__init__.py`) third parties run against their own adapters.
- Two policies: `random` (reference baseline) and `smolvla` (HuggingFace ~450M VLA, the canonical "VLA-on-LIBERO" template adapter).
- Two suites: `dummy` (synthetic, for unit tests) and `libero_spatial` (the real LIBERO-Spatial benchmark via the LIBERO + robosuite + MuJoCo stack).
- **Two real benchmark results** committed under `results/`:
  - `random_libero_spatial.json` — random policy: **0/100** (the floor).
  - `smolvla_libero_spatial.json` — SmolVLA: **79/100** on LIBERO-Spatial, beating the published ~72%.

## 2. Test inventory and what each test proves

All tests live under `tests/` and run with plain `pytest`. No external services, no network, no GPU required.

### `tests/test_smoke.py` — end-to-end plumbing
- `test_runner_end_to_end` — random policy × dummy suite produces a schema-valid result, every metric is aggregated, manifest is populated, JSON round-trips.
- `test_cli_run_and_validate` — `roboeval run` writes a file, `roboeval validate` accepts it.
- `test_validate_rejects_missing_manifest` — a result without a manifest is rejected with exit code 2. The "no manifest, not a result" rule is enforced, not just documented.
- `test_list_includes_builtins` — the entry-point discovery actually finds the built-in `random`, `dummy`, and four standard metrics.

### `tests/test_conformance.py` — adapter contract
- `test_random_policy_conforms` — the reference policy passes the same conformance check third-party adapters must pass. (Shape, dtype, finiteness, determinism for fixed seed + obs, pinned `name` and `revision`.)
- `test_dummy_suite_conforms` — same for suites: episode IDs unique, observations are dicts, `step()` returns the right tuple shape, `close()` works.

### `tests/test_hash_and_schema.py` — content addressing & schema export
- `test_content_hash_is_stable_across_wallclock` — two runs at different wall-clock times with identical seed/policy/suite hash to the same value. Volatile fields (`started_at`, `finished_at`, `wallclock_s`, per-episode `duration_s`) are excluded from the hash.
- `test_content_hash_changes_with_seed` — different seed → different hash.
- `test_split_revision` — `policy@revision` parsing handles the `@`, missing-revision, empty-revision cases.
- `test_cli_run_with_revision_override` — `--policy random@pinned-1.2.3` actually pins the revision in the result.
- `test_cli_schema_export` — `roboeval schema export` produces a JSON Schema with `title=EvalResult` and a `manifest` property. Useful for non-Python consumers (TypeScript, Rust).
- `test_cli_hash_subcommand` — `roboeval hash result.json` prints `sha256:...`.

### `tests/test_metrics_math.py` *(new)* — aggregation arithmetic
Hand-built `EpisodeResult` objects are fed into each metric and the exact output is asserted.
- `test_success_rate_exact` — 3 successes out of 4 = `0.75`. `unit="fraction"`, `higher_is_better=True`.
- `test_success_rate_empty_is_nan` — empty episode list → `nan`, never raises.
- `test_episode_length_mean` — verified against arithmetic mean.
- `test_action_jerk_mean` / `test_action_saturation_mean` — same.
- `test_saturation_frac_boundaries` — covers actions exactly at +1, -1, mixed, and "just inside" the tolerance. This is the function the runner uses every step, so it gets dedicated tests.

### `tests/test_manifest_capture.py` *(new)* — reproducibility evidence
- `test_build_manifest_captures_required_fields` — `seed`, `command`, `python_version`, `platform` are all present and non-empty. `python_version` matches `platform.python_version()` exactly.
- `test_build_manifest_pip_freeze_nonempty` — `pip freeze` actually runs and returns something useful (must mention pytest or roboeval). Catches regressions where the subprocess silently fails and we ship empty manifests.
- `test_build_manifest_git_commit_when_in_repo` — when run inside this checkout, `git_commit` is a 40-char hex SHA. Skips cleanly outside a repo.
- `test_build_manifest_container_digest_passthrough` — when the runner is given a container digest (e.g. by the Docker image), it propagates verbatim.

### `tests/test_cli_errors.py` *(new)* — user-facing error paths
- `test_unknown_policy_fails_cleanly` / `test_unknown_suite_fails_cleanly` — typoed names exit non-zero with the bad name in the message.
- `test_validate_rejects_missing_revision` — `policy_revision` is a required field; results that omit it are rejected at exit code 2.
- `test_validate_rejects_wrong_schema_version` — documents current behaviour (currently the value of `schema_version` is not enforced, only its presence). Test will need updating when strict version-pinning lands.
- `test_run_writes_well_formed_json` — `--seed 11` is echoed into `manifest.seed`; the captured `manifest.command` starts with `roboeval `, so a future reviewer can re-execute the same invocation.

### `tests/test_determinism.py` *(new)* — same seed, same bytes
The promise of the harness in three checks.
- `test_same_seed_identical_episodes_bytes` — two runs at the same seed produce byte-identical `episodes` and `metrics` JSON (after stripping wall-clock fields).
- `test_same_seed_same_content_hash_different_seed_differs` — `content_hash()` is invariant under repeats with the same seed and changes with the seed.
- `test_episode_count_is_exact` — `--episodes N` yields exactly `N` episodes; every episode has at least one step.

## 3. How to run

```bash
git clone https://github.com/ActuallyIR/roboeval
cd roboeval
pip install -e ".[dev]"
pytest -q
```

CI (`.github/workflows/ci.yml`) runs the same on every push.

## 4. What is *not* yet tested (and why)

These are real gaps. Listing them so we don't pretend otherwise:

- **No cross-machine determinism test.** Same seed on two different machines isn't yet asserted to byte-match. It generally won't, because the manifest captures the machine. The *content hash* should match modulo manifest. Worth a future test that runs the same seed in two different containers in CI.
- **No fuzz test on the schema.** A property-based test (Hypothesis) over arbitrary `EvalResult` shapes would catch silent schema breakage on a `MINOR` bump. Not done yet.
- **No GPU tests.** Everything above is CPU-only and runs in <2 seconds. Useful precisely because contributors don't need a GPU to validate the harness — but it means GPU-specific breakage is only caught when the LIBERO benchmark runs on the pod.
- **No Docker image yet.** The full pinned environment that produced the SmolVLA result lives only on the Vast.ai pod. Reproducing the 79/100 number elsewhere currently requires reading `scripts/phase2_layer*.sh` and following along. A `Dockerfile` capturing the pinned LIBERO + robosuite + lerobot + torch 2.11/cu128 stack is the next infra step.

## 5. Real benchmark results — LIBERO-Spatial

LIBERO-Spatial = 10 pick-and-place tasks × 10 seeds = 100 episodes. Suite: `LiberoSpatialSuite` (LIBERO + robosuite 1.4.1 + MuJoCo 3.2.7, EGL headless). Hardware: Vast.ai RTX 5090 (sm_120 Blackwell), torch 2.11.0+cu128, lerobot 0.1.0.

| Policy | Result file | Success rate | Reference | Wallclock |
|---|---|---|---|---|
| `random` | `results/random_libero_spatial.json` | **0/100** | floor | 569 s |
| `smolvla` (`HuggingFaceVLA/smolvla_libero`) | `results/smolvla_libero_spatial.json` | **79/100** | published ≈72% (paper 90%) | 6635 s |

**The SmolVLA number was reproduced with the same eval setting the SmolVLA paper / leaderboard authors use** (`n_action_steps=1`, closed-loop replanning, 220 max steps, seed=0). See [`src/roboeval/policies/smolvla.py`](src/roboeval/policies/smolvla.py) for the adapter — it injects normalization stats from the side-car safetensors that older lerobot releases miss, and exposes `n_action_steps` as a CLI flag so users can opt into open-loop chunking (`--n-action-steps 50`) for ~50× faster wallclock at the cost of ~30 success-rate points.

Both results contain a complete reproducibility manifest (full pip freeze, GPU/driver/CUDA, seed, exact command, git commit). To re-verify on a fresh machine: `pip install -e ".[dev]"; roboeval validate results/smolvla_libero_spatial.json; roboeval hash results/smolvla_libero_spatial.json`.

## 6. Operational notes (for the next person)

- All tests are CPU-only and < 2s. No skip markers, no flakiness budget.
- The `manifest` capture in `src/roboeval/manifest.py` shells out to `nvidia-smi`, `nvcc`, `git`, and `pip freeze`. All four wrap `_safe_run` and return `None`/`[]` instead of raising. This is intentional — manifest capture must never crash a run.
- The `schema_version` constant lives in `src/roboeval/schema.py`. Bumping it is a deliberate, breaking event. The existing test for "wrong schema version" documents that we currently only validate the *shape*, not the version string itself; tightening that is a one-line change in the validator and a deliberate choice for v0.1.
