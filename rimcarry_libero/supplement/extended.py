"""Supplementary 10 x 50 evaluation. Keep separate from the 10 x 10 entry.

Use with the frozen RimCarry release. Place next to evaluate.py or add its
directory to PYTHONPATH after sourcing the setup script. No model fitting.
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from roboeval.hashing import content_hash
from roboeval.metrics.standard import (
    ActionJerk,
    ActionSaturation,
    EpisodeLength,
    SuccessRate,
)
from roboeval.runner import run_eval
from roboeval.schema import EvalResult
from roboeval.suites.libero_spatial import LiberoSpatialSuite

from evaluate import RecordedRimCarry
from replay import compare_actions, record
from rimcarry.policy import RimCarry

ROOT = "rimcarry_extended"
NAME = ROOT + ".json"
DEV = (10, 11, 12, 17, 20, 22, 30, 34, 40, 49)
EXPECTED = "cabdfa9fb97c7a3dc59eb5248b630577cbfc1dcf575b5a48aa4765f3c057d346"


def section(i):
    return "comparison" if i < 10 else "development" if i in DEV else "remaining"


def init_report(output):
    # Run in a separate process without instantiating the policy. Only retain
    # the hashes of the canonical arrays (no poses or simulator state).
    import torch
    from libero.libero import benchmark

    LiberoSpatialSuite._patch_torch_load_for_libero()
    bm = benchmark.get_benchmark_dict()["libero_spatial"]()
    assert bm.n_tasks == 10
    facts = {}
    for t in range(10):
        states = bm.get_task_init_states(t)
        assert len(states) >= 50
        keys = []
        for s in states[:50]:
            v = np.asarray(s.detach().cpu().numpy() if isinstance(s, torch.Tensor) else s)
            assert np.issubdtype(v.dtype, np.floating) and np.isfinite(v).all()
            keys.append(sha256(v.astype("<f8").tobytes()).hexdigest())
        old = {x for i, x in enumerate(keys) if section(i) != "remaining"}
        new = [x for i, x in enumerate(keys) if section(i) == "remaining"]
        facts[str(t)] = dict(
            available=len(states),
            digest=keys,
            distinct=len(set(keys)),
            distinct_extra=len(set(new) - old),
            repeated_with_seen=sorted(
                i for i, x in enumerate(keys) if section(i) == "remaining" and x in old
            ),
        )
        print(t, len(states), len(set(keys)), len(set(new) - old), flush=True)
    record(output / "starts.json", facts)


def metrics():
    return [SuccessRate(), EpisodeLength(), ActionJerk(), ActionSaturation()]


def evaluate(output):
    result_file = output / NAME
    trace = result_file.with_suffix(".episodes")
    assert not result_file.exists()
    trace.mkdir()
    policy = RecordedRimCarry(trace)
    suite = LiberoSpatialSuite(episodes_per_task=50, max_steps=220)
    try:
        results = run_eval(
            policy=policy,
            suite=suite,
            metrics=metrics(),
            seed=0,
            command="python extended.py run --output extended",
            n_episodes=500,
        )
    finally:
        policy.flush()
        suite.close()
    assert policy.count == len(results.episodes) == 500
    results.tags.update(
        {
            "assessment": "local supplement, includes development starts",
            "wrapper_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "episodes_per_task": "50",
        }
    )
    with result_file.open("x", encoding="ascii", newline="\n") as f:
        f.write(results.model_dump_json(indent=2) + "\n")
    assert content_hash(EvalResult.model_validate_json(result_file.read_bytes())) == content_hash(
        results
    )
    print("seal", content_hash(results), flush=True)


def check(output, original):
    path = output / NAME
    result = EvalResult.model_validate_json(path.read_bytes())
    assert len(result.episodes) == 500 and result.policy_revision == EXPECTED
    assert result.tags["wrapper_sha256"] == sha256(Path(__file__).read_bytes()).hexdigest()
    assert result.suite_id == "libero-spatial" and result.policy_id == RimCarry.name
    assert result.suite_revision == LiberoSpatialSuite.revision and result.manifest.seed == 0
    assert [m.aggregate(result.episodes) for m in metrics()] == result.metrics
    starts = json.loads((output / "starts.json").read_bytes())
    trace = path.with_suffix(".episodes")
    assert len(list(trace.glob("episode-*.json"))) == 500
    prior = EvalResult.model_validate_json(original.read_bytes())
    assert prior.policy_revision == EXPECTED and prior.suite_revision == result.suite_revision
    assert len(prior.episodes) == 100 and prior.manifest.seed == 0
    totals = {}
    transcripts = []
    differences = []
    for j, e in enumerate(result.episodes):
        t, i = divmod(j, 50)
        assert e.seed == j and e.episode_id == f"libero-spatial-t{t:02d}-e{i:03d}"
        data = (trace / f"episode-{j:03d}.json").read_bytes()
        rows = json.loads(data)
        compare_actions(e, rows)
        init = starts[str(t)]["digest"][i]
        transcripts.append(
            dict(
                case=e.episode_id,
                state=init,
                obs=rows[0][0],
                trace=sha256(data).hexdigest(),
                steps=e.steps,
                success=e.success,
            )
        )
        for group in ("all", section(i), f"t{t}", f"t{t}-{section(i)}"):
            totals.setdefault(group, Counter()).update(
                n=1, success=int(e.success), steps=e.steps, capped=int(e.steps == 220)
            )
        if i < 10:
            k = 10 * t + i
            p = prior.episodes[k]
            assert p.episode_id == e.episode_id and p.task == e.task
            baseline = (original.with_suffix(".episodes") / f"episode-{k:03d}.json").read_bytes()
            if (baseline, p.success, p.steps) != (data, e.success, e.steps):
                differences.append(
                    dict(
                        episode=e.episode_id,
                        steps=[p.steps, e.steps],
                        success=[p.success, e.success],
                        same_initial_sensor=json.loads(baseline)[0][0] == rows[0][0],
                    )
                )
    assert [totals[k]["n"] for k in ("all", "comparison", "development", "remaining")] == [
        500,
        100,
        100,
        300,
    ]
    report = dict(
        totals=totals,
        result=content_hash(result),
        comparison=content_hash(prior),
        cases=transcripts,
        trace_differences=differences,
        distinct_extra=sum(a["distinct_extra"] for a in starts.values()),
        failed=[e.episode_id for e in result.episodes if not e.success],
    )
    record(output / "verification.json", report)
    for group in ("all", "comparison", "development", "remaining"):
        print(group, dict(totals[group]))
    print("trace differences", len(differences))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    ap = ArgumentParser()
    ap.add_argument("action", choices=("inventory", "run", "check"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--original", type=Path)
    opt = ap.parse_args()
    assert RimCarry.revision == EXPECTED
    if opt.action == "inventory":
        opt.output.mkdir(parents=True)
        init_report(opt.output)
    elif opt.action == "run":
        evaluate(opt.output)
    else:
        check(opt.output, opt.original)
