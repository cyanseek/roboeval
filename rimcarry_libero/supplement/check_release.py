"""Repeat all 500 episodes from extended.py on the same machine.

Run only after extended.py check. Use the original released replay code for
exact input and action matching, then continue 60 steps after each success.
Do not overwrite an earlier run, even if any comparison fails.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path

from extended import EXPECTED, NAME, metrics, section
from roboeval.hashing import content_hash
from roboeval.registry import load_policy
from roboeval.schema import EvalResult
from roboeval.suites.libero_spatial import LiberoSpatialSuite

from replay import compare_actions, held, record, run
from rimcarry.policy import RimCarry


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_row(i, case, when, trace):
    assert 0 <= i < 500 and when["episode_id"] == case.episode_id
    assert when["steps"] == case.steps and when["success"] == case.success
    assert when["trace_sha256"] == checksum(trace)
    compare_actions(case, json.loads(trace.read_bytes()))
    tail = when["continuation"]
    assert len(tail) == (60 if case.success else 0)
    for state in tail:
        assert type(state["success"]) is bool
        assert math.isfinite(state["width_m"]) and math.isfinite(state["height_m"])
    assert when["retained"] == held(tail)
    return Counter(
        episodes=1,
        steps=case.steps,
        success=int(case.success),
        extra_steps=len(tail),
        stable=int(when["retained"]),
    )


def evaluate(root, destination, audit):
    path = root / NAME
    sealed = checksum(path)
    prior = root / "verification.json"
    assert prior.is_file()
    program = Path(__file__).with_name("extended.py")
    result = EvalResult.model_validate_json(path.read_bytes())
    assert result.policy_revision == EXPECTED == RimCarry.revision
    assert result.policy_id == RimCarry.name and result.manifest.seed == 0
    assert result.suite_id == "libero-spatial"
    assert result.suite_revision == LiberoSpatialSuite.revision
    assert len(result.episodes) == 500
    receipt_500 = json.loads(prior.read_bytes())
    assert receipt_500["result"] == content_hash(result)
    assert len(receipt_500["cases"]) == 500
    assert result.tags["wrapper_sha256"] == checksum(program)
    assert [m.aggregate(result.episodes) for m in metrics()] == result.metrics
    if not audit:
        destination.mkdir()
        suite = LiberoSpatialSuite(episodes_per_task=50, max_steps=220)
        policy = load_policy(result.policy_id)()
        policy.load()
        iterator = suite.iter_episodes(seed=0, n=500)
    else:
        assert destination.is_dir()
        iterator = iter([None] * 500)
    summary = {}
    failures = []
    digests = {}
    try:
        for i, (spec, case) in enumerate(zip(iterator, result.episodes, strict=True)):
            task, index = divmod(i, 50)
            key = f"libero-spatial-t{task:02d}-e{index:03d}"
            assert case.episode_id == key and case.seed == i
            name = f"episode-{i:03d}.json"
            trace = path.with_suffix(".episodes") / name
            original = receipt_500["cases"][i]
            assert original["case"] == key and original["trace"] == checksum(trace)
            assert original["steps"] == case.steps and original["success"] == case.success
            out = destination / name
            if not audit:
                row = run(suite, policy, spec, case, trace, True)
                record(out, row)
            stored = json.loads(out.read_bytes())
            total = verify_row(i, case, stored, trace)
            for group in ("all", section(index), f"task-{task}"):
                summary.setdefault(group, Counter()).update(total)
            if not stored["retained"]:
                failures.append(key)
            digests[name] = checksum(out)
            if not audit:
                print(i, key, case.steps, case.success, stored["retained"], flush=True)
    finally:
        if not audit:
            suite.close()
    assert set(digests) == {p.name for p in destination.glob("episode-*.json")}
    assert len(digests) == summary["all"]["episodes"] == 500
    assert summary["remaining"]["episodes"] == 300
    assert summary["comparison"]["episodes"] == 100
    assert summary["development"]["episodes"] == 100
    assert checksum(path) == sealed
    report = dict(
        release=EXPECTED,
        script=checksum(Path(__file__)),
        source=checksum(program),
        verification=checksum(prior),
        result_sha256=sealed,
        content_hash=content_hash(result),
        groups=summary,
        not_retained=failures,
        files=digests,
    )
    receipt = destination / "summary.json"
    if audit:
        assert json.loads(receipt.read_bytes()) == report
    else:
        record(receipt, report)
    print(dict(summary["all"]), dict(summary["remaining"]), checksum(receipt))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Output directory from extended.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", action="store_true", help="Reread an existing replay only")
    args = parser.parse_args()
    evaluate(args.source, args.out, args.audit)
