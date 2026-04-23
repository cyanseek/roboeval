"""Print a per-task breakdown for a libero-spatial result file."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def main() -> None:
    path = Path(sys.argv[1])
    r = json.loads(path.read_text(encoding="utf-8"))
    print(f"schema:      {r['schema_version']}")
    print(f"policy:      {r['policy_id']}@{r['policy_revision']}")
    print(f"suite:       {r['suite_id']}@{r['suite_revision']}")
    print(f"episodes:    {len(r['episodes'])}")
    print(f"wallclock_s: {r['wallclock_s']:.1f}")
    print(f"gpu:         {r['manifest']['gpu_model']}")
    print(f"python:      {r['manifest']['python_version']}")
    print(f"git_commit:  {r['manifest'].get('git_commit')}")
    print(f"pip_pkgs:    {len(r['manifest']['pip_freeze'])}")
    print()
    print("--- aggregated metrics ---")
    for m in r["metrics"]:
        arrow = "↑" if m.get("higher_is_better", True) else "↓"
        print(f"  {m['name']:20s} = {m['value']:.4f} {m.get('unit') or '':<10s} {arrow}")

    print()
    print("--- per-task success ---")
    tasks: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for ep in r["episodes"]:
        tasks[ep["task"]][1] += 1
        if ep["success"]:
            tasks[ep["task"]][0] += 1
    for t in sorted(tasks):
        s, n = tasks[t]
        print(f"  {t[:60]:60s} {s}/{n}")


if __name__ == "__main__":
    main()
