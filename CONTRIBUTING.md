# Contributing

Thanks for considering a contribution.

## Ground rules
1. **Wrap, don't rewrite.** Adapters call upstream code (SimplerEnv, LIBERO, openpi, transformers). Core never reimplements a benchmark.
2. **Schema is sacred.** Any change to `EvalResult` is a breaking change and bumps the schema version.
3. **Reproducibility manifest is mandatory.** A result without `manifest` is not a result.
4. **Adapters are small.** Target ≤ 100 lines per adapter where possible.

## Dev setup
```bash
python -m venv .venv
. .venv/Scripts/activate     # PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
ruff check .
mypy src
```

## Adding a policy adapter
1. Subclass `roboeval.policies.base.Policy`.
2. Implement `load`, `reset`, `act`.
3. Add an entry-point in your package's `pyproject.toml` under `roboeval.policies`.
4. Add a conformance test (see `tests/test_conformance.py` once it lands in v0.1).

## Adding a suite adapter
1. Subclass `roboeval.suites.base.Suite`.
2. Yield `EpisodeSpec` from `iter_episodes()`.
3. Implement `reset(spec)`, `step(action)`, `close()`.
4. Add the entry-point under `roboeval.suites`.
