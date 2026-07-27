# Contributing

## Dev setup

```bash
uv sync --extra dev
uv run playwright install chromium   # only needed for the frontend smoke test
```

## Running checks

```bash
uv run pytest                                   # full test suite
uv run pytest --cov=aphrodite --cov-report=term-missing --cov-fail-under=90
uv run ruff check .                             # lint
uv run ruff format .                            # format
uv run mypy --strict src/                       # type check
uv run pytest benchmarks/ --benchmark-only       # benchmarks (not run by default)
```

All four checks (pytest, ruff check, ruff format --check, mypy --strict)
must pass before a PR merges — this is enforced in CI
(`.github/workflows/ci.yml`).

## Conventions

- SI units everywhere internally; conversions only at I/O boundaries
  (see `constants.py`'s module docstring).
- Every `StateVector` is frame-tagged (`Frame.ECI`, `Frame.ECEF`, ...) —
  never pass a raw `np.ndarray` across a frame boundary without an
  explicit transform from `frames.py`.
- Degenerate geometry, non-convergence, and out-of-range inputs raise
  typed exceptions (`LambertGeometryError`, `KeplerConvergenceError`, ...)
  — never a silently-propagated `NaN`.
- New force models implement the `ForceModel` protocol
  (`propagation/forces.py`) and compose into `CompositeForceModel` — they
  should not require changes to `Propagator`.
- Cite sources in code comments next to any formula transcribed from a
  textbook (Vallado, Curtis), including the algorithm/page number where
  practical.
