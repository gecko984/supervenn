# Changelog

All notable changes to supervenn are documented in this file.

## [0.6.0] - 2026-12-24

### Added

- Inline type information and a `py.typed` marker, checked with strict mypy.
- A reproducible uv development environment, Ruff linting, and GitHub Actions CI.
- CI coverage for Python 3.11 through 3.15.
- Manual PyPI publishing with Trusted Publishing and a protected `pypi` environment.
- A deterministic iterated local search for gap-minimizing column and set ordering.

### Changed

- Replaced the randomized greedy algorithm behind `'minimize gaps'` with the iterated local search.
- Replaced `setup.py` with PEP 621 metadata in `pyproject.toml` and the Hatchling build backend.
- Updated the README for current defaults, labels, axis keys, and the release workflow.

### Deprecated

- The `seeds` and `noise_prob` arguments no longer affect `'minimize gaps'` ordering and will be removed in a
  future release.

### Fixed

- Randomized column ordering no longer modifies NumPy's global random state.
- Randomized ordering now improves its best candidate with local search, addressing intermittent
  quality-test failures.

### Removed

- Python 2.7 and Python 3.6–3.10 support. Python 3.11 or newer is now required.
- The obsolete pandas `iteritems()` compatibility fallback.

## [0.5.0] - 2024-04-04

### Added

- `make_sets_from_chunk_sizes` for constructing sets from intersection-size tables.
