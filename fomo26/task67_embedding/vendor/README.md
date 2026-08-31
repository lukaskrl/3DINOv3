`fomo_challenge_metrics` vendored verbatim from https://github.com/fomo26/fomo-metrics
(the organizers' own scoring package) at the commit cloned 2026-08-21.

Vendored rather than pip-installed because its `pyproject.toml` declares
`requires-python >= 3.12` and this repo's venv is 3.10. The code itself is pure
python + scikit-learn and runs unmodified on 3.10; only the metadata pin blocks the
install. Do NOT edit these files -- the whole point is that our local probe is scored
by exactly the code the leaderboard uses.
