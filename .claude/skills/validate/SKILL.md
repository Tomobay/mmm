---
name: validate
description: Run the mmm project's full quality gate — ruff, mypy, bandit, and pytest — using the project .venv. Use before commits/PRs or when the user asks to validate, lint, type-check, or run the checks. Defaults to the fast test suite (skips the slow pymc tests); pass "full" to include them.
disable-model-invocation: true
---

# validate — mmm quality gate

Run the exact checks mandated by `CLAUDE.md`, in order, using the project
virtualenv at `.venv`. Stop and report on the first failing gate (don't hide
later failures behind an early one — but surface the first failure prominently).

## Arguments

- `full` (or `--full`): include the slow `@pytest.mark.pymc` tests (model build +
  NUTS sampling). Default skips them for a fast pre-commit loop.

## Steps

Run from the repo root. Use `.venv/bin/...` (system `python` is not available).

1. **Lint** — `.venv/bin/ruff check src tests`
2. **Type check** — `.venv/bin/mypy`
3. **Security** — `.venv/bin/bandit -r src -ll`
4. **Tests**
   - default (fast): `.venv/bin/python -m pytest -m "not pymc"`
   - `full`: `.venv/bin/python -m pytest`

## Reporting

- Summarize each gate as ✅ pass / ❌ fail with the key output (counts, first
  errors). Quote ruff/mypy/bandit findings with `file:line`.
- If a gate fails, give the minimal next action to fix it. Do **not** auto-edit
  source as part of this skill — it only verifies.
- End with an overall verdict: ready to commit / not ready (and why).

> Note: the fast suite omits PyMC sampling, so a green fast run does **not**
> guarantee the Bayesian model still samples — run `validate full` (or rely on CI)
> before merging changes to `model.py` / `pipeline.py`.
