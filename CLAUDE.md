# CLAUDE.md — QuantUI

Onboarding for Claude Code (and other agents) working in this repo, **local or
cloud**. This is the short "where am I, what can I do, where do the plans live"
layer. Deep architecture lives in
[`.github/copilot-instructions.md`](.github/copilot-instructions.md) — read it
before touching `quantui/app.py`, the panel registry, or the viz backend router.

---

## Public repo; planning lives elsewhere

This repository — [`The-Schultz-Lab/QuantUI`](https://github.com/The-Schultz-Lab/QuantUI)
— is public: the package, tests, CI and packaging. It is the only thing that ships.

The maintainer's planning notes (session handoff, TODO, decisions, roadmaps) are
kept privately, outside this repo. A session that needs them gets them from its
environment; when you have them, start there for *what to work on next* and
*why past decisions were made*.

**Never name, link to, quote or copy that private material into this repo** —
not in code, comments, docs, tests, commit messages, PR text or issues.

---

## Environment setup

**Cloud / CI (pip, headless, CPU-only):**

```bash
python -m pip install --upgrade pip
pip install -e ".[pyscf,ase,dev,xtb,ts]"
```

This mirrors the Linux job in `.github/workflows/ci.yml`. A `SessionStart`
hook (`.claude/hooks/`) does this automatically on cloud sessions so the suite
and linters are runnable immediately. If the container's default `python` is
outside 3.9–3.11 (e.g. 3.13), a plain install fails (`pyscf-properties` does
not build), so the hook creates a 3.11 venv in `.venv` (via `uv`, else
`python3.11`), installs there and puts it on `PATH` for the session. By hand:
`uv venv -p python3.11 .venv && . .venv/bin/activate` and install as above.

**Local (conda):** use [`local-setup/environment.yml`](local-setup/environment.yml)
(env name `quantui`). On Linux/WSL PySCF comes from conda-forge.

Supported Python: **3.9 / 3.10 / 3.11**.

---

## Test & lint

```bash
pytest -m "not network and not weekly"   # what PR CI runs; add "and not slow and not notebook" for the fast inner loop
pytest tests/test_foo.py -n0  # one test, serial (breakpoints work; -n=auto is on by default)
pre-commit run --all-files    # file hygiene + nbstripout + black (26.5.1) + ruff (v0.16.0); mypy runs on pre-push and in CI
```

Test baseline: **~6219 passed / 11 skipped** for
`pytest -m "not network and not weekly"` (what PR CI runs; cloud, Python 3.11,
2026-12). `weekly`-marked tests (full backend cross-check, PyFock cases) run in
`.github/workflows/xcheck-weekly.yml`. `network`-marked tests
need internet (live PubChem) — skip them in the cloud.

---

## What a cloud session can and cannot do

The project distinguishes "code-complete" from "awaiting a real-app pass."
That line **is** the cloud/local boundary:

- **Cloud can do:** code changes, `pytest -m "not network"`, ruff/black,
  branches + PRs.
- **Local / HPC only — never mark "done" from the cloud:** Voilà live-rendering
  passes, H200/GPU (M-GPU) validation, NCShare/Apptainer deployment. Tag these as
  local follow-ups for the maintainer.

---

## Working discipline

- **Branch, don't push to `main`.** CI runs on PRs into `main`.
- **Commit + push before ending a session.** Cloud containers are ephemeral;
  uncommitted work is invisible to the next machine and is lost when the
  container is reclaimed. (This has bitten the project before.)
- **Commit identity.** Commits are authored and committed by `Claude <noreply@anthropic.com>` (`git config user.name Claude; git config user.email noreply@anthropic.com`; the cloud environment signs them, so GitHub shows them as Verified), with the maintainer credited by a `Co-authored-by: Jonathan Schultz <nccu-schultz-lab@users.noreply.github.com>` trailer. Never put a personal email or a Claude session link in this public repo's history.
- **Releasing.** Open a "Release X.Y.Z" PR (version in `pyproject.toml` and
  `quantui/__init__.py`, a `## [X.Y.Z] - date` CHANGELOG section). When it
  merges, `.github/workflows/release.yml` tags `vX.Y.Z`, creates the GitHub
  Release from that CHANGELOG section, publishes to TestPyPI then PyPI, and
  starts the installer build. To release an older commit: Actions → Release →
  Run workflow with `publish` ticked and `ref` set to the commit. A cloud
  session cannot push tags or create releases itself.
- **Keep the planning notes in sync.** If a change resolves or alters planned
  work, update the maintainer's planning notes in the same session (outside
  this repo).
- Do not create a PR unless asked.

---

## Key constraints (full list in copilot-instructions.md)

- **All UI logic lives in the package** — `QuantUIApp` in `quantui/app.py` plus
  its `quantui/app_*.py` companion modules; the notebook is a 3-cell launcher
  only (DEC-002).
- **In-app Plotly figures go through `quantui.plotly_embed.figure_html`
  (plotly.js loaded once per page from the installed package,
  `include_plotlyjs=False`); standalone exports inline it; never `"cdn"` or
  `"require"`** (DEC-010 as amended 2026-11-12, guarded by
  `tests/test_code_quality.py`).
- **Analysis panels are always visible; content is swapped, not containers
  shown/hidden** (DEC-009).
- **Offline-first:** the bundled molecule library and 3Dmol.js are vendored;
  network is only for optional live structure search.
