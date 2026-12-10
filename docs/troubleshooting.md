# Troubleshooting

## `ModuleNotFoundError: No module named 'nba_shots'`

**Fix:** put `PYTHONPATH=src` before commands, from the repo root:

```bash
PYTHONPATH=src uv run --frozen --all-extras python -m pytest -q
PYTHONPATH=src uv run --frozen --all-extras nba-shots --help
export PYTHONPATH=src   # or set it once for the terminal session
```

**Symptom:** `pytest` or `nba-shots` worked before, then fails, often on and off.
`uv sync` doesn't help.

**Cause:** `.venv` finds `src/` through a `.pth` file, and Python skips `.pth` files marked
hidden. On macOS, something outside the repo can keep setting that hidden flag. To check:

```bash
ls -lO .venv/lib/python3.11/site-packages/*.pth
```

If the output shows `hidden`, this is the problem. `chflags nohidden` doesn't last: in our
case the flag came back within a second.
