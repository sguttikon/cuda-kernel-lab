---
paths:
  - "python/**/*.py"
  - "benchmarks/**/*.py"
  - "tests/**/*.py"
---
- **Style Guide:** Follow the **Google Python Style Guide** (`snake_case` functions/variables, `PascalCase` classes, `UPPER_CASE` constants; terse Google-style docstrings with `Args:`, `Returns:`, `Raises:`) enforced via `pyproject.toml` (`ruff` and `pyright`).
- **Typing & Paths:** Require type annotations on all public functions and use `pathlib.Path` instead of `os.path` string manipulation.
- **Reproducibility Hygiene:** Annotate NumPy tensor shapes in comments (`# (B, C, H, W)`), log commit hash, GPU (`RTX 4090 / sm_89`), clock state, random seeds, and library versions in benchmark outputs, and never assume bitwise GPU determinism. Use only permissively licensed upstream code and datasets.
