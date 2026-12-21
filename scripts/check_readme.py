"""Run every ```python block of README.md, in order, and check python/README.md is a copy.

Usage: python scripts/check_readme.py   (needs the package and the `benchmarks` extra)
"""

import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parents[1]
readme = (root / "README.md").read_text(encoding="utf-8")
if (root / "python" / "README.md").read_text(encoding="utf-8") != readme:
    sys.exit("python/README.md differs from README.md: copy it (PyPI shows python/README.md)")

blocks = re.findall(r"```python\n(.*?)```", readme, re.S)
namespace: dict = {}
for i, block in enumerate(blocks, 1):
    try:
        exec(compile(block, f"README.md, python block {i}", "exec"), namespace)  # noqa: S102
    except Exception as exc:  # noqa: BLE001 - report any failure
        sys.exit(f"README.md python block {i} failed: {exc!r}")
print(f"README.md: {len(blocks)} python blocks ran")
