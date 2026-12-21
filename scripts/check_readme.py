"""Run every ```python block of README.md and of the tutorial, and check python/README.md.

Each document's blocks run in order in their own namespace.
Usage: python scripts/check_readme.py   (needs the package and the `benchmarks` extra)
"""

import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parents[1]
readme = (root / "README.md").read_text(encoding="utf-8")
if (root / "python" / "README.md").read_text(encoding="utf-8") != readme:
    sys.exit("python/README.md differs from README.md: copy it (PyPI shows python/README.md)")

DOCUMENTS = ["README.md", "docs/guide/tutorial.md"]

for doc in DOCUMENTS:
    text = (root / doc).read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    namespace: dict = {}
    for i, block in enumerate(blocks, 1):
        try:
            exec(compile(block, f"{doc}, python block {i}", "exec"), namespace)  # noqa: S102
        except Exception as exc:  # noqa: BLE001 - report any failure
            sys.exit(f"{doc} python block {i} failed: {exc!r}")
    print(f"{doc}: {len(blocks)} python blocks ran")
