"""Genera config/ a partir de la configuración de agentic-dev-team y de las ampliaciones del caso.

agentic-dev-team lee una única carpeta de configuración (`--config`). Para no copiar a
mano su roles.yaml y que se desfase, este script:

1. toma models.yaml, routing.yaml, role_guides.yaml, roles.yaml y rubrics/ del framework
   instalado;
2. añade (o sustituye) las tareas de config/extra/*.yaml, rol a rol;
3. escribe el resultado en config/, con una cabecera que dice que es generado.

Es una utilidad determinista (nivel `none`): no llama a ningún modelo.

    python scripts/sync_config.py            # regenera config/
    python scripts/sync_config.py --check    # falla si config/ no está al día (CI)
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from filecmp import dircmp
from pathlib import Path

import yaml
from agentic_team.config import DEFAULT_CONFIG_DIR

ROOT = Path(__file__).resolve().parents[1]
EXTRA_DIR = ROOT / "config" / "extra"
OUT = ROOT / "config"
COPIED = ["models.yaml", "routing.yaml", "role_guides.yaml"]
HEADER = (
    "# GENERADO por scripts/sync_config.py: no lo edites a mano.\n"
    "# Base: roles.yaml de agentic-dev-team. Ampliaciones: config/extra/*.yaml.\n\n"
)


def merged_roles(base_dir: Path) -> dict:
    base = yaml.safe_load((base_dir / "roles.yaml").read_text(encoding="utf-8"))
    roles: dict = {}
    for f in sorted(EXTRA_DIR.glob("*.yaml")):
        data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        for role, rdata in data.get("roles", {}).items():
            meta = {k: v for k, v in rdata.items() if k != "tasks"}
            roles.setdefault(role, {"tasks": {}, **meta})
            roles[role]["tasks"].update(rdata.get("tasks", {}))
    for role, rdata in roles.items():
        target = base["roles"].setdefault(role, {"name": rdata.get("name", role),
                                                 "purpose": rdata.get("purpose", ""),
                                                 "tasks": {}})
        for key, spec in rdata.get("tasks", {}).items():
            target["tasks"][key] = spec
    return base


def write(dest: Path, base_dir: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in COPIED:
        shutil.copyfile(base_dir / name, dest / name)
    rubrics = dest / "rubrics"
    if rubrics.exists():
        shutil.rmtree(rubrics)
    shutil.copytree(base_dir / "rubrics", rubrics)
    text = yaml.safe_dump(merged_roles(base_dir), allow_unicode=True, sort_keys=False, width=100)
    (dest / "roles.yaml").write_text(HEADER + text, encoding="utf-8")


def differs(a: Path, b: Path) -> bool:
    cmp = dircmp(a, b, ignore=["extra"])
    if cmp.left_only or cmp.right_only or cmp.diff_files:
        return True
    return any(differs(a / d, b / d) for d in cmp.common_dirs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    base_dir = Path(DEFAULT_CONFIG_DIR)
    if a.check:
        with tempfile.TemporaryDirectory() as tmp:
            write(Path(tmp), base_dir)
            if differs(Path(tmp), OUT):
                sys.exit("config/ no está al día: ejecuta python scripts/sync_config.py")
        print("config/ al día")
        return
    write(OUT, base_dir)
    print(f"config/ regenerada desde {base_dir} + config/extra/*.yaml")


if __name__ == "__main__":
    main()
