"""Genera .claude/ (subagentes, comandos /tarea y /oleada, hooks) para ESTE repositorio.

El adaptador de Claude Code de agentic-dev-team se genera desde su config/ y sus comandos
apuntan a examples/churn. Aquí hace falta el catálogo ampliado (config/ del caso) y
que todos los comandos usen `agentic --config config ... backlog.yaml`. Utilidad sin IA:

1. copia el generador del framework (scripts/build_adapters.py) a una carpeta temporal
   junto con config/ de este repositorio y lo ejecuta;
2. toma los subagentes generados y los comandos, hooks y settings del framework;
3. sustituye las rutas del caso Telco por las de este repositorio.

    python scripts/sync_adapter.py
"""

from __future__ import annotations

import shutil
import subprocess  # noqa: S404  (ejecuta el generador del framework con el intérprete actual)
import sys
import tempfile
from pathlib import Path

import agentic_team

ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK = Path(agentic_team.__file__).resolve().parents[2]
REPLACEMENTS = [
    ("agentic run examples/<caso>/backlog.yaml", "agentic --config config run backlog.yaml"),
    ("(por defecto examples/churn/backlog.yaml)", "(por defecto backlog.yaml)"),
    ("`agentic plan <backlog> --why`", "`agentic --config config plan backlog.yaml --why`"),
    ("`agentic run <backlog> --mode validate --only <ID>`",
     "`agentic --config config run backlog.yaml --mode validate --only <ID> "
     "--approvals approvals.yaml`"),
    ("`agentic plan <backlog>`", "`agentic --config config plan backlog.yaml`"),
    ("`agentic branches <backlog> --create --worktrees ../wt`",
     "`agentic --config config branches backlog.yaml --create --worktrees ../wt`"),
    ("python .claude/hooks/", "python3 .claude/hooks/"),
]


def main() -> None:
    builder = FRAMEWORK / "scripts" / "build_adapters.py"
    adapter = FRAMEWORK / "adapters" / "claude-code" / ".claude"
    if not builder.exists():
        sys.exit("Necesito agentic-dev-team clonado e instalado con pip install -e")
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        shutil.copytree(ROOT / "config", t / "config", ignore=shutil.ignore_patterns("extra"))
        (t / "scripts").mkdir()
        shutil.copyfile(builder, t / "scripts" / "build_adapters.py")
        subprocess.run([sys.executable, str(t / "scripts" / "build_adapters.py")],  # noqa: S603
                       check=True, cwd=t)
        out = ROOT / ".claude"
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(adapter, out, ignore=shutil.ignore_patterns("agents", "__pycache__"))
        shutil.copytree(t / "adapters" / "claude-code" / ".claude" / "agents", out / "agents")
    for f in out.rglob("*"):
        if f.is_file() and f.suffix in {".md", ".json"}:
            text = f.read_text(encoding="utf-8")
            for old, new in REPLACEMENTS:
                text = text.replace(old, new)
            f.write_text(text, encoding="utf-8")
    print(f"Adaptador de Claude Code generado en {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
