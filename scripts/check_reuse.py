"""Comprueba la reutilización: registro de activos y uso declarado por cada tarea (sin IA).

    python scripts/check_reuse.py              # registro coherente con el backlog (CI)
    python scripts/check_reuse.py --task T46   # la tarea declaró qué hizo con sus activos

Registro: cada activo de assets.yaml tiene id único, estado válido y tareas que existen;
cada `reuse:` del backlog cita activos que existen y no están descartados, y el activo
nombra esa tarea (las dos listas coinciden).

Tarea: project/reports/reuse.json tiene, para cada activo citado en `reuse:`, un objeto
{"usado": true/false, "como": "...", "motivo": "..."}; si no se usó, el motivo es
obligatorio. Así nadie reescribe algo que ya teníamos sin dejar dicho por qué.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ESTADOS = {"usable", "modelo", "referencia", "descartado"}


def load() -> tuple[dict, dict]:
    assets = yaml.safe_load((ROOT / "assets.yaml").read_text(encoding="utf-8"))["assets"]
    backlog = yaml.safe_load((ROOT / "backlog.yaml").read_text(encoding="utf-8"))
    return {a["id"]: a for a in assets}, {t["id"]: t for t in backlog["tasks"]}


def check_registry(assets: dict, tasks: dict) -> list[str]:
    errors = []
    for aid, a in assets.items():
        if a.get("estado") not in ESTADOS:
            errors.append(f"{aid}: estado {a.get('estado')!r} no válido")
        for field in ("nombre", "ubicacion", "propiedad", "aporta", "integracion"):
            if not a.get(field):
                errors.append(f"{aid}: falta {field}")
        for tid in a.get("tareas", []):
            if tid not in tasks:
                errors.append(f"{aid}: la tarea {tid} no existe")
            elif aid not in tasks[tid].get("reuse", []):
                errors.append(f"{aid} nombra {tid}, pero {tid} no lo cita en reuse")
    for tid, t in tasks.items():
        for aid in t.get("reuse", []):
            if aid not in assets:
                errors.append(f"{tid}: reutiliza {aid}, que no está en assets.yaml")
            elif assets[aid]["estado"] == "descartado":
                errors.append(f"{tid}: {aid} está descartado")
            elif tid not in assets[aid].get("tareas", []):
                errors.append(f"{tid} cita {aid}, pero {aid} no nombra {tid}")
    return errors


def check_task(tid: str, assets: dict, tasks: dict) -> list[str]:
    if tid not in tasks:
        return [f"{tid}: no existe en el backlog"]
    cited = tasks[tid].get("reuse", [])
    if not cited:
        return []
    backlog = yaml.safe_load((ROOT / "backlog.yaml").read_text(encoding="utf-8"))
    report = ROOT / backlog["project_dir"] / "reports" / "reuse.json"
    if not report.exists():
        return [f"{tid}: falta {report.relative_to(ROOT)} con el uso de {', '.join(cited)}"]
    entry = json.loads(report.read_text(encoding="utf-8")).get(tid, {})
    errors = []
    for aid in cited:
        e = entry.get(aid)
        if e is None:
            errors.append(f"{tid}: no declara qué hizo con {aid} ({assets[aid]['nombre']})")
        elif e.get("usado") is True and not e.get("como"):
            errors.append(f"{tid}: usa {aid} pero no dice cómo")
        elif e.get("usado") is False and not e.get("motivo"):
            errors.append(f"{tid}: no usa {aid} y no dice por qué")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task")
    a = ap.parse_args()
    assets, tasks = load()
    errors = check_registry(assets, tasks)
    if a.task:
        errors += check_task(a.task, assets, tasks)
    if errors:
        sys.exit("\n".join(errors))
    print("reutilización correcta" + (f" para {a.task}" if a.task else ""))


if __name__ == "__main__":
    main()
