"""Sincroniza backlog.yaml con GitHub: etiquetas, issues y un GitHub Project (utilidad sin IA).

El backlog sigue siendo la fuente de verdad; GitHub es su vista para trabajar:

- una issue por historia (Como/quiero/para, criterios como lista de comprobación);
- una issue por tarea (rol, tipo, nivel y motivos del enrutador, rama, dependencias,
  validadores), enlazada como sub-issue de su historia;
- etiquetas de tipo, rol, nivel y oleada;
- un GitHub Project con campos Oleada, Rol, Nivel e Historia.

Es idempotente: si una issue con el mismo prefijo ("[HU-03]", "[T12]") ya existe, la
actualiza en vez de crear otra. Usa la CLI `gh` con tu sesión; necesita el permiso
`project` (`gh auth refresh -s project`).

    python scripts/sync_github.py --repo gvalverd/kkbox-churn-agents --dry-run
    python scripts/sync_github.py --repo gvalverd/kkbox-churn-agents --project "KKBox churn"
"""

from __future__ import annotations

import argparse
import json
import subprocess  # noqa: S404  (solo llama a la CLI gh con argumentos fijos)
from pathlib import Path

from agentic_team.backlog import load_backlog
from agentic_team.config import load_config
from agentic_team.router import route

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"tipo": "5319e7", "rol": "1d76db", "nivel": "fbca04", "oleada": "c2e0c6",
          "riesgo": "d93f0b"}


class GH:
    def __init__(self, repo: str, dry_run: bool) -> None:
        self.repo, self.dry_run = repo, dry_run

    def run(self, *args: str, write: bool = True) -> str:
        if self.dry_run and write:
            print("gh", " ".join(args)[:160])
            return ""
        proc = subprocess.run(["gh", *args], capture_output=True, text=True, check=False)  # noqa: S603, S607
        if proc.returncode != 0:
            raise RuntimeError(f"gh {' '.join(args[:3])}: {proc.stderr.strip()}")
        return proc.stdout

    def json(self, *args: str) -> list | dict:
        out = self.run(*args, write=False)
        return json.loads(out) if out.strip() else []


def story_body(s, task_ids: list[str]) -> str:
    crit = "\n".join(f"- [ ] {c[0].upper() + c[1:]}" for c in s.acceptance)
    tasks = "\n".join(f"- {t}" for t in task_ids)
    return (f"**Como** {s.as_a}, **quiero** {s.i_want}, **para que** {s.so_that}.\n\n"
            f"Puntos: {s.points}\n\n### Criterios de aceptación\n{crit}\n\n"
            f"### Tareas\n{tasks}\n\n_Generada desde `backlog.yaml` con "
            f"`scripts/sync_github.py`. Edita el backlog, no la issue._")


def task_body(t, decision, spec, wave: int, reuse: list[str]) -> str:
    reasons = "\n".join(f"- {r}" for r in decision.reasons)
    vals = "\n".join(f"- `{v['type']}`" for v in spec.validators) or "- (ninguno)"
    deps = ", ".join(t.depends_on) or "ninguna"
    extra = []
    if t.output:
        extra.append(f"Entregable: `{t.output}`")
    if t.run:
        extra.append(f"Comando: `{t.run}`")
    if reuse:
        extra.append(f"Reutiliza (assets.yaml): {', '.join(reuse)}")
    extra_txt = "\n".join(extra)
    return (f"Historia: {t.story} · Rol: `{t.role}` · Tipo: `{t.task}` · Oleada {wave}\n\n"
            f"Rama: `{t.branch}` · Depende de: {deps} · Riesgo: {t.risk} · Puntos: {t.points}\n"
            f"{extra_txt}\n\n### Nivel: `{decision.tier}` ({decision.executor})\n{reasons}\n\n"
            f"### Se da por terminada cuando pasan\n{vals}\n\n"
            f"`agentic --config config run backlog.yaml --mode validate --only {t.id}`\n\n"
            f"_Generada desde `backlog.yaml` con `scripts/sync_github.py`._")


# Solo API REST: algunos entornos (por ejemplo, sesiones de agentes) no permiten GraphQL,
# que es lo que usan por dentro `gh issue` y `gh label`.
def ensure_labels(gh: GH, labels: dict[str, str]) -> None:
    existing = set() if gh.dry_run else {
        lb["name"] for lb in gh.json("api", "--paginate", f"repos/{gh.repo}/labels?per_page=100")}
    for name, color in labels.items():
        if name not in existing:
            gh.run("api", f"repos/{gh.repo}/labels", "-f", f"name={name}", "-f", f"color={color}")


def upsert_issue(gh: GH, existing: dict[str, dict], key: str, title: str, body: str,
                 labels: list[str]) -> str | None:
    label_args = [arg for lb in labels for arg in ("-f", f"labels[]={lb}")]
    if key in existing:
        num = existing[key]["number"]
        gh.run("api", "-X", "PATCH", f"repos/{gh.repo}/issues/{num}", "-f", f"title={title}",
               "-f", f"body={body}", *label_args)
        return existing[key]["url"]
    out = gh.run("api", f"repos/{gh.repo}/issues", "-f", f"title={title}", "-f", f"body={body}",
                 *label_args, "--jq", ".html_url")
    return out.strip() or None


def link_sub_issue(gh: GH, parent_url: str, child_url: str) -> None:
    parent = parent_url.rstrip("/").split("/")[-1]
    child = child_url.rstrip("/").split("/")[-1]
    child_id = gh.json("api", f"repos/{gh.repo}/issues/{child}")["id"]
    try:
        gh.run("api", "-X", "POST", f"repos/{gh.repo}/issues/{parent}/sub_issues",
               "-F", f"sub_issue_id={child_id}")
    except RuntimeError as exc:  # ya enlazada o función no disponible: no es grave
        if not any(s in str(exc).lower() for s in ("already", "duplicate sub-issues")):
            print(f"  aviso: no se pudo enlazar {child} bajo {parent}: {exc}")


def sync_project(gh: GH, owner: str, title: str, items: list[dict]) -> None:
    if gh.dry_run:
        print(f"gh project create --owner {owner} --title '{title}' + {len(items)} elementos")
        return
    projects = gh.json("project", "list", "--owner", owner, "--format", "json")["projects"]
    proj = next((p for p in projects if p["title"] == title), None)
    if proj is None:
        proj = json.loads(gh.run("project", "create", "--owner", owner, "--title", title,
                                 "--format", "json"))
        gh.run("project", "link", str(proj["number"]), "--owner", owner, "--repo", gh.repo)
    number = str(proj["number"])
    fields = {f["name"]: f for f in gh.json("project", "field-list", number, "--owner", owner,
                                            "--format", "json")["fields"]}
    wanted = {"Oleada": "NUMBER", "Rol": "TEXT", "Nivel": "TEXT", "Historia": "TEXT"}
    for name, kind in wanted.items():
        if name not in fields:
            fields[name] = json.loads(gh.run("project", "field-create", number, "--owner", owner,
                                             "--name", name, "--data-type", kind,
                                             "--format", "json"))
    present = {i["content"].get("url") for i in gh.json(
        "project", "item-list", number, "--owner", owner, "--limit", "500",
        "--format", "json")["items"] if i.get("content")}
    for it in items:
        if it["url"] in present:
            continue
        item = json.loads(gh.run("project", "item-add", number, "--owner", owner,
                                 "--url", it["url"], "--format", "json"))
        for name, value in it["fields"].items():
            flag = "--number" if wanted[name] == "NUMBER" else "--text"
            gh.run("project", "item-edit", "--id", item["id"], "--project-id", proj["id"],
                   "--field-id", fields[name]["id"], flag, str(value))
    print(f"Project '{title}': {len(items)} elementos sincronizados")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="propietario/repositorio")
    ap.add_argument("--project", default="KKBox churn: equipo de agentes")
    ap.add_argument("--backlog", default=str(ROOT / "backlog.yaml"))
    ap.add_argument("--config", default=str(ROOT / "config"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-project", action="store_true", help="solo etiquetas e issues")
    a = ap.parse_args()

    bl, cfg = load_backlog(a.backlog), load_config(a.config)
    # `reuse:` no forma parte del esquema del framework (lo ignora): se lee del YAML.
    import yaml
    raw = yaml.safe_load(Path(a.backlog).read_text(encoding="utf-8"))
    reuse_of = {t["id"]: t.get("reuse", []) for t in raw["tasks"]}
    gh = GH(a.repo, a.dry_run)
    waves = {t.id: n for n, wave in enumerate(bl.waves(), 1) for t in wave}
    by_story: dict[str, list[str]] = {}
    for t in bl.tasks:
        by_story.setdefault(t.story, []).append(t.id)

    labels = {"tipo:historia": COLORS["tipo"], "tipo:tarea": COLORS["tipo"],
              "riesgo:high": COLORS["riesgo"]}
    decisions = {t.id: route(t, cfg) for t in bl.tasks}
    for t in bl.tasks:
        labels[f"rol:{t.role}"] = COLORS["rol"]
        labels[f"nivel:{decisions[t.id].tier}"] = COLORS["nivel"]
        labels[f"oleada:{waves[t.id]:02d}"] = COLORS["oleada"]
    ensure_labels(gh, labels)

    existing: dict[str, dict] = {}
    if not gh.dry_run:
        for i in gh.json("api", "--paginate", f"repos/{gh.repo}/issues?state=all&per_page=100"):
            if i["title"].startswith("[") and "pull_request" not in i:
                key = i["title"].split("]")[0] + "]"
                existing[key] = {"number": i["number"], "url": i["html_url"]}

    items, story_urls = [], {}
    for s in bl.stories:
        url = upsert_issue(gh, existing, f"[{s.id}]", f"[{s.id}] {s.title}",
                           story_body(s, by_story.get(s.id, [])), ["tipo:historia"])
        story_urls[s.id] = url
        if url:
            items.append({"url": url, "fields": {"Historia": s.id}})
    for t in bl.tasks:
        d = decisions[t.id]
        spec = cfg.task_spec(t.role, t.task)
        tl = ["tipo:tarea", f"rol:{t.role}", f"nivel:{d.tier}", f"oleada:{waves[t.id]:02d}"]
        if t.risk == "high":
            tl.append("riesgo:high")
        url = upsert_issue(gh, existing, f"[{t.id}]", f"[{t.id}] {t.title}",
                           task_body(t, d, spec, waves[t.id], reuse_of[t.id]), tl)
        if url:
            if story_urls.get(t.story):
                link_sub_issue(gh, story_urls[t.story], url)
            items.append({"url": url, "fields": {"Oleada": waves[t.id], "Rol": t.role,
                                                 "Nivel": d.tier, "Historia": t.story}})
    if not a.no_project:
        sync_project(gh, a.repo.split("/")[0], a.project, items)
    print(f"{len(bl.stories)} historias y {len(bl.tasks)} tareas sincronizadas con {a.repo}")


if __name__ == "__main__":
    main()
