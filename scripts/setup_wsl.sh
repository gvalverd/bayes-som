#!/usr/bin/env bash
# Prepara bayes-som en WSL: Python (venv), JDK 17 y sbt, framework al lado y adaptador.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; FRAMEWORK="$(dirname "$ROOT")/agentic-dev-team"
cd "$ROOT"
need=(); command -v java >/dev/null || need+=(openjdk-17-jdk); python3 -c "import venv" 2>/dev/null || need+=(python3-venv)
command -v git >/dev/null || need+=(git)
[ ${#need[@]} -gt 0 ] && sudo apt-get update -qq && sudo apt-get install -y -qq "${need[@]}"
if ! command -v sbt >/dev/null; then
  # sbt desde su repositorio oficial de Debian
  echo "deb https://repo.scala-sbt.org/scalasbt/debian all main" | sudo tee /etc/apt/sources.list.d/sbt.list >/dev/null
  curl -sL "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x2EE0EA64E40A89B84B2DF73499E82A75642AC823" \
    | sudo gpg --dearmor -o /etc/apt/trusted.gpg.d/sbt.gpg
  sudo apt-get update -qq && sudo apt-get install -y -qq sbt
fi
[ -d "$FRAMEWORK/.git" ] || git clone https://github.com/gvalverd/agentic-dev-team.git "$FRAMEWORK"
[ -d .venv ] || python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -e "$FRAMEWORK[dev]" -e "python[dev]" build twine minisom scikit-learn
python scripts/sync_config.py && python scripts/sync_adapter.py && python scripts/check_reuse.py
python -m pytest python/tests -q
python fixtures/make_fixtures.py
echo "Compilando y probando Scala (la primera vez descarga Spark; tarda unos minutos)"
(cd scala && sbt -batch test) || echo "Scala no pasa todavía: es la tarea B04 (/tarea B04 en Claude Code)"
echo "Listo: source .venv/bin/activate && claude"
