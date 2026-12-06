"""Hook PostToolUse: tras editar un .py, pasa ruff sobre ese fichero.

Si hay errores, sale con código 2 y Claude Code se los enseña al agente,
que los corrige en el siguiente paso. Es validación inmediata y sin IA.
"""

import json
import subprocess
import sys

data = json.load(sys.stdin)
path = data.get("tool_input", {}).get("file_path", "")
if not path.endswith(".py"):
    sys.exit(0)
proc = subprocess.run([sys.executable, "-m", "ruff", "check", path],  # noqa: S603
                      capture_output=True, text=True)
if proc.returncode != 0:
    print(proc.stdout[-2000:], file=sys.stderr)
    sys.exit(2)
sys.exit(0)
