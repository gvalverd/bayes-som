"""Hook PreToolUse: bloquea comandos de shell peligrosos antes de que se ejecuten.

Claude Code pasa por stdin un JSON con tool_input.command. Salir con código 2
bloquea la llamada y devuelve el mensaje de stderr al agente para que corrija.
"""

import json
import re
import sys

BLOCK = [
    (r"\brm\s+-rf\s+(/|~|\$HOME)(\s|$)", "borrado recursivo de la raíz o del home"),
    (r"git\s+push\s+.*--force", "push forzado"),
    (r"git\s+push\s+\S+\s+main\b", "push directo a main: usa una rama y un PR"),
    (r"curl[^|]*\|\s*(ba)?sh", "ejecutar scripts descargados"),
    (r"(cat|less|more)\s+\S*\.env\b", "leer ficheros de secretos"),
]

cmd = json.load(sys.stdin).get("tool_input", {}).get("command", "")
for pattern, why in BLOCK:
    if re.search(pattern, cmd):
        print(f"Bloqueado por el guardarraíl del equipo: {why}.", file=sys.stderr)
        sys.exit(2)
sys.exit(0)
