---
description: Lanza en paralelo todas las tareas de una oleada, una por worktree
argument-hint: <número de oleada> [ruta del backlog]
---

1. Ejecuta `agentic --config config plan backlog.yaml` y localiza la oleada $ARGUMENTS.
2. Crea los worktrees de esas ramas: `agentic --config config branches backlog.yaml --create --worktrees ../wt`.
3. Para cada tarea de la oleada, lanza su subagente en su worktree en paralelo.
4. Al terminar, valida cada una y abre un PR por rama hacia la rama base.
