---
description: Ejecuta una tarea del backlog con su rol, en su rama, y la valida
argument-hint: <ID de tarea> [ruta del backlog]
---

Ejecuta la tarea $ARGUMENTS del backlog (por defecto backlog.yaml).

1. Lee la tarea en el backlog: rol, historia, criterios de aceptación, rama y entregable.
2. Muestra el enrutado: `agentic --config config plan backlog.yaml --why` y quédate con la línea de la tarea.
3. Cambia a su rama (o a su worktree) y delega en el subagente de su rol.
4. Cuando termine, valida: `agentic --config config run backlog.yaml --mode validate --only <ID> --approvals approvals.yaml`.
5. Si falla, reintenta una vez con el error delante. Si vuelve a fallar, para y resume
   el fallo para que el orquestador escale de nivel.
6. Commit con Conventional Commits que cite el ID: `feat(api): ... (T12)`.
