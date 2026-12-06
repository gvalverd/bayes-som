# CLAUDE.md: cómo trabaja el equipo en este repositorio

Mismas reglas que agentic-dev-team y kkbox-churn-agents: todo sale de `backlog.yaml`,
una rama por tarea, commits convencionales con el ID, y una tarea está terminada cuando
`agentic --config config run backlog.yaml --mode validate --only <ID>` pasa.

Reglas propias:
1. **La especificación manda.** `spec/MODELO.md` define el modelo. Si una implementación
   necesita cambiarlo, se cambia primero la especificación y después las dos versiones.
2. **Paridad.** Python es la referencia. Cualquier cambio en el Gibbs se hace en las dos
   versiones y pasa la prueba de paridad (B05).
3. **Reutilizar antes que escribir.** Consulta `assets.yaml`; deja en
   `python/reports/reuse.json` qué hiciste con cada activo citado en `reuse:`.
4. **Autoría y licencia resueltas** (D2 en `spec/MODELO.md`): Gabriel Antonio Valverde Castilla y
   José Manuel Mira McWilliams; licencia dual MIT o GPL-3.0 o posterior. Subir a PyPI, Maven
   Central o CRAN sigue necesitando la aprobación de Gabriel en `approvals.yaml`.
5. **No se tocan los datos de pacientes** del repositorio `gvalverd/SOM`.
