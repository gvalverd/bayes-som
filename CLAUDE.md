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
4. **Nada se publica** (PyPI, Maven Central, repositorio público) sin las decisiones D2 y
   D3 de `spec/MODELO.md` y la aprobación en `approvals.yaml`. El modelo es de Gabriel
   Valverde y José Mira.
5. **No se tocan los datos de pacientes** del repositorio `gvalverd/SOM`.
