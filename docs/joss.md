# Camino a JOSS (historia BS-10)

Estado a 9 de diciembre de 2026. Fuente: guías de JOSS para autores
(<https://joss.readthedocs.io/en/latest/submitting.html> y `paper.html`), consultadas ese día.
Revisar esta lista una vez al mes.

## La conclusión

**No se puede enviar antes del 7 de junio de 2027.** JOSS exige ahora que el repositorio lleve
más de seis meses público, con desarrollo activo repartido en ese tiempo, antes de enviarlo.
`gvalverd/bayes-som` se creó el 6 de diciembre de 2026 y todo el historial está concentrado en
cuatro días. Si se envía antes, es rechazo de mesa ("not yet") y piden volver unos seis meses
después.

Consecuencia práctica: el repositorio **no puede volver a ser privado** en ningún momento del
semestre, y el trabajo debe verse repartido (commits, PR e issues cada pocas semanas, no en
ráfagas).

## Puertas previas a la revisión

| Puerta | Qué pide JOSS | Estado | Qué falta | Tarea |
|---|---|---|---|---|
| Historia pública | > 6 meses público, desarrollo activo durante ese tiempo | Público desde el 6/12/2026 | Esperar a junio de 2027 con actividad mensual | B29 |
| Impacto | Uso en investigación demostrado, no promesas: publicaciones, preprints, adopción | Solo uso de los autores, sin nada publicado | Preprint SVI, artículos A (dos capas) y B (conservación) en arXiv citando el paquete; resultados de KKBox publicados; idealmente un usuario externo | B31 |
| Prácticas abiertas (un autor de código) | Varios indicios: historial con sentido, versiones o CHANGELOG, pruebas y CI, documentación, CONTRIBUTING, soporte o gobierno | CHANGELOG, pruebas, CI, README, CONTRIBUTING y sitio de documentación sí; sin versiones etiquetadas | CONTRIBUTING y plantillas (este PR), versiones mensuales con DOI, sitio de documentación | B28, B29, B30 |
| Desarrollo iterativo | Refinamiento continuo, no una ráfaga | Una ráfaga del 6 al 9 de diciembre | Lo mismo que la historia pública | B29 |
| Señal positiva (no obligatoria) | Issues, PR o discusiones de personas que no son autores | Ninguna | Pedir a alumnos o colegas que lo prueben y abran issues reales | B31 |

## Requisitos del software

| Requisito | Estado |
|---|---|
| Licencia OSI | Sí: MIT o GPL-3.0 o posterior. GitHub muestra "NOASSERTION" porque detecta dos licencias; no es un problema para JOSS, pero conviene que `LICENSE` diga claramente la elección dual (ya lo dice) |
| Repositorio navegable, issues abiertas sin aprobación | Sí, mientras siga público |
| Empaquetado según la comunidad | Pendiente: PyPI (B09, con aprobación de Gabriel); Maven y CRAN no son necesarios para JOSS |
| Pruebas automáticas | Sí (pytest, ScalaTest y paridad) |
| Documentación completa | README extenso en inglés, docstrings numpydoc de toda la API y sitio MkDocs con referencia de la API (B33). Falta el tutorial con el gemelo sintético (B30, tras B23) y activar GitHub Pages |
| Los autores son contribuidores principales | Sí. Se declara el uso de IA (ver abajo) |
| No centrado en resultados de investigación nuevos | El artículo JOSS describe el software; los resultados van a los artículos A y B |

## El artículo (`paper/paper.md`)

Secciones obligatorias: Summary, Statement of need, State of the field, Software design,
Research impact statement, AI usage disclosure. Entre 750 y 1.750 palabras. Cambios de este PR:

- Título más corto (el anterior tenía 21 palabras).
- Estado del campo: añadido `kohonen` en R y la cita de `ugtm`, y un párrafo de **construir
  frente a contribuir**, que JOSS pide explícitamente cuando hay herramientas parecidas.
- Impacto: reescrito para enumerar evidencias concretas, con marcadores `PENDIENTE` donde la
  evidencia todavía no existe. Antes de enviar no puede quedar ningún marcador.
- Publicaciones relacionadas: JOSS pide indicarlas (preprint SVI, artículos A y B).
- Corregido el DOI de @valverde2021twolayer (10.3390/app11146241, vol. 11, n.º 14).

Pendiente de Gabriel y José, solo ellos pueden escribirlo:

- **Declaración de uso de IA** con sus palabras: qué revisaron y cómo (lectura del código, pruebas
  propias, comparación con la tesis). JOSS no da plantilla, pero pide herramienta y versión,
  dónde se usó, en qué consistió la ayuda, cómo se verificó y que las decisiones de diseño son
  humanas. Además, JOSS **no permite usar IA para hablar con editores y revisores** salvo para
  traducir: las respuestas del hilo de revisión las escribís vosotros.
- **Agradecimientos y financiación** (o decir que no hubo).
- **Conflictos de interés** en el formulario de envío.

## Calendario propuesto

| Mes | Hito |
|---|---|
| Dic 2026 | Fusionar PR #32 y #35 y este; etiquetar v0.2.0; activar Zenodo |
| Ene 2027 | Gemelo sintético (B23) y sitio de documentación (B30); v0.3.0 |
| Feb 2027 | Preprint SVI en arXiv; paquete en PyPI (B09) |
| Mar-abr 2027 | Experimentos de los artículos A y B (B19); KKBox con resultados públicos |
| May 2027 | Preprints A y B en arXiv citando el paquete; v0.4.0 |
| 7 jun 2027 en adelante | Comprobación final (B32) y envío |
