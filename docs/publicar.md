# Cómo publicar bayes-som (paquete + artículo)

Orden recomendado. Cada paso deja algo citable antes del siguiente.

## 0. Antes de nada: decisiones D1 a D4 (spec/MODELO.md)

Autoría y licencia con José Mira. Sin licencia, el código público es "todos los derechos
reservados": nadie puede usarlo legalmente, y JOSS, PyPI con sentido y CRAN exigen una
licencia abierta (OSI). Propuesta: MIT o Apache-2.0.

Cuando estén decididas:
1. `LICENSE` en la raíz (y copia en `python/`), `license = "MIT"` en `python/pyproject.toml`.
2. Quitar `"Private :: Do Not Upload"` de `classifiers` (PyPI rechaza el paquete con él).
3. Autores y ORCID en `python/pyproject.toml`, `CITATION.cff`, `paper/paper.md` y `paper.tex`.

## 1. Repositorio listo (GitHub)

- Descripción y temas del repositorio, README con instalación y ejemplo, CI en verde
  (Python y Scala), CHANGELOG al día.
- Una versión con etiqueta: `git tag -a v0.2.0 -m "..." && git push origin v0.2.0`, y una
  *release* en GitHub con las notas del CHANGELOG.

## 2. PyPI (el paquete)

1. Cuentas en https://test.pypi.org y https://pypi.org, con 2FA.
2. Comprobar en local: `cd python && python -m build && python -m twine check dist/*`.
3. Prueba en TestPyPI: `python -m twine upload --repository testpypi dist/*` e instalar
   desde allí en un entorno limpio:
   `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple bayes-som`.
4. Publicación real. Lo más seguro es **Trusted Publishing**: en PyPI, *Publishing* →
   añadir el repositorio `gvalverd/bayes-som` y un workflow de GitHub Actions que publique
   al crear una *release*. Así no hay tokens guardados. Alternativa manual:
   `python -m twine upload dist/*` con un token de API.
5. Desde ese momento: `pip install bayes-som`.

## 3. DOI del software (Zenodo)

1. Entrar en https://zenodo.org con la cuenta de GitHub y activar el repositorio.
2. Cada *release* de GitHub genera un DOI. El primero va al README (insignia), a
   `CITATION.cff` y a la bibliografía del paper.

Con esto el software ya es citable, aunque el artículo tarde.

## 4. El artículo

### JOSS (Journal of Open Source Software)

- Formato: `paper/paper.md` + `paper/paper.bib` en el repositorio. JOSS no acepta LaTeX:
  compila el Markdown con su propio flujo.
- Secciones obligatorias hoy: Summary, Statement of need, State of the field, Software
  design, Research impact statement, AI usage disclosure y References; entre 750 y 1.750
  palabras (el borrador tiene unas 940).
- Requisitos del software: licencia OSI, documentación, pruebas automáticas, versiones
  etiquetadas, y que los autores hayan contribuido de verdad.
- Envío: https://joss.theoj.org/papers/new con la URL del repositorio y la versión. La
  revisión es abierta, en una issue de GitHub, con uno o dos revisores. Al aceptar, piden
  el DOI de Zenodo de la versión final.
- Ojo: JOSS valora el **impacto** (uso real, publicaciones, comparativas). Hoy es la parte
  débil. Conviene enviarlo después de la comparativa de 20 repeticiones (B06), del uso en
  KKBox y, si es posible, de algún usuario externo.
- Uso de IA: declararlo con detalle (herramienta, versión y en qué se usó) y que los
  autores confirmen que lo han revisado todo. JOSS lo permite con esa declaración.

### arXiv o revista (versión LaTeX)

- `paper/paper.tex` con el mismo contenido. Para arXiv: subir `paper.tex`, `_body.tex`,
  `paper.bib` y el `.bbl` generado; categoría `stat.ML` o `cs.LG`.
- El paper de método con José Mira (modelo bayesiano, reproducción de la tabla 5.3 con
  repeticiones) es otro artículo distinto, de investigación, que puede citar este software.

## 5. Scala/Spark (Maven Central)

Cuando B04 esté en verde: cuenta en https://central.sonatype.com, verificar el espacio de
nombres `io.github.gvalverd` (se hace con GitHub), clave GPG para firmar, y el plugin
`sbt-ci-release` o `sbt-sonatype` para publicar desde una etiqueta.

## 6. R (CRAN), tareas B14 a B16

- Paquete `bayessom` en `r/bayessom/`: Gibbs en R y el paso por los datos (pertenencias y
  estadísticos suficientes) en C con `.Call`, sin dependencias para pasar CRAN sin
  fricción. La distancia de grafo (caminos mínimos) también en C.
- Ficheros que pide CRAN: `DESCRIPTION` (autores con `Authors@R`, licencia, descripción
  en frases completas), `NAMESPACE`, documentación `.Rd` de cada función exportada con
  ejemplos que corran en menos de 5 segundos, `NEWS.md`, `inst/CITATION`.
- Comprobación: `R CMD build` y `R CMD check --as-cran` sin errores, avisos ni notas
  evitables, y también en https://win-builder.r-project.org.
- Envío: https://cran.r-project.org/submit.html. Responder a los comentarios del revisor
  y reenviar con versión nueva si hace falta.
- Para el artículo de R: *The R Journal* o *Journal of Statistical Software* si se quiere
  algo más largo que JOSS. JOSS también acepta paquetes de R.
