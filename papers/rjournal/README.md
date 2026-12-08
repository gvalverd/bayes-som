# Artículo para The R Journal: paquete `bayesSOM`

- `RJwrapper.tex`: envoltorio de la revista (adaptado de `inst/tex/RJwrapper.tex` de
  [rjtools](https://github.com/rjournal/rjtools), sin las variables de pandoc). Es el
  fichero que se compila.
- `valverde-mira.tex`: el artículo. `valverde-mira.bib`: bibliografía (mismas claves que
  `paper/paper.bib` y que los otros artículos de `papers/`).
- `RJournal.sty` (v0.17, 2025/10/05) y `Rlogo-5.png`: copias sin cambios de rjtools. La
  revista pide no modificar el `.sty`.

## Compilar

```bash
latexmk -pdf RJwrapper.tex
```

`RJournal.sty` carga `inconsolata`, `palatino`, `mathpazo`, `helvet`, `tikz`, `environ` y
`microtype`. En Debian/Ubuntu `inconsolata` está en `texlive-fonts-extra`; si falta, la
compilación se para en ese paquete.

El formato definitivo de envío es el de rjtools (R Markdown con
`rjtools::rjournal_article`); este `.tex` sirve para redactar y se puede pasar a `.Rmd`
cuando el paquete exista.

## Qué falta (PENDIENTE en el texto)

- API definitiva: sincronizar `bayes_som()`, `two_layer_bayes_som()`, `predict(type = "prob")`
  y las funciones de calidad con el repositorio del paquete; qué queda en C++ y si se usa OpenMP.
- Ejecutar el ejemplo con la versión publicada e incluir salida y figuras.
- Paridad con Python y `R CMD check --as-cran`.
- Tabla de comparación: verificar cada celda con la documentación vigente de cada paquete
  (pesos de muestra en kohonen; columna de som, SOMbrero, popsom y aweSOM).
- Sección de rendimiento completa.
- Autores, versión y título exacto de som, SOMbrero, popsom y aweSOM en la bibliografía;
  año de la versión de R; correos de los autores.
- Agradecimientos y declaración de uso de IA.
