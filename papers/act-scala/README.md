# Artículo para Applied Category Theory (EPTCS): versión Scala/Spark y teoría de categorías

- `main.tex`: el artículo. `references.bib`: bibliografía (mismas claves que
  `paper/paper.bib` y que los otros artículos de `papers/`).
- `eptcs.cls` (v1.7, 2022/05/20) y `eptcs.bst`: plantilla oficial de
  [EPTCS/style](https://github.com/EPTCS/style), copiada sin cambios.

## Compilar

```bash
latexmk -pdf main.tex
```

Opciones de clase: `submission,copyright,creativecommons`. Para la versión final se quita
`submission`, como indica la plantilla.

## Contenido

El SOM bayesiano como flecha de Kleisli de la mónada de distribuciones finitas (el "mapa de
probabilidad" de la tesis, 4.9 y líneas futuras); el SOM clásico como caso que factoriza por
la unidad; el SOM de dos capas como composición de Kleisli; los estadísticos suficientes
(n, S, Q) como monoide conmutativo, el paso por los datos como homomorfismo desde el
monoide libre de multiconjuntos y su ley como homomorfismo al monoide de convolución (por
eso el `treeReduce` de Spark no depende del reparto); la actualización bayesiana como acción
de monoide; y las distancias entre imágenes de pertenencia (Wasserstein, IMED).

Las proposiciones sencillas (monoide, homomorfismo, composición de Kleisli, cotas entre
distancias) tienen prueba o esbozo.

## Qué falta (PENDIENTE en el texto)

- Edición de ACT y fecha; correos de los autores.
- Comparar la composición de medias a posteriori de las dos capas con la de muestras completas.
- Conjetura 1: la categoría en la que el ajuste es un funtor (módulo simetrías de la rejilla), o un contraejemplo.
- Prueba detallada de la Proposición de la ley (independencia de los generadores por partición como hipótesis).
- Error de redondeo de `treeReduce` en coma flotante y su efecto en la paridad.
- Instancia `Monoid` de Cats (decidir si se añade).
- Estado del paquete de R.
- Escalabilidad: tiempos y memoria con 10^6 a 10^8 filas (historia BS-02).
- Conjetura 2: condiciones para que el mapa de probabilidad sea lipschitziano en Wasserstein.
- Trabajos relacionados de ACT sobre aprendizaje y estadística, con referencias verificadas.
- Versión y DOI de archivo del software; agradecimientos; declaración de uso de IA.
- Bibliografía: verificar páginas de Fritz y Perrone (2019) y de Jacobs (2018).
