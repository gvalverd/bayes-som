# Artículo para Neurocomputing: SOM bayesiano de una y dos capas e imágenes de pertenencia

Historia BS-07 del `backlog.yaml` (tareas B17 a B20). Autores: Gabriel Antonio Valverde
Castilla, José Manuel Mira McWilliams y Beatriz González-Pérez (**coautoría pendiente de
confirmar**).

- `main.tex`: el artículo, con la plantilla oficial `elsarticle` de Elsevier (opciones
  `preprint,12pt`, numeración de líneas para revisión) y estilo `elsarticle-num`.
- `references.bib`: bibliografía (mismas claves que `paper/paper.bib` y que los otros
  artículos de `papers/`).

## Compilar

```bash
latexmk -pdf main.tex
```

`elsarticle.cls` y `elsarticle-num.bst` vienen en TeX Live (`texlive-publishers` en
Debian/Ubuntu); no se copian aquí.

## Qué hay y qué no

Escrito: introducción, modelo de una y dos capas, variantes de la segunda capa (V1-V4,
B18), distancias de imagen y de grafo de la tesis con sus ambigüedades resueltas, imagen de
pertenencia y sus medidas (variantes a y b, grafo esperado, Wasserstein con divergencia de
Sinkhorn, IMED con C(ℓ̂)), con una proposición y su prueba, y el diseño experimental (caso
base de 2021 en variante realista, métodos, medidas, 30 repeticiones, pruebas pareadas con
Holm, sensibilidad, datos reales). El ensayo piloto de 3 repeticiones se describe solo de
forma cualitativa, como motivación del diseño.

**No hay ninguna cifra de resultados.** Las tablas y figuras de la sección 5 son marcadores
que se rellenan con el banco de pruebas (B06 y B19). La tabla 3 del artículo de 2021 no se
reproduce ni se compara.

## Qué falta (PENDIENTE en el texto)

- Confirmación de la coautoría de Beatriz González-Pérez; correo del autor de contacto.
- Resumen de resultados.
- Definición exacta y parámetros de las variantes V1-V4 (B18).
- Enlace y fecha del protocolo registrado (B17).
- Tabla de medias, pesos y reparto por estratos del caso base, y número de iteraciones.
- Implementación y versión del SOM clásico.
- Criterio de "nodo propio" para la potencia de detección.
- Niveles de cada factor de la sensibilidad.
- Conjuntos de datos reales, licencia y estratos.
- Todas las tablas y figuras de resultados, la tabla de datos reales, discusión y conclusiones.
- Versión y DOI del software y de los datos; CRediT; conflictos de interés; declaración de
  IA generativa; agradecimientos.
- Bibliografía: verificar páginas y DOI de Muñoz y Muruzábal (1998) y de Kiviluoto (1996).
