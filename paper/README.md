# Artículo del software

- `paper.md` + `paper.bib`: formato que exige JOSS (Markdown con cabecera YAML; JOSS lo
  convierte a PDF con su propio flujo). Es el que se envía a JOSS.
- `paper.tex`: el mismo contenido en LaTeX para arXiv o una revista. Usa `_body.tex`,
  generado desde `paper.md` para no mantener dos textos:

```bash
pandoc paper.md --natbib -t latex -o _body.tex   # después de quitar la cabecera YAML
latexmk -pdf paper.tex
```

Todo lo marcado PENDIENTE (autores, ORCID, afiliación, declaración de uso de IA,
agradecimientos, DOI de Applied Sciences) se completa antes de enviar.
