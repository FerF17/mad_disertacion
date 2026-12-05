# Manuscrito (ingles, plantilla USFQ + IEEEtran)

Estructura: `main.tex` (portada USFQ + cuerpo IEEE), `frontmatter/` (resumen y abstract), `sections/` (01 a 06), `manuscript.bib`.
Los campos pendientes estan en rojo en el PDF y marcados con `\TODO{...}` o `% TODO` en el codigo fuente (`grep -rn TODO .`).

## Compilar

- **Overleaf:** subir la carpeta `docs/manuscript/` y, ademas, la carpeta `figures/` del repositorio (el `\graphicspath` busca en `../../figures/` y en `figures/`). Compilador: pdfLaTeX, archivo principal `main.tex`.
- **Local:** desde `docs/manuscript/`, `latexmk -pdf main.tex`.

`IEEEtran.cls` e `IEEEabrv.bib` vienen incluidos en TeX Live, MiKTeX y Overleaf; no hace falta copiarlos.

## Bibliografia (BibTeX)

Flujo segun <https://www.overleaf.com/learn/latex/Bibliography_management_with_bibtex>: citar con `\cite{clave}` (las claves estan en `manuscript.bib`) y ejecutar `pdflatex` -> `bibtex main` -> `pdflatex` x2 (`latexmk` lo hace automaticamente). El estilo es `IEEEtran`.
Todas las entradas fueron verificadas contra Crossref o la pagina oficial; las no verificadas estan comentadas al final con la etiqueta `UNVERIFIED`.
