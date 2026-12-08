# Manuscrito (cuerpo en español; abstract y captions en inglés; plantilla USFQ + IEEEtran)

Estructura: `main.tex` (portada USFQ + cuerpo IEEE), `frontmatter/` (resumen y abstract), `sections/` (01 a 06), `manuscript.bib`, `.latexmkrc` y `WRITING_PLAN.md` (plan de redacción; fuera de git).
El cuerpo (secciones 01 a 06) es un borrador v1 en español; el título, el abstract, las palabras clave en inglés, los captions y el contenido de las tablas y figuras están en inglés. La traducción del cuerpo es un pendiente.

Pendientes humanos: revisar los borradores de Dedicatoria y Agradecimientos (marcados `% BORRADOR` en `main.tex`) y, tras la revisión completa del documento, traducir el cuerpo al inglés. El título está confirmado.

## Figuras

Las 6 figuras PDF del manuscrito están versionadas en `figures/` (raíz del repositorio). Para regenerarlas, desde la raíz:

- `python scripts/make_results_figures.py` (4 figuras `results_*.pdf`; usa solo `results/`).
- `python scripts/make_methods_figures.py` (`methods_eda_m5.pdf` y `methods_macro_shift.pdf`; requiere `data/processed/m5_long`).

El `Makefile` de la raíz ofrece los targets `methods-figures`, `results-figures` y `figures` (ambos grupos). Los dos diagramas TikZ (pipeline y particiones) van dentro de `sections/04_methods.tex` y no dependen de archivos.

## Compilar

- **Local:** desde `docs/manuscript/`, `latexmk` (usa `.latexmkrc`: modo PDF, salida en `build/`, de modo que el PDF queda en `build/main.pdf`; pasa a `bibtex` el directorio actual para que MiKTeX encuentre `manuscript.bib`).
- **Overleaf:** subir la carpeta `docs/manuscript/` y la carpeta `figures/` del repositorio (el `\graphicspath` busca en `../../figures/` y en `figures/`). Compilador: pdfLaTeX, archivo principal `main.tex`. Ojo: `.latexmkrc` envía la salida a `build/`; en Overleaf puede ignorarse.

`IEEEtran.cls` e `IEEEabrv.bib` vienen incluidos en TeX Live, MiKTeX y Overleaf; no hace falta copiarlos.

## Bibliografia (BibTeX)

Flujo segun <https://www.overleaf.com/learn/latex/Bibliography_management_with_bibtex>: citar con `\cite{clave}` (las claves estan en `manuscript.bib`) y ejecutar `pdflatex` -> `bibtex main` -> `pdflatex` x2 (`latexmk` lo hace automaticamente). El estilo es `IEEEtran`.
Todas las entradas fueron verificadas contra Crossref o la pagina oficial. Hay 21 entradas verificadas sin citar que no se imprimen (no hay `
ocite`).
