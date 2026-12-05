# latexmk config for the manuscript (also used by VS Code LaTeX Workshop).
# Output goes to build/, and BibTeX runs there; MiKTeX's bibtex ignores
# BIBINPUTS, so pass this folder explicitly so it finds manuscript.bib.
use Cwd;
$out_dir = 'build';
$pdf_mode = 1;
$bibtex = 'bibtex --include-directory="' . getcwd() . '" %O %S';
