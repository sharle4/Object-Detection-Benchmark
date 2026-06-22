Cross-Family Object Detection Profiling Report - source bundle

Compile:
  pdflatex report.tex ; bibtex report ; pdflatex report.tex ; pdflatex report.tex

Files:
  report.tex     main document (two-column article)
  refs.bib       bibliography
  make_figs.py   script that regenerates the 3 figures from the tabulated numbers
  figs/*.pdf     the 3 figures used by report.tex (vector)
  figs/*.png     same figures at 220 dpi for slides/docs
