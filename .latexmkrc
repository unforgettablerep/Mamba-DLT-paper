# latexmk without a file name builds the paper, then its supplement, which reads the numbers of the paper from main.aux.
$pdf_mode = 1;
@default_files = ('main.tex', 'supplement.tex');
