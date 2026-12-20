# DLTNet — conference draft v0.1 (results left blank)

Draft of **DLTNet: Lag-Aware Neighbour Corrections on a Closed-Form Anchor for Multivariate Time Series Forecasting**,
in the format of ICML. DLTNet is the stand-alone forecaster of the code repository `unforgettablerep/Mamba-DLT`
(branch `main`); this draft describes its configuration at commit `eaa137f` (20 December 2026), the one used on all
thirteen datasets. The experiments are still running, so **every result is blank**: the cells of the tables print a
grey dash (`\tbd`), and the text that will describe the results is a red `[TODO: ...]` that says what to write.

The DLT-Mamba journal manuscript (formerly in `unforgettablerep/mambadltpaper`) is a different paper; this draft cites
it anonymously for the lag-aligned loss (*Anonymous 2026b*).

## Where the paper is edited

All work on the paper, this draft and every later version, is edited and committed in this repository, on the branch
`main`. The code and the experiment results stay in `unforgettablerep/Mamba-DLT`; a commit that fills in results names
the results file and the code commit they come from.

## Format

- **Style:** `icml2026.sty` and `icml2026.bst`, the official files of the ICML 2026 site (the latest the site offers on
  20 December 2026; the ICML 2027 files are not published yet). When they are, replace the two files and the package
  name in `main.tex`: the commands of the style are the same from year to year.
- **Blind submission:** `\usepackage{icml2026}` hides the authors. `\usepackage[preprint]{icml2026}` gives the arXiv
  version, `\usepackage[accepted]{icml2026}` the camera-ready version.
- **Length:** ICML allows 8 pages for the main body (9 in the camera-ready version); the Impact Statement, the
  references and the appendix do not count. The main body of v0.1 ends on page 7 with the results blank, which leaves
  about a page for the text of the results.
- **Required parts:** the Impact Statement (unnumbered, before the references) is there. Companion manuscripts under
  review are cited as *Anonymous (2026a, 2026b)*; ICML asks for anonymised copies of them in the supplementary
  material.

## Build

```
latexmk -pdf main.tex
```

TeX Live 2023 or later (the packages of `texlive-latex-extra`, `texlive-science` and `texlive-pictures`). `main.pdf`
is committed: 15 pages, of which 6.5 main body, then the Impact Statement, the references and the appendix (A–H).

## Files

| File | Content |
| --- | --- |
| `main.tex` | preamble, title, abstract, Impact Statement; inputs the sections |
| `sections/introduction.tex` | motivation, approach, contributions |
| `sections/related.tex` | channel independence and dependence, lead–lag models, cycles and linear maps, state space models, objectives |
| `sections/method.tex` | setup; neighbours and lags (Eq. 1); the anchor: weekly cycle with split-half shrinkage (Eq. 2), normalisation (Eq. 3), ridge map (Eq. 4); the corrections: MLP, sparse delay-aware mixer (Eq. 6), forward lead-lag transfer (Eqs. 7–8); lead-time shrinkage (Eq. 9, Proposition 1); objective (Eqs. 10–11); complexity |
| `sections/experiments.tex` | setup, main results, ablation, analysis (all results blank) |
| `sections/conclusion.tex` | conclusion and limitations |
| `sections/appendix.tex` | A datasets; B derivations (ridge weights, Lemma 1 on the split-half share, proof of Proposition 1, the two parts of the transfer, Figure 3); C implementation (Table 5, Algorithm 1); D sources of the baseline results; E selection protocol and the options of the ablation variants; F reproducibility; G relation to the companion manuscripts; H full results |
| `figures/architecture.tex` | Figure 1 (TikZ) |
| `tables/*.tex` | Tables 1–3, 8 and 9 with blank cells, written by `tables/src/make_tables.py` |
| `references.bib` | the entries of the DLT-Mamba manuscript plus those added for this draft |

## What the paper claims and what it cites

- **Claimed:** the closed-form anchor (a weekly cycle shrunk toward the daily cycle by split-half reliability, a ridge
  map fitted under the window normalisation) with corrections that start at zero; the sparse delay-aware neighbour
  mixer; the lead-time shrinkage; the evaluation with one configuration on all datasets.
- **Cited, not claimed:** the distributed-lag kernels of the transfer, their input-dependent coefficients and the
  selection of neighbours by lagged cross-correlation (the DLT manuscript, *Anonymous 2026a*); the lag-aligned loss
  (the DLT-Mamba manuscript, *Anonymous 2026b*). Appendix G lists what DLTNet adds to the kernels (the forward moves of
  the leaders split into an observed and a predicted part, log-spaced initial profiles, per-step gains); a TODO asks
  the authors to state which of these the DLT manuscript already contains, so that the rest can be claimed.

## Numbers

No result is in the draft. The numbers that are there are configuration values (`T = 96`, `k = min(8, C - 1)`,
`L = 48`, `kappa = 15`, the loss weights, the training schedule), dataset statistics (the table of the README of the
code repository), the venues and table numbers of the baseline sources (`scripts/compare_latest.py` of the code
repository), and arithmetic on them: 8,640 / 720 = 12 independent 720-step moves in the training split of ETTh1,
883 × 10 attention pairs on PEMS07, and the weights of Figure 3 for the training splits of ETTm1 (34,560 steps), ETTh1
(8,640) and Exchange (5,311), from the split rules of `src/data_provider/data_loader.py`.

## TODO before submission

Every `\todo{...}` prints in red; none may remain in the submission.

1. The results: the abstract, the contributions, Section 4.2 (Table 1), Section 4.3 (Table 2), Section 4.4
   (Figure 2, Table 3), the conclusion, and Tables 8 and 9.
2. Baselines: fill their columns from the sources of Appendix D (Table 6); decide whether the strongest are rerun with
   one configuration; fill or mark the datasets that a source does not report (n/r).
3. Selection: the validation changes of the decisions of the final configuration over the 52 settings (the shrunk
   weekly cycle against the daily cycle, the attention over all variables, `kappa` with `scripts/shrink_check.py`).
4. The GPU type, the run time and the variation between runs (the draft says that all runs use seed 2021).
5. Appendix G: what the DLT manuscript already contains.
6. An anonymous link to the code (Appendix F), and anonymised copies of the two companion manuscripts.
