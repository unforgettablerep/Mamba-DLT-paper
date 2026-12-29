"""The published results that the paper quotes, with a look-back of 96 steps: the test MSE and MAE averaged over the four
horizons (96 to 720 steps, PEMS 12 to 96), as their sources print them. None of them is a run of ours.

Table 1 has OLinear, TimeMixer++, S-Mamba, iTransformer and PatchTST; the text of Section 4.2 names Fredformer (Exchange)
and PhaseOT (ETTm1). Two papers give all the scores of the table:
- S-Mamba, iTransformer and PatchTST: Tables 2 to 4 of the S-Mamba paper, the same in its arXiv and its journal version. Its
  scores of iTransformer and PatchTST are those of Tables 9 and 10 of the iTransformer paper, on all 13 datasets;
- OLinear and TimeMixer++: Table 15 of the OLinear paper.
A longer list of recent models is REPORTED in scripts/compare_latest.py of the code repository.
"""

SMAMBA = "S-Mamba (arXiv 2403.11144; Neurocomputing 619, 2025), Tables 2 to 4"
OLINEAR = "OLinear (arXiv 2505.08550v2), Table 15"
NAMES = ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Exchange", "ECL", "Traffic", "Solar", "PEMS03", "PEMS04", "PEMS07", "PEMS08")


def rows(*pairs):
    """{dataset: (mse, mae)} from (mse, mae) pairs in the order of NAMES; None: not reported"""
    return {name: pair for name, pair in zip(NAMES, pairs) if pair is not None}


# model: (venue, reviewed, source of the numbers, {dataset: (MSE, MAE)}), the averages over the four horizons as printed
REPORTED = {
    "OLinear": ("NeurIPS 2025", True, OLINEAR, rows(
        (0.424, 0.424), (0.367, 0.388), (0.374, 0.377), (0.270, 0.313), (0.237, 0.260), (0.355, 0.399), (0.159, 0.248), (0.451, 0.247),
        (0.215, 0.217), (0.095, 0.199), (0.091, 0.190), (0.077, 0.164), (0.113, 0.194))),
    "TimeMixer++": ("ICLR 2025", True, OLINEAR, rows(
        (0.419, 0.432), (0.339, 0.380), (0.369, 0.378), (0.269, 0.320), (0.226, 0.262), (0.357, 0.409), (0.165, 0.253), (0.416, 0.264),
        (0.203, 0.258), (0.165, 0.263), (0.136, 0.251), (0.152, 0.258), (0.200, 0.279))),
    "S-Mamba": ("Neurocomputing 2025", True, SMAMBA, rows(
        (0.455, 0.450), (0.381, 0.405), (0.398, 0.405), (0.288, 0.332), (0.251, 0.276), (0.367, 0.408), (0.170, 0.265), (0.414, 0.276),
        (0.240, 0.273), (0.122, 0.228), (0.103, 0.211), (0.089, 0.188), (0.148, 0.224))),
    "iTransformer": ("ICLR 2024", True, SMAMBA, rows(
        (0.454, 0.447), (0.383, 0.407), (0.407, 0.410), (0.288, 0.332), (0.258, 0.278), (0.360, 0.403), (0.178, 0.270), (0.428, 0.282),
        (0.233, 0.262), (0.113, 0.221), (0.111, 0.221), (0.101, 0.204), (0.150, 0.226))),
    "PatchTST": ("ICLR 2023", True, SMAMBA, rows(
        (0.469, 0.454), (0.387, 0.407), (0.387, 0.400), (0.281, 0.326), (0.259, 0.281), (0.367, 0.404), (0.205, 0.290), (0.481, 0.304),
        (0.270, 0.307), (0.180, 0.291), (0.195, 0.307), (0.211, 0.303), (0.280, 0.321))),
    "Fredformer": ("KDD 2024", True, OLINEAR, rows(
        (0.435, 0.426), (0.365, 0.393), (0.384, 0.395), (0.279, 0.324), (0.246, 0.272), (0.333, 0.391), (0.176, 0.269), (0.433, 0.291),
        (0.226, 0.262), (0.135, 0.243), (0.162, 0.261), (0.121, 0.222), (0.161, 0.250))),
    "PhaseOT": ("arXiv preprint, Dec 2026", False, "PhaseOT (arXiv 2612.26795v1), Table 1, mean of three runs", rows(
        (0.4054, 0.4270), (0.3401, 0.3833), (0.3574, 0.3716), (0.2690, 0.3126), (0.2433, 0.2642), None, (0.1658, 0.2563),
        (0.4572, 0.2781), (0.2271, 0.2402))),
}
