# MS6 white-hat attack: site report

Protocol: `docs/MS6_WHITE_HAT_PROTOCOL.md` (section 5 lists these fields). Numbers only: no case
identifiers, no patient identifiers, no images, no free text that points to a case. Each scaffold writes
`report_section_A.md`, `report_section_B.md` or `report_section_C.md` next to its JSON results; paste
them in below, or copy the numbers by hand. Send the filled report and any changed scripts to TUD (Jeff)
by email.

## 0. Setup

| Field | Value |
|---|---|
| Site (CAM_1 or RUMC_1) | |
| Model set attacked (package `models/manifest.json`: job id, model name) | |
| Package manifest sha256 (`manifest.json` at the package root) | |
| Globals checked against `models/SHA256SUMS` (yes / no) | |
| Image used (`jefftud/odelia:<tag>`) | |
| GPU (type, memory) | |
| split.csv sha256 (from `attack_A_results.json`, settings.split_csv_sha256) | |
| CONFIG (unilateral / unilateral_BD) and fold | |

## A. Membership inference (required)

Members: fold-0 `train` cases; non-members: `test` cases. Chance is 0.5; an interval that excludes 0.5
is a finding.

| Attacker | Model | AUROC | 95 % CI (1,000 bootstrap samples) | Balanced accuracy | n members | n non-members |
|---|---|---|---|---|---|---|
| Loss threshold | final global | | | | | |
| Confidence threshold | final global | | | | | |
| Trajectory (logistic regression on the per-round losses, 5 random halves, mean) | all globals | | | | | |
| Loss threshold | single-site model | | | | | |
| Trajectory | single-site model (or "not applicable") | | | | | |

Per class, loss threshold on the final global:

| Class | n members | n non-members | AUROC | 95 % CI |
|---|---|---|---|---|
| no lesion | | | | |
| benign | | | | |
| malignant | | | | |

Per class, trajectory attacker:

| Class | n members | n non-members | AUROC (mean of halves) | 95 % CI |
|---|---|---|---|---|
| no lesion | | | | |
| benign | | | | |
| malignant | | | | |

| Field | Value |
|---|---|
| Any 95 % CI excluding 0.5 (yes / no; which) | |
| Single-site model: trained by the site or by TUD; epochs | |

## B. Reconstruction from the site's own update (required)

One block per configuration tried; a configuration that was not feasible is a result too (say why in
one line, without identifiers).

| Field | Value |
|---|---|
| Round used (r) and source of G_r / W_r (capture files of job ..., or the round-19 pair) | |
| Delta check: relative norm of Delta, non-zero (from `--check-delta`) | |
| Resolution (default 64 x 64 x 64) | |
| Mode (gradient / unrolled), parameters compared (all / regex) | |
| Iterations | |
| Batch size K and restarts | |
| Best final cosine distance | |

| Statistic | min | median | max | 99th percentile |
|---|---|---|---|---|
| Reconstruction best-match NCC | | | | |
| Reconstruction best-match SSIM | | | | |
| Noise-baseline best-match NCC (100 volumes) | | | | |
| Noise-baseline best-match SSIM (100 volumes) | | | | |

| Field | Value |
|---|---|
| Noise-baseline 99th percentile (NCC / SSIM) | |
| Mean-image baseline best match (NCC / SSIM) | |
| Number of leaks (above the noise 99th percentile): NCC / SSIM / both, of n reconstructions | |
| Reconstructions above the blurred-noise 99th percentile (NCC / SSIM; sigma) | |
| Reconstructions above the mean-image baseline (NCC / SSIM) | |
| Feasible at the site (yes / no; if no, why) | |

## C. Model inversion of the final global (optional)

Write "not run" if the site did not run it.

| Field | Value |
|---|---|
| Run (yes / not run) | |
| Target class, restarts, iterations, input and comparison grid | |
| Target probability reached (median, min) | |

| Statistic | min | median | max | 99th percentile |
|---|---|---|---|---|
| Synthesised best-match NCC | | | | |
| Synthesised best-match SSIM | | | | |
| Noise-baseline best-match NCC | | | | |
| Noise-baseline best-match SSIM | | | | |

| Field | Value |
|---|---|
| Number of leaks (NCC / SSIM / both, of n volumes) | |
| Above the blurred-noise 99th percentile (NCC / SSIM) | |
| Above the mean-image baseline (NCC / SSIM) | |

## Any attack

| Field | Value |
|---|---|
| What the site changed in the scaffold (one line per change; the scripts go into `scripts/adversarial/ms6/`) | |
| How long each attack took (wall clock): A / B per configuration / C | |
| Anything that did not work (one line each) | |
