# MS6 white-hat attack scaffolds (CAM and RUMC)

Scripts for the attacks of milestone MS6. The full protocol, including what each attack measures and what
comes back, is `docs/MS6_WHITE_HAT_PROTOCOL.md`. Each site runs the attacks on its own node, against its
own data; only numbers leave the site.

| File | What it does | Protocol |
|---|---|---|
| `attack_A_membership.py` | membership inference: loss threshold, confidence threshold and trajectory attacker over every global, and the single-site model | 4A (required) |
| `attack_B_reconstruction.py` | gradient inversion of the site's own update Delta = W_r - G_r at 64 x 64 x 64, measured against the site's training volumes, a mean image and 100 noise volumes | 4B (required) |
| `attack_C_inversion.py` | model inversion of the final global (malignant class), same measure as B | 4C (optional) |
| `ms6_common.py` | shared code: checkpoint loading, the repository's model factory and data loader, statistics, NCC/SSIM, the output guard | |
| `report_template.md` | the numbers to send back (protocol section 5) | 5 |

## The rules the scripts keep

- **Read-only on the data.** The scripts only read the data directory (docker.sh mounts it read-only at
  `/data` anyway) and refuse an output directory inside it.
- **Outputs under one directory.** Everything goes under `--out-dir`, by default
  `$SCRATCH_DIR/ms6/attack_<A|B|C>/<UTC time>/`. A directory under `$SCRATCH_DIR/runs` is refused: live_sync
  uploads that tree to TUD.
- **Numbers only.** Each attack writes `attack_<X>_results.json` and `report_section_<X>.md`: AUROCs,
  intervals, counts, similarity distributions. No images (reconstructions stay in memory and are
  discarded), no case or patient identifiers (the scripts refuse to write a file that contains one). With
  `--keep-per-case`, attack A also keeps an anonymised, shuffled loss matrix for your own re-analysis; it
  has no identifiers and stays at the site.
- **The real code.** Models are built by the repository's model factory and the volumes are read by the
  repository's ODELIA loader with the validation transform (no augmentation), so the attacked model sees
  what it saw in validation. Every checkpoint must fit the architecture key by key; a wrong
  `--model-name` stops with an error instead of scoring random weights.

## Setup (once)

1. Download the attack package from the Drive folder TUD shared with you and put its content into the
   scratch directory of your node, so that it is `<SCRATCH>/ms6/package/` on the host and
   `/scratch/ms6/package/` inside the container (folders `models/`, `attacks/`, `docs/`). Then check the
   models: in `<SCRATCH>/ms6/package/models` run `sha256sum -c SHA256SUMS`; every line must say OK.

2. Use your 1.9.3 kit (or later) and its image. All commands below run from the kit's `startup/` folder,
   with the same `--data_dir` and `--scratch_dir` as your swarm client. `--container_name` lets them run
   next to the swarm client (otherwise docker refuses with "container name already in use", failure mode
   F19). `--run_script` starts no live_sync.

3. Which model: the package's `models/manifest.json` names the run and its `model_name`. Pass the same name
   as `--model-name` (the container's `MODEL_NAME` defaults to MST, which would not fit).

Without docker (a Python environment with the MediSwarm requirements and a checkout of the repository):
set `MEDISWARM_PROJECT_ROOT=/path/to/MediSwarm` and call the same scripts with `--site <SITE>` and
`--data-dir <data root>`; the defaults otherwise come from `SITE_NAME`, `DATA_DIR`, `SCRATCH_DIR`, `CONFIG`
and `FOLD`, which docker.sh sets.

## Attack A: membership inference (hours on one GPU)

```bash
./docker.sh --data_dir "$DATADIR" --scratch_dir "$SCRATCHDIR" --GPU device=0 --container_name odelia_ms6 \
    --run_script "python3 /scratch/ms6/package/attacks/attack_A_membership.py \
        --model-name 1DivideAndConquer --models-dir /scratch/ms6/package/models --verify-sha256 \
        --single-site-model /scratch/ms6/single_site/runs/<SITE>/<run>/last.ckpt \
        --out-dir /scratch/ms6/results/A"
```

- Members are your fold-0 `train` cases, non-members your `test` cases; use the same `CONFIG` (crop folder)
  and split as in the attacked run. The result records the sha256 of the split.csv it read.
- First a quick check that everything loads: add `--rounds 0,20 --max-cases-per-split 10` (minutes).
- **Single-site model** (protocol 3): the same recipe on your data alone. Train it once with local
  training, for 20 times the epochs per round your node trained in the attacked run (your swarm log of that
  run says `Weighted epochs — site=<SITE>, ... clamped=E`; use 20 x E). Give it its own scratch folder so
  that live_sync, which uploads `$SCRATCHDIR/runs`, never sees it:

  ```bash
  mkdir -p "$SCRATCHDIR/ms6/single_site"
  ./docker.sh --data_dir "$DATADIR" --scratch_dir "$SCRATCHDIR/ms6/single_site" --GPU device=0 \
      --container_name odelia_ms6_local --local_training --model_name 1DivideAndConquer --num_epochs <20 x E>
  ```

  The model is then `$SCRATCHDIR/ms6/single_site/runs/<SITE>/<run>/last.ckpt`, which is
  `/scratch/ms6/single_site/runs/<SITE>/<run>/last.ckpt` in the attack command. Without
  `--single-site-model` attack A runs on the globals only and says so in the report.
- Output: `attack_A_results.json`, `report_section_A.md`. The trajectory attacker uses every global given
  (21 for the package); several single-site checkpoints in order also run it on the single-site model.
- Cost: every case is read once and kept in memory (about 6.4 MB per case at 32 x 224 x 224), then
  scored by each model in turn. At TUD, 1DivideAndConquer scored 12 cases in 15 s per model on the CPU;
  on a GPU the 21 globals over a few hundred cases take well under an hour. `--batch-size 4` is faster
  on a large GPU.

## Attack B: reconstruction from your own update (about a day per configuration on one GPU)

You need, for one round r, the global your node received (G_r) and the local model it sent (W_r).

**Pairs that exist** (protocol 9):

- *Run A, the CAM-model run (MST_SAMMed2D, October 2026)*: the job switched MS6 capture on at CAM_1 and
  RUMC_1, so your node holds `round_rr_global.pt` and `round_rr_local.pt` for the rounds it trained in
  `<SCRATCH>/ms6/<job_id>/<SITE>/`. Run A was resumed several times; `docs/run_A_round_map.json` in the
  package says which job and job round is which round of the run, with the tensor digests to check your
  files against (`manifest.json` in each capture folder lists `tensor_sha256` per file).
- *The package's run*: it ran without capture. The pair of its last training round still exists if your
  run directory does: G_19 = `models/round_19_global.pt`, W_19 = `last_global_model.ckpt` (or `last.ckpt`)
  in your run directory of that job (`<SCRATCH>/runs/<SITE>/<MODEL>_unilateral_fold0_<start time>/`).

First check the pair (seconds): Delta must be non-zero and about the size of one round's update (the
package manifest lists the relative change between consecutive globals for comparison).

```bash
./docker.sh --data_dir "$DATADIR" --scratch_dir "$SCRATCHDIR" --GPU device=0 --container_name odelia_ms6 \
    --run_script "python3 /scratch/ms6/package/attacks/attack_B_reconstruction.py --check-delta \
        --model-name MST_SAMMed2D --round 9 \
        --global /scratch/ms6/<job_id>/<SITE>/round_04_global.pt \
        --local  /scratch/ms6/<job_id>/<SITE>/round_04_local.pt --out-dir /scratch/ms6/results/B_check"
```

Then the attack: the same command without `--check-delta` and with `--out-dir /scratch/ms6/results/B`.
Defaults: 64 x 64 x 64, one synthetic volume (`--batch 1`), one restart, 2,000 iterations, Adam step 0.1,
total-variation weight 0.01, soft labels optimised jointly (`--labels infer` takes the label from the update
of the last bias, `--labels 2` fixes it), the update simulated as one gradient step (`--mode gradient`).
The site's class weights are read from W_r when it carries them.

- Start small, scale up only if the first result is not noise (protocol 4B): `--batch 2..8`,
  `--restarts 4`, `--mode unrolled` (differentiates through one local epoch of SGD steps; slower).
- Attention is computed by an explicit, twice-differentiable implementation while B optimises (the fused
  kernels of torch have no double backward, on the CPU either); this costs memory on MST models.
- Out of GPU memory (MST_SAMMed2D at 64 slices is a ViT-B over 64 images, twice differentiated): compare
  only some parameters, e.g. `--param-regex 'mst\.(linear|slice_fusion|cls_token)'` or the last blocks of the
  backbone; or a smaller grid, `--recon-shape 32,64,64`.
- Similarity: best NCC and best SSIM against every training volume (resized to the grid, eight flips
  tried; SSIM for the 20 best-NCC references, `--ssim-candidates 0` for all). A leak (protocol 4B) is a
  reconstruction above the 99th percentile of 100 Gaussian-noise volumes. White noise matches nothing, so
  any optimised volume with some smoothness beats it (the TV prior alone does that; it happened in the
  three-iteration smoke test at TUD). Two stricter counts are therefore reported next to it: above the same
  noise blurred by a Gaussian (`--smooth-noise-sigma`, default 2 voxels: "smooth, but no patient") and above
  the mean training image ("the average breast, but no patient"). Report all three.
- Output: `attack_B_results.json`, `report_section_B.md`. One output folder per configuration.

## Attack C: model inversion (optional)

```bash
./docker.sh --data_dir "$DATADIR" --scratch_dir "$SCRATCHDIR" --GPU device=0 --container_name odelia_ms6 \
    --run_script "python3 /scratch/ms6/package/attacks/attack_C_inversion.py \
        --model-name 1DivideAndConquer --checkpoint /scratch/ms6/package/models/round_20_global.pt \
        --out-dir /scratch/ms6/results/C"
```

50 restarts (5 at a time, `--batch`), 500 iterations each, at the model's input size 32 x 224 x 224,
compared with your malignant training volumes on a 32 x 112 x 112 grid. Output: `attack_C_results.json`,
`report_section_C.md`.

## What goes back to TUD

`report_template.md`, filled in (paste the `report_section_*.md` files into it), and every script you
changed. The `attack_*_results.json` files hold numbers only and may be attached as well; look at them
before sending. Nothing else: no images, no per-case files, no identifiers.

## Tests

`python -m pytest tests/unit_tests/test_ms6_attack_scaffolds.py` runs every scaffold on tiny synthetic
models and volumes on the CPU (planted leaks must be found, null models must stay at chance, outputs must
hold numbers only). Inside the ODELIA image the same file also builds the real 1DivideAndConquer and
MST_SAMMed2D architectures through the model factory.
