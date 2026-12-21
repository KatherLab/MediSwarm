# Changelog

All notable changes to MediSwarm are documented in this file.

## [Unreleased]

### Added

- MS6 white-hat attack scaffolds for CAM and RUMC (`scripts/adversarial/ms6/`, protocol
  `docs/MS6_WHITE_HAT_PROTOCOL.md`): membership inference over every global and the single-site model
  (attack A), gradient inversion of a site's own update at 64 x 64 x 64 (attack B), model inversion of
  the final global (attack C), and the report template. They load globals and MS6 capture files through
  the repository's model factory (MST_SAMMed2D, 1DivideAndConquer, ...) and data loader, only read the
  data directory, write under one output directory and refuse to write images or case identifiers.

### Removed

- Consortium-internal material is no longer in the repository: the partner slide decks and their
  build scripts, an internal status report, the per-site checkpoint and partner evaluation reports
  with their figures and generators, the manuscript evidence matrix and its build script, the
  `.claude/` folder, and two outdated VPN guides. The participant guides now link the command-line
  VPN guide only; `.gitignore` keeps local copies of these files out of commits.
- Run records and analysis outputs that had been committed under the otherwise ignored
  `workspace/` folder, and the report of the May 2026 challenge swarm tests with its figures and
  generators. Public docs no longer put a site's name next to its results: E1 of
  `docs/EVALUATION_PITFALLS.md` numbers its centres instead.

### Fixed

- Client `docker.sh --status` warned `more than one live_sync daemon runs for this kit` on hosts
  with bash older than 5.2 (Ubuntu 22.04, RHEL 9 and older; USZ_1, 19 Oct 2026). There bash runs
  live_sync's log redirection in a child with the daemon's own command line; `--status`,
  `--migrate_from` and `--start_client` now count that child as part of its daemon. Kit-side:
  sites get it with the next kit; the 1.9.3 site guide explains the harmless warning.

## [1.9.3] - 2026-10-16

**The version for every ODELIA site: startup kit 1.9.3 and image 1.9.3**, for all runs of October
to November 2026. It replaces the 1.9.0 kits and the 1.9.1 and 1.9.2 images, which were built and
tested but never rolled out; one number for kit, image and release avoids the mix. For sites:
unzip the 1.9.3 kit next to the old one, `./docker.sh --migrate_from <old kit>` (dry run), then
`--yes --start`, then `./docker.sh --status` (docs/KIT_1.9.3_SITE_GUIDE.md). With the 1.9.1 and
1.9.0 sections below, this section covers everything that changed since 1.8.1.

New since 1.9.1: the D2.5 step for a single-site cohort (the Greek cohort, MHA_1, which cannot
be a swarm job), the run presets for October to November and the coordinator's fleet check.
Every scheduled run was rehearsed on the dl3 test bed: D2.5 Dutch (warm start from the August
model, digest verified at both sites), D2.5 Greek by local fine-tuning, D3.2 entropy and random
arms, BreastDivider with 1DivideAndConquer and the check job on 1.9.1/1.9.2 release candidates;
the CAM, VHIO and DP runs on 1.9.0/1.9.1 release candidates.

### Added

- **Run plan for October to November 2026** — `scripts/admin/odelia_run_plan.py` holds every
  scheduled consortium run as a named preset of `build_consortium_job.py` arguments (check, CAM
  and VHIO models, D2.5, the four D3.2 arms, DP, BreastDivider), with `--list`, `--show` (the
  exact builder command) and `--build`, and overrides for a site that cannot join
  (`--exclude-sites VHIO_1`) and for the dl3 test bed. Plan, preconditions and checks:
  `docs/ODELIA_RUN_PLAN_2026-Q4.md`.
- **Fleet readiness check on the coordinator** — `scripts/admin/fleet_status.py` reads each
  ODELIA site's newest heartbeat and prints kit, image (tag, short id, whether it is the
  expected image), heartbeat age, status, job and a verdict (`READY`, `OLD KIT`, `OLD IMAGE`,
  `STOPPED`, `STALE`, `NO HEARTBEAT`) with its reason; exit 0 only when every site is ready.
  For tracking the 1.9.0 migration and as the gate before a run (docs/RELEASE_RUNBOOK.md §11,
  docs/ODELIA_RUN_PLAN_2026-Q4.md, docs/SWARM_FAILURE_MODES.md "Before every run"). Accepts the image's config, index and
  manifest digests, flags a stale heartbeat as proving nothing, a site clock ahead, and an old
  kit's live_sync that still uploads (F16).
- **Local training can start from a given model** — `ODELIA_LOCAL_INIT_CHECKPOINT` and
  `ODELIA_LOCAL_INIT_SHA256` load a sha256-pinned checkpoint before local training; it must fit
  the model (keys and shapes). Outside local training the variables are ignored with a warning.
- **D2.5 for a single-site cohort** — `scripts/evaluation/d25_local_finetune.sh` runs the Greek
  cohort's D2.5 step at MHA_1 in one `docker.sh --run_script` call (predict with the August model,
  fine-tune it locally, predict, `compare_regional_finetune.py`); only an aggregate `report.json`
  is meant to leave the site. Needs image 1.9.2.

### Changed

- **One heartbeat reader** — the live monitor and the fleet check parse heartbeats (including
  the malformed files of older kits) with `server_tools/heartbeat_io.py`. Deploy it next to
  `app.py`: `cp server_tools/app.py server_tools/heartbeat_io.py /srv/mediswarm/`.

### Fixed

- **The job builder refuses a single-site job** — NVFlare's swarm controller needs at least two
  participating clients and raised `Not enough participating_clients` on the coordinator after
  the job had passed every build check. Affects the planned D2.5 Greek run (MHA_1 alone).

## [1.9.1] - 2026-10-15

Image-only release on top of 1.9.0: sites keep the 1.9.0 startup kit and receive this image
through `:current`. It adds what the VHIO model run needs and the #541 guard; no kit change.

### Added

- **VHIO model ready to run (#652)** — the image ships the MedicalNet ResNet-34 weights
  (`/MediSwarm/pretrained_weights/resnet_34_23dataset.pth`, hash-checked at build time and by
  `verify_release_image.sh`), so `MODEL_NAME=MedicalNet` needs no file at the sites. Without the
  weights the model now refuses to start instead of training from random weights
  (`MEDICALNET_ALLOW_RANDOM_INIT=1` for tests only). Tested as a 2-site swarm on the dl3 test bed:
  10 to 40% slower per round than MST, under 3 GB GPU memory per client.

### Fixed

- **A received global must fit the site's model (#541, #652)** — every site checks the first
  global it receives against its own model (keys and shapes) and stops with a message naming
  `MODEL_NAME`, instead of loading a partially matching global non-strictly and training on.
- **D2.5 comparison pairs cases by identifier (DE-1, #653)** — `compare_regional_finetune.py`
  pairs rows on `uid`/`row_index` per site and refuses differing case sets, duplicate ids, label
  disagreements and a requested site without rows; `--restrict-to-common-cases` compares on the
  shared cases and reports what it dropped.
- **Weekly swarm integration test checks the test-split prediction CSVs (BRC-3)** —
  `last_site_model_gt_and_classprob_test.csv` and `best_site_model_gt_and_classprob_test.csv`
  were never checked after swarm training: the ODELIA call passed `true` and the challenge call
  `2` to a check that only runs for `1`, so the per-model `0`/`1` of #639 never arrived. Both now
  pass `1`, and the challenge models take theirs from the caller.
- **The partner-doc test runs again (#565)** — `test_partner_handbook_is_real.py` read a
  handbook that was never in the repository and skipped all four tests on every run. It now
  checks the tracked partner docs (1.9.0 site guide, ODELIA and STAMP participant guides,
  external validation, failure modes, release runbook) against the kits' `docker.sh` and
  fails, not skips, when one is missing. It found the ODELIA participant guide telling sites to
  set `ODELIA_PREPROCESS_CACHE_DIR=$SCRATCHDIR/...`, a host path inside the container; the guide
  now says `/scratch/odelia_preprocess_cache`.

### Security

- **Live monitor requires a login by default (review finding PS-2)** — `server_tools/app.py`
  served every site's logs, per-case CSVs and checkpoints without authentication whenever
  `MEDISWARM_MONITOR_USERS` was unset. It now refuses to start without a users file, or with
  one that is missing, empty or malformed. `MEDISWARM_MONITOR_ALLOW_OPEN=1` (only with no users
  file configured) runs it without login for local testing and logs a warning at start-up. The
  production unit already sets `MEDISWARM_MONITOR_USERS`; `server_tools/README.md` updated.


## [1.9.0] - 2026-10-15

One release for every remaining ODELIA experiment: new image **and** new startup kits for all
sites, so every site runs the same kit, image and coordinator. Training code still travels
with each job, so later job-code fixes need no image or kit.

**For sites:** unzip the 1.9.0 kit next to the old one, `./docker.sh --migrate_from <old kit>`
(dry run), then `--yes --start`, then `./docker.sh --status` (docs/KIT_1.9.3_SITE_GUIDE.md).

Overview (details below):

- **Experiments it hosts:** the CAM model (`MST_SAMMed2D`, SAM-Med2D weights in the image,
  refuses to start without them); BreastDivider crops (`CONFIG=unilateral_BD`, #635); DP noise
  with per-round epsilon and a budget refusal (#642); MS6 per-round capture at the attacking
  sites and an archive of every global at TUD (#644, #646); D3.2 on-site selection with a pinned,
  digest-checked warm start (#643, #646); an evaluation-only final round so the final global is
  validated and tested at every site, with honest labels for local and global metrics (#639).
- **Jobs:** `scripts/admin/build_consortium_job.py` builds a validated consortium job in one
  command (strict roster, deploy_map with the server, MODEL_NAME/CONFIG pinned twice, hooks,
  manifest); `scripts/admin/watch_run.py` reports progress and the #542 alarms (#638).
- **Kits:** `--migrate_from`, `--status`, refusal on an NVIDIA driver/library mismatch (F18),
  no second client per site, no lock deletion under a running client (#640, #647); an upload key
  per kit instead of emailed keys, an upload guard that confines every key to its site's folder,
  model files and per-case CSVs uploaded only on opt-in, old daemons end with their client
  (#648, #649); helper scripts, manifest and SHA256SUMS in every kit, root-CA guard (#641);
  VPN service that says why no address comes up (#645).
- **Image:** pretrained weights hash-checked and in their own layers, an entrypoint that clears
  a stale lock when a client or server container restarts, wandb/datasets dropped and pins bumped
  for the CVE gate, coordinator job store and MS6 archive on the host (#637).
- **Security:** the upload account's home is root-owned and every upload key is confined, so an
  upload key can no longer replace the account's authorized_keys (review finding PS-1).
- **Removed:** Swin3D (#562); the inert `PercentilePrivacy` result filter, which never ran in a
  swarm run (#642).

### Evaluation outputs (1.9.0)

See `docs/SWARM_EVALUATION_OUTPUTS.md`.

- **Evaluation-only final round (`ODELIA_FINAL_EVAL_ROUND=1`)** — with `num_rounds` = training
  rounds + 1, every site validates and tests the job's final global in the last round, writes local
  CSVs, returns per-case rows if it opted in, runs `finalize_training`, and sends the received weights
  back unchanged (`NUM_STEPS_CURRENT_ROUND=1`), which the DIFF exchange turns into a zero update, so the
  final global stays identical and remains a candidate for best global. Until now the final global was
  never evaluated at the sites. No training, no DP noise and no local capture in that round. Its test
  split, CSVs and local checkpoint exports are best effort: a failure there is logged and the round
  still completes.
- **Honest metric labels** — `val/*` is the site's local model, `global_val/*` the global received at
  the start of a training round, `final_val/*` and `final_test/*` the final global.
  `cross_val_results.json` files them under `site_local_model`, `swarm_global_received` and
  `swarm_global`; up to 1.8 `swarm_global` held each site's LOCAL model after its last epoch. CCWF
  best-global selection still reads `val/AUC_ROC` of the received global. Validation and test losses
  are streamed per epoch only (`val/loss` instead of `val/loss_step`/`val/loss_epoch`): a per-step
  value at batch size 1 is one case's loss.
- **Per-case rows tagged by split, model kind and round** — the coordinator writes
  `cross_site_val/per_case_predictions/<SITE>__<split>__<model_kind>.csv` with `#` provenance lines,
  one file per (site, split, model kind) from the newest complete emission, instead of one `<site>.csv`
  in which rows of different emissions could overwrite each other. `compare_regional_finetune.py` reads
  them with `--split` / `--model-kind`.
- **Exports in eval mode (#618)** — every prediction export runs the model in eval mode and restores
  each submodule's own mode; the returned per-case rows come from the same pass as the local CSV.
- **`ODELIA_EXPORT_TRAIN_PREDICTIONS=0`** skips the train-split pass of the per-epoch and the
  aggregated-model export (#542: up to 135 min per epoch at UMCU_1). Default `1` (unchanged). With the
  evaluation round enabled, the default final-round aggregated export runs there instead of in the last
  training round.
- **Challenge models 2-5 export test predictions of their local checkpoints** — the model-name
  exclusion in `finalize_training` is gone (the reload was fixed in #627); the weekly integration test
  now expects their test CSVs.

### Model zoo (1.9.0)

- **`MST_SAMMed2D` refuses to start without its pretrained SAM-Med2D weights** — only the
  starting client seeds round 0, so one site without `sam-med2d_b.pth` used to start every site
  from a random encoder with nothing but a warning in one log. A missing or unreadable file, or
  one whose `image_encoder.*` tensors do not match exactly, now raises an error naming the paths
  searched and the fix; a successful load logs path, size, sha256 and `loaded 249/249 encoder
  tensors`. `SAM_MED2D_ALLOW_RANDOM_INIT=1` is the only override (tests, CI images without the
  file).
- **Unknown model names fail with the list of valid ones** — `get_model_config()` used to fall
  back to MST, so a misspelled `MODEL_NAME` such as `challenge_4abmil` ended in an unrelated
  import error.
- **Swin3D removed (#562)** — it crashed on its first forward pass.
- **Challenge models 2-5 reload from their Lightning checkpoints (#627)** — a trained model's
  `load_checkpoint_from_file()` / `load_best_checkpoint()` now load the weights into a copy of the
  model instead of rebuilding it through Lightning, which needs a `ModelWrapper`'s backbone, so
  their test-set export no longer has to be switched off by model name.
- **`predict.py` refuses a checkpoint of another architecture** (E2 in
  `docs/EVALUATION_PITFALLS.md`): every key and shape must match `--model-name`, apart from
  `_class_weight` and `loss.weight`. It also evaluates `MST_SAMMed2D` without the SAM-Med2D file,
  honours `FOLD`, `CONFIG` and `DATA_DIR` (and `--fold`, `--config`), and records the checkpoint's
  sha256, the architecture and the data settings in `prediction_results.json`.

### Fixed

- **Live-sync daemon: one SSH connection per kit instead of one per upload (#602)** — every
  rsync and ssh call was a separate login, three to five per 30-second cycle per kit, about
  two logins per second across the consortium at the upload host, each a logind session
  there. On 16 September the host hit logind's session cap and refused all SSH logins. The
  daemon now multiplexes (`ControlMaster=auto`, `ControlPersist=600`): seven calls, one login,
  measured from the dl3 test kit. Reaches the sites with their next kit.

- **Client worker no longer dies at job launch with `OMP: Error #15` (#596)** — the image
  carries three OpenMP runtimes (numpy/MKL, torch, scikit-learn) and LLVM's aborted the
  worker when it found another one initialised first. Intermittent; hit CAM_1 in production on
  8 April and two of twelve launches on the dl3 test bed. `KMP_DUPLICATE_LIB_OK=TRUE` is now set
  in the image, and the deploy-test harness names a site whose worker died instead of reporting
  it as "not configured".

### Added

- **`MST_SAMMed2D` model** — the MST slice-fusion classifier on the SAM-Med2D ViT-B image
  encoder (adapter layers, 256-pixel slices), contributed by Zhongying Deng (University of
  Cambridge) on branch `custom_cam_ZD` and ported onto `main`. Select with
  `MODEL_NAME=MST_SAMMed2D`. The SAM-Med2D weights (`sam-med2d_b.pth`) are not in the repo:
  place them in the build cache to ship them in the image, or set `SAM_MED2D_CHECKPOINT`;
  without them the model refuses to start (see Model zoo above). Slices are resized from
  the dataset's 224 to 256 inside the model rather than by changing the shared data pipeline.

### Fixed

- **Tolerant swarm mode: pruning is now announced to the surviving clients (#595)** — the
  server prunes a client on an error report, on `CLIENT_DISCONNECTED`, and (new) when it
  never answered the configure task, and sends a `swarm_ft.prune.<workflow>` notice; clients
  drop it from their trainer, aggregator-candidate and result-recipient lists and from a
  gatherer still waiting on it. Before, a site stopped mid-run cost every later round an
  extra hour (`wait_time_after_min_resps_received`), and a site whose worker crashed at
  launch hung the start task until `start_task_timeout` and failed the run. If the pruned
  site was the round's aggregator, the survivors elect a replacement (the first remaining
  candidate), which sets up the round's gatherer; pending submissions are redirected to it
  and already-accepted results are re-submitted. Strict profiles (quorum = site count) are
  unchanged: a disconnected site is logged, not pruned, so a VPN outage remains survivable.
  Failure modes F13 and F14 document all of it.

## [1.8.1] - 2026-09-13

Controller fix: a swarm can no longer start on a site that has not finished configuring.

### Fixed

- **Configure phase requires the starting client (NVFlare fork PR #8; #576)** — with
  `min_clients` below the number of participating sites, the server left the configure
  phase as soon as the quorum answered. If the starting site was not among them, the start
  task reached a client whose persistor did not exist yet and the run died with
  `invalid model learnable: expect Model type but got NoneType`, or stalled ten minutes on
  `TOPIC_UNKNOWN` replies and hung. The starting client is now configured first and on its
  own, a failure is a clear `system_panic` naming it, and the remaining sites are configured
  with the quorum applied to the whole set — without blocking when the starting client
  already satisfies it. Found by the weekly CI run on 13 Sep; consortium runs were shielded
  only because `configure_min_clients` is set to the site count at submission.
- **CI deploy test on the runners (#580)** — the workflow now bakes `min_clients` into the
  test kits (default 2) and the runner-local configs were brought in line with the renamed
  test sites; the release-triggered deploy test passes again for the first time since the
  runners moved in July.

### Changed

- The fork's `TestConfigurePhase` and `TestPrunedStartingClient` re-implemented the
  controller's condition inside the test and asserted on the copy; replaced by tests that
  drive the real `_configure_clients()`.

## [1.8.0] - 2026-09-13

Per-site evaluation and deploy-test release. A completed swarm run now reports what
every site measured, can return per-case predictions from sites that opt in, and
refuses to warm-start from another architecture's weights. The two-node deploy test
runs end to end on real startup kits again, and it is where most of the fixes below
were found. Every training-path change was confirmed on a real 2-node run (dl0 + dl2,
server on dl3), not by unit tests alone.

### Added

- **Per-site metrics reach the coordinator (#534; #525, #441)** — each site's validation
  metrics, including per-class support counts, are published to the server and returned
  in `cross_val_results.json`. Previously the file was `{}` although the server logged
  `Published metrics for N site(s)` (F10). Verified on real kits: both test sites present
  with per-class support.
- **Per-case predictions, opt-in per site (#556, #557; #526, #527, #528)** — a site that
  starts its client with `ODELIA_RETURN_PER_CASE=1` returns per-case class probabilities
  (no identifiers) with its metrics. Off by default; nothing changes for a site that does
  not set it. Needed for regional fine-tuning comparison (D2.5), active learning (D3.2)
  and the testing node (D3.3).
- **Warm-start provenance and a structural guard (#545, #575; #535)** — the mirrored
  global checkpoint carries a `.provenance.json` sidecar naming the model that wrote it.
  A mirror from another architecture is refused by label and, since #575, also by
  comparing parameter names, so an unlabelled mirror is caught too. A refusal now returns
  no model instead of falling through and loading the file anyway (F11).
- **DataLoader worker cap (#575; #574)** — a client never runs more loader workers than its
  training set can feed (at least four samples per worker). Removes the pin-memory
  shared-memory race on tiny sets (F12); no effect at consortium data sizes.
- **Strict swarm runs are exact-client by default (#514)** — large-model result references
  stay alive for the whole run budget, only missing deliveries are retried, repeated
  delivery of a round is idempotent, and strict mode rejects timeout-driven partial
  aggregation.
- **Active learning (D3.2): sample-selection strategies (#555) and the acquisition
  experiment (#563, corrected in #568)** — entropy and margin sampling against a random
  control over the real per-case predictions of the eight-site run. The first result was
  computed on predictions from the wrong architecture and was retracted; the analysis now
  refuses predictions whose malignant AUROC is below 0.60 (E2 guard) and computes its
  verdict instead of stating it.
- **Robust aggregation and a poisoning simulation (#566; D3.4 #529)** — norm-clipped
  aggregation measured against a scaled-update attacker. The size-weighted mean every job
  uses has breakdown point zero; the smallest site can move it arbitrarily.
- **White-hat site-inference probe (#571; MS6 #531)** — the part of the white-hat attack
  TUD can run without partner scheduling: whether the three class probabilities of a case
  reveal which hospital it came from.
- **Privacy accounting MVP (#563; T3.3 phase 2)**.
- **Frozen run history (#560, #573)** — `scripts/analysis/extract_run_history.py` and the
  committed dataset under `workspace/run_history/`. Records are attributed by the
  heartbeat's hostname, not the site directory name, so TU Dresden test machines no
  longer masquerade as hospitals.
- **Supply chain (#446; #395)** — base image pinned by digest, apt left unpinned on purpose,
  CVE scan in CI.
- **Docs** — consortium briefing rewritten for a non-technical audience (#564); deck index
  (#558); evaluation pitfalls E1–E4 (#533, #568); failure modes F11 and F12; manuscript
  evidence matrix with a mechanically enforced anonymisation rule (#569).

### Fixed

- **`finalize_training` in swarm mode now runs through a callback (#502; #480)** — the
  post-loop call could not execute because the launcher terminates the training
  subprocess at job end.
- **STAMP scheduler horizon follows the job's `num_rounds` (#520; #503)** — the client read
  `STAMP_NUM_ROUNDS` from its environment while the server ran the job's `num_rounds`;
  when they disagreed training died with `Tried to step 9 times`.
- **STAMP installs from a release tarball (#523)** — the git clone in the Dockerfile failed
  under rate limiting and looked like a permissions error.
- **The 2-node deploy test can run at all (#544)** — its project sat on the productive
  server's ports and name, so test clients reached the production server and died on
  certificates from another provisioning generation; `min_clients` and the gitignore for
  site configs fixed alongside.
- **The 2-node deploy test runs on real kits (#573)** — clients are `TEST_A_1`/`TEST_B_1`
  instead of hospital names (which polluted the live monitor and a published chart), the
  data folder is decoupled from the FL identity, stale warm-start mirrors are wiped before
  each model, staged jobs can be submitted by absolute path, and server-side artifacts are
  saved before cleanup deletes them.
- **Weekly all-models preflight (#552, #559, #572)** — builds the kits it needs first, covers
  the ResNet variants, verifies that preflight succeeded rather than started, and prints
  readable output.

### Changed

- **`jefftud/odelia:current` is re-tagged to 1.8.0 with this release.** (It was not
  re-tagged for 1.7.0, so sites have been running the 1.6.0-era image since July.)
- Dependencies: actions/checkout 7, actions/setup-python 7, trivy-action 0.36 (#548, #551,
  #549).

## [1.7.0] - 2026-07-29

Swarm evaluation release: a completed swarm run is now scientifically usable.
Training already worked; what was broken was everything needed to *judge* the
result — AUROC never reached us, the kept model was the last round rather than
the best, and the deploy test could report a green PASS while verifying nothing.
Every fix below was confirmed on a real 2-node run, not by unit tests alone.

### Fixed

- **Swarm AUROC is now retrievable (#492)** — AUROC is computed from the
  validation predictions and written to the `val_auroc` column of
  `stamp_metrics_summary.csv` (previously always blank, because the callback
  looked for metric keys STAMP does not log). `live_sync.sh` now locates a swarm
  run directory by listing `runs/<site>/` — the approach local mode already used —
  and syncs `stamp_metrics_summary.csv` / `stamp_gt_predprob_*.csv`, so the metrics
  actually reach the monitoring server instead of staying on the client node.
- **Best-model selection fires (#493)** — `IntimeModelSelector` is keyed on
  `validation_auroc`, the metric the client genuinely reports. It was previously
  `accuracy` (never logged), so selection never triggered and the **last** round's
  model was broadcast as the final model. Runs now produce `best_FL_global_model.pt`
  alongside the last-round global.
- **`finalize_training` runs in swarm mode (#480)** — it is called inside the swarm
  loop; the launcher SIGTERMs the training subprocess at job end, so the post-loop
  call never executed and best/last checkpoint consolidation was silently skipped.
- **Deploy test tests the image it built (no issue — found during 1.7.0 validation)** —
  client kits ship an `image.conf` pinning the release channel, which outranks the
  kit's built-in tag, so every client ran `:current` while the test pre-pulled the new
  image. Clients are now pinned with `--image`.
- **Deploy-test cleanup is scoped (#472)** — `stop_all` matched every
  `stamp_swarm|nvflare` container on every host, so a retry or a concurrent test
  killed a still-training run's clients (SIGKILL ~1 s after round 0, no error in any
  log). Cleanup is now scoped to the container-name suffix of the kit under test.
- **A skipped evaluation is no longer reported as PASS (#476, partial)** — a
  requested-but-unverified evaluation reports `PASSED (training only)`, and `--strict`
  makes it a failure. Running evaluation on the eval site over SSH remains open.

### Changed

- The DECADE 2-site test project uses ports **8102/8103**. The orchestrator also runs
  the long-lived ODELIA server on 8002/8003, so the test server could not bind and
  clients reached the ODELIA server instead, failing with
  `ClientConnectorCertificateError` — a port collision that looks exactly like a
  certificate problem.

## [1.5.0] - 2026-07-02

Swarm-robustness release: the fixes from the June 8-site runs that repeatedly
died at rounds 7–10. A single node's transient drop no longer aborts the whole
run, an aborted run can resume from a mirrored global, and GPU/VPN paths
self-recover. (The 1.4.x series was image-version bumps only and not tracked here.)

### Added

- **Fault-tolerant swarm controllers (#346)** — `FaultTolerantSwarmServerController`
  / `FaultTolerantSwarmClientController` + tolerant gatherer are the default in the
  challenge jobs. A client that errors is pruned and the run continues while
  `>= min_clients` remain, instead of a `FATAL_SYSTEM_ERROR` whole-run abort.
  Set `min_clients` / `min_responses_required` to (participants − allowed failures).
- **Warm-continue / auto-resume (#347)** — `WarmStartablePTFileModelPersistor`
  mirrors the aggregated global to `/scratch/mediswarm_latest_global.pt` on every
  client each round (never stranded on the crashed node) and can resume from it
  (`auto` / `fresh` / `require`). Admin flow: `prepare_odelia_job.sh --warm-start`.
- **VPN auto-recovery (#348)** — `setup_vpntunnel.sh -s` installs the
  `mediswarm-vpn` systemd service (system-stored creds, auto-reconnect) and
  `vpn_health_monitor.sh --install-timer` re-ups `tun0` within ~30 s of a drop.
- **GPU-container watchdog (#343)** — `gpu_container_watchdog.sh` restarts a
  client that has silently lost its GPU; `fix_docker_cgroupfs.sh` switches Docker
  to the cgroupfs driver so a `daemon-reload` (daily apt upgrade) can't strip the GPU.

### Changed

- **24 h swarm timeouts + wait-for-all (#345)** — outer and inner timeouts
  (`peer_read_timeout` / `learn_task_ack_timeout` / `final_result_ack_timeout` /
  `learn_task_timeout`) committed at 86400 s so a transient stall self-heals.
- **Per-round prediction export throttled (#314)** — the ~3.3× round-time cost
  is now final-round-only, the biggest per-round perf win for scaling.
- **DataLoader worker cap 8 → `min(cpu_count, 16)` (#315)** — restores loader
  concurrency on the ~16-CPU deploy nodes; per-node override via `ODELIA_NUM_WORKERS`.
- **NVFlare fork bumped to `MediSwarm-2.7.2`** — includes the CCWF config-phase
  quorum fix (`configure_min_clients`, separate from runtime fault tolerance).

### Fixed

- **CI 3DCNN simulation false-pass (#353)** — the simulation test now asserts a
  successful run instead of silently passing on an aborted one.
- **`nvflare` example pin (CVE-2026-24178)** — bumped `cifar10` requirement to
  `~=2.7.2` (Dashboard authz-bypass advisory; not on the production install path).

### Documentation

- `docs/SWARM_FAILURE_MODES.md`, `docs/TIMEOUTS.md`, and the participant/operator
  guides updated with the failure modes, timeout rationale, and host-side prep
  (cgroupfs fix, VPN service + watchdog, preflight).

## [1.3.0] - 2026-04-05

### Added

- **STAMP Classification Pipeline** — Full support for the KatherLab STAMP 2.4.0
  histopathology classification workflow in federated learning.
  - Separate `Dockerfile_STAMP` for STAMP's Python 3.11 + PyTorch 2.7.1 environment
  - `buildDockerImageAndStartupKits.sh` now accepts `-d` / `--dockerfile` flag
    to select between `Dockerfile_ODELIA` and `Dockerfile_STAMP`
  - Synthetic STAMP dataset generator for integration testing
  - STAMP integration tests: preflight check, local training, simulation mode
  - Per-round metrics CSV callback (`STAMPMetricsCallback`) for training
    monitoring with ground-truth/prediction probability output

- **FedProx Aggregation Strategy** — Alternative to FedAvg for improved
  convergence with non-IID data.
  - `FedProxCallback` Lightning callback adds proximal term
    `(mu/2) * ||w_local - w_global||^2` to gradient updates
  - Compatible with both ODELIA (`pytorch_lightning`) and STAMP (`lightning`)
  - Configurable via `FEDPROX_MU` environment variable
  - Documented comparison of FedAvg, FedProx, Scaffold, and FedOpt in
    `docs/AGGREGATION_STRATEGIES.md`

- **CI/CD for STAMP** — Expanded test infrastructure covering both pipelines.
  - Unit tests for `stamp_training.py`, `stamp_model_wrapper.py`, and
    `fedprox_callback.py`
  - STAMP integration tests in `pr-test.yaml` (Docker build + preflight +
    local training + simulation)
  - `unit-tests.yaml` switched from `pytorch-lightning` to unified `lightning`
    package for cross-pipeline compatibility

- **Duke Benchmark Pipeline** — Automated end-to-end benchmarking on the Duke
  Breast MRI dataset.
  - `scripts/evaluation/run_duke_benchmark.sh` orchestrates build, deploy,
    swarm training, result collection, and local model comparison
  - `deploy_and_test.sh` now reads `SITES` and `SERVER_NAME` from
    `deploy_sites.conf` instead of hardcoding them
  - `deploy_sites.conf.example` with dl0/dl2/dl3 templates
  - `docs/DUKE_BENCHMARK_RESULTS.md` results template

- **Architecture Documentation** — Expanded README with Mermaid diagrams.
  - System architecture diagram showing site-to-server topology
  - Training pipeline sequence diagram
  - Supported pipelines comparison table (ODELIA 3D CNN + STAMP)
  - Project structure overview

### Changed

- `deploy_and_test.sh` container matching broadened to include `stamp` and
  `nvflare` alongside `odelia`
- CI `pr-test.yaml` timeout increased from 45 to 60 minutes
- CI cleanup step now kills `stamp` and `nvflare` containers

### Documentation

- `docs/DIFFERENTIAL_PRIVACY.md` — Gap analysis of current `PercentilePrivacy`
  vs formal (epsilon, delta)-DP with Opacus/DP-SGD roadmap
- `docs/DIFFERENTIAL_PRIVACY_DECISION.md` — Architecture decision record
- `docs/AGGREGATION_STRATEGIES.md` — Comparison matrix for federated
  aggregation algorithms
- `docs/MEDISWARM_COMPATIBILITY_GUIDE.md` — Guide for making training code
  MediSwarm-compatible (from v1.2.0)

## [1.2.0] - 2025-02-15

### Added

- STAMP classification job integration (`application/jobs/STAMP_classification/`)
- Docker build optimization with layer reordering
- NVFlare configuration tuning for swarm topology
- Data-size-weighted epoch computation replacing hardcoded per-site values
- Prediction workflow with ensemble evaluation (`scripts/evaluation/predict.py`)
- Best model checkpointing alongside last-epoch checkpoints

## [1.1.0] - 2024-10-01

### Added

- Challenge model integration (teams 1-5)
- Model benchmarking suite (`scripts/evaluation/benchmark_models.py`)
- Automated deploy and test workflow (`deploy_and_test.sh`)
- AUROC plotting from class probability CSVs

## [1.0.0] - 2024-06-01

### Added

- Initial release of MediSwarm
- ODELIA 3D CNN pipeline for breast MRI classification
- NVFlare 2.7.2 swarm learning with peer-to-peer topology
- Docker-based deployment with startup kit provisioning
- Support for multiple model architectures (ResNet, MST, Swin3D)
