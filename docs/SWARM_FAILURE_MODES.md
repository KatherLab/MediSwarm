# ODELIA Swarm — Failure Modes & Operator Runbook

A catalogue of the failure modes seen in real multi-site ODELIA swarm runs, how to
**detect** each (ideally before a run, via the pre-flight checks), how to **fix** it,
and how to **prevent** it. Plus an operator diagnostic playbook.

Most of these are now caught automatically by the pre-run checks in the startup-kit
`docker.sh` (`--dummy_training` / `--preflight_check` / `--start_client`); see
[`docker_config/master_template.yml`](../docker_config/master_template.yml) (`_preflight_host_checks`).

## Quick reference

| ID | Symptom | Root cause | Fix |
|----|---------|-----------|-----|
| F1 | Run aborts: `client X didn't report status for N seconds` | Slow site silent during its long round > `max_status_report_interval` | 24 h timeouts (committed in the job configs) |
| F2 | `NVML: Unknown Error` in container; GPU "vanishes" mid-run | Daily `daemon-reload` strips GPU on cgroup v2 + **systemd** Docker driver | `scripts/client_node_setup/fix_docker_cgroupfs.sh` (→ cgroupfs) |
| F3 | Client "healthy" but never registers after a restart | Stale `daemon_pid.fl` lock makes `start.sh` refuse to launch | Delete `daemon_pid.fl` in the kit root, relaunch |
| F4 | Instant crash: `OSError: Read-only file system` | Preprocessing cache under the read-only `/data` mount | Point `ODELIA_PREPROCESS_CACHE_DIR` under `/scratch` |
| F5 | Run aborts: `MODEL_UNRECOGNIZED` from a slow site | Swarm advanced a round without the slow site; its late model rejected | Wait-for-all (`min_responses_required = #clients`) |
| F6 | Run aborts after a node goes `deemed disconnected` | VPN tunnel drop for that site | Stabilise the VPN (keepalive / network); wait-for-all bounds it by `learn_task_timeout` |
| F7 | `DataLoader worker killed by signal: Bus error … shared memory` | `/dev/shm` too small for the dataloader workers | `--ipc=host` (already set for swarm clients) / `--shm-size` |
| F8 | Run trains on a **subset**: `clients [...] did not configure within timeout but min_clients=N allows proceeding` | Controller stops waiting once `configure_min_clients` answer; slower sites lose the key exchange | Set `configure_min_clients` **= number of participating sites** |
| F9 | Site never appears in `check_status server`, container reports `(healthy)` for weeks | Startup kit older than the server's provisioning generation → `ClientConnectorCertificateError` | Re-issue the current startup kit to that site |
| F10 | `cross_val_results.json` is `{}` although the server logged `Published metrics for N site(s)` | Two components act on the same `END_RUN`; `ValidationJsonGenerator` writes the file before the later-listed collector publishes into it | Publish on `ABOUT_TO_END_RUN`, which is fired strictly earlier (already fixed in `per_site_metrics.py`) |
| F11 | Aggregator fails with `None of the N incoming model parameter(s) matched the local model's M`; a client logged `missing keys` when loading the global | An **unlabelled** warm-start mirror from another architecture was auto-loaded (`warm_start_mode=auto`, no provenance sidecar) | Guard now intersects parameter names and refuses on zero overlap (#575); deploy test wipes mirrors first (#573) |
| F12 | `Pin memory thread exited unexpectedly` / `unable to open shared memory object </torch_…>` at an epoch end — **not** F7 | `file_system` sharing-strategy cleanup race, aggravated by many DataLoader workers on a tiny training set | `cap_loader_workers` (#575, #574): ≥4 samples per worker; never binds on a real site |
| F16 | Old job reported `running`, new kit's heartbeat stale or `sync_status: error` after a kit upgrade | The old kit's live_sync daemon outlives its client | 1.9.0 kits end it with the client; `--migrate_from`; or `pkill -f "<old kit>/startup/live_sync.sh"` |
| F17 | `already registered. Re-login` every few seconds; site flaps in and out | Two clients of one site (old and new kit) | One client per site: `./docker.sh --migrate_from <old kit> --yes --start` |
| F18 | Host `nvidia-smi`: `Driver/library version mismatch`; new containers see no GPU | Unattended NVIDIA update, old kernel module still loaded | Reboot between runs, then `apt-mark hold` the driver packages |
| F19 | `docker: Error response from daemon: Conflict. The container name "/odelia_swarm_client_<SITE>_<id>" is already in use` from `--preflight_check`, `--local_training`, `--external_validation` or `--run_script` | One-off modes start their container under the client's name; the client is running | Add `--container_name odelia_preflight` (any unused name) to the command; the client keeps running |
| F20 | Monitor gets nothing from a site although `ssh ... 'echo ok'` works; daemon log: `rsync: --mkpath: unknown option` | The host's rsync is older than 3.2.3 and has no `--mkpath`, so every upload failed | `live_sync_version` 5 (next ODELIA and DECADE kits) uploads without it |

---

## F1 — Slow-node status timeout
- **Symptom (server log):** `Aborting current RUN due to FATAL_SYSTEM_ERROR received: client UKA_1 didn't report status for 7200 seconds`.
- **Root cause:** The largest-data site (UKA ≈ 9× the others) trains a single round for hours and reports no status in between. The `SwarmServerController.max_status_report_interval` declares it dead and aborts the job.
- **Detection:** per-round wall-clock far exceeds the status interval; site finishes `start_learn_task` then goes silent.
- **Fix:** the challenge/MST job configs now use **24 h** for `max_status_report_interval`, `progress_timeout`, and `learn_task_timeout`. These ship with the submitted job (byoc) — **no startup-kit rebuild needed**; the change takes effect on the next job submission.
- **Prevention:** keep timeouts well above the slowest site's per-round time; see [`docs/TIMEOUTS.md`](TIMEOUTS.md).

## F2 — GPU "NVML: Unknown Error" mid-run (the GPU vanishes)
- **Symptom:** in-container `nvidia-smi` returns `Failed to initialize NVML: Unknown Error` while the **host** GPU is fine; training crashes with `This example does not work without GPU`. Recurs roughly daily.
- **Root cause:** the host's daily `apt-daily-upgrade` runs `systemctl daemon-reload`, which on **cgroup v2 + Docker's `systemd` cgroup driver** re-applies device cgroup rules and strips the GPU from *already-running* containers.
- **Detection:** the pre-run check warns when the Docker cgroup driver is `systemd`; `docker exec <client> nvidia-smi -L` fails while host `nvidia-smi` works.
- **Fix (host-level, durable):** run **`scripts/client_node_setup/fix_docker_cgroupfs.sh`** (as root) — switches Docker to the `cgroupfs` driver and validates that a `daemon-reload` no longer drops the GPU. Then recreate the client (see F3). The change persists across reboots.
- **Prevention:** use the `cgroupfs` driver on all client hosts; the pre-run check flags `systemd`.
- **Fallback (host stuck on `systemd`):** install `scripts/client_node_setup/gpu_container_watchdog.sh install` — a 2-min systemd timer that `docker restart`s a GPU-less (`unhealthy`) client **only when no GPU job is running**, so an idle container auto-recovers without disrupting an active training (#343).

## F3 — Stale `daemon_pid.fl` blocks client restart
- **Symptom:** after `docker rm -f` of a client, the new container is `Up … (healthy)` (the healthcheck only runs `nvidia-smi`) but the site never registers; `nohup.out` shows `There seems to be one instance, pid=N, running … remove daemon_pid.fl`.
- **Root cause:** an unclean stop leaves a `daemon_pid.fl` lock in the kit root; `start.sh` refuses to launch a "second" instance.
- **Detection:** the pre-run check (for `--start_client`) detects the lock and removes it when no client container is running.
- **Fix:** delete `daemon_pid.fl` in the kit root, then relaunch `./docker.sh --start_client`.
- **Prevention:** always clear the lock when recreating a client; the pre-run check now does this automatically.

**F3b — a host reboot mid-run triggers this silently, and the run then hangs for a full day.**
Observed 2026-09-04 on UKA during job `24cdf247`: the node rebooted (`uptime` showed 1:16 while the
run had started two hours earlier), Docker auto-restarted the client at boot, `start.sh` hit a
`daemon_pid.fl` dated **five weeks earlier** and refused to launch. The container then sat as
`Up (healthy)` running only `/bin/bash` -- no FL client, no training process, GPU at 0 %.

Server-side the consequence is worse than the site outage: the swarm logs
`Client UKA_1 is deemed disconnected!`, the remaining peers wait on a gather that can never
complete, and with `progress_timeout = 86400` the job stays `RUNNING` for **24 hours** before
anything fails. The server log simply stops advancing.

- **Detection:** `uptime` on the node; GPU utilisation 0 % with the job still `RUNNING`;
  `docker exec <client> ps -eo pid,args` showing no `python3 -m nvflare...`; server `log.txt`
  mtime frozen while job status is still `RUNNING`.
- **Recovery:** remove `daemon_pid.fl` **and** `pid.fl` from the kit root, relaunch the client
  (`docker exec -d <client> /bin/bash -c 'cd /startupkit/startup && nohup ./start.sh >> ../nohup.out 2>&1'`
  restarts it inside the existing container without recreating it), confirm
  `Successfully registered client:<SITE>`, then abort the wedged job.
- **Aborting:** `abort_job <job_id>` needs a `y` confirmation -- an automated session that does not
  send it will appear to hang on the abort itself. Only if the abort genuinely will not take should
  you kill that job's `runner_process` in the server container (`ps -eo pid,args | grep runner_process`,
  match the job id, `kill -TERM`); the job then lands as `FINISHED:EXECUTION_EXCEPTION`. This stops
  one job, not the server.
- **Worth knowing:** the warm-start mirror is only rewritten when a round completes, so a run killed
  mid-round leaves the previous global intact. Verified here: the `87c5bbee` mirror was still
  byte-identical afterwards. See #535 for the mirror's lack of provenance guarding.

## F4 — Read-only preprocessing-cache path
- **Symptom:** instant crash `OSError: [Errno 30] Read-only file system: '/data/.../odelia_preprocess_cache'`.
- **Root cause:** `ODELIA_PREPROCESS_CACHE_DIR` was set under `/data`, which is mounted **read-only** in the container.
- **Detection:** the pre-run check fails if `ODELIA_PREPROCESS_CACHE_DIR` is under `/data`.
- **Fix:** set it to a container path under `/scratch`, e.g. `ODELIA_PREPROCESS_CACHE_DIR=/scratch/odelia_preprocess_cache`.
- **Prevention:** always keep the cache under `/scratch` (writable); never under `/data`.

## F5 — Slow-node desync (`MODEL_UNRECOGNIZED`)
- **Symptom:** with `min_responses_required = 2`, fast sites finish round *r* and the swarm advances to *r+1*; when the slow site finally submits its round-*r* model, the aggregator rejects it: `cwf.error: MODEL_UNRECOGNIZED`, then the run aborts.
- **Root cause:** the swarm did not wait for the slow site, so its contribution became stale.
- **Fix:** **wait-for-all** — set `min_responses_required` to the number of participating clients, so a round cannot advance until every site (including the slowest) submits.
- **Tradeoff:** wait-for-all is robust against desync but **fragile to drops** — if any client drops mid-round, the round stalls until `learn_task_timeout`. Set `min_responses_required` to the actual participating-client count for the run.

## F6 — VPN tunnel drop ("deemed disconnected")
- **Symptom (server log):** `received dead job report for client X` → `Client X is deemed disconnected!`; the site's heartbeats stop, then re-appear later. With wait-for-all, the round stalls until the site returns or `learn_task_timeout` fires.
- **Root cause:** the site's VPN tunnel drops (observed: a ~2.5 h GoodAccess outage for the Aachen node). Host stays up; only the VPN path to the server is down.
- **Detection:** site shows `cannot send to 'server': target_unreachable` continuously; the pre-run check warns if the server `host:port` is not reachable at start.
- **Fix / prevention:** stabilise the VPN (keepalive / dead-peer-detection / dedicated gateway; raise with the VPN provider). The 24 h timeouts give a long window for a brief drop to self-heal before the run aborts.
- **Recovery:** if any abort mode (F1/F5/F6) does fire, the run can be resumed without losing progress — each client mirrors the latest global to `/scratch/mediswarm_latest_global.pt` every round. See [Recover an aborted run](../assets/readme/README.operator.md#recover-an-aborted-run).

## F7 — Shared-memory (`/dev/shm`) bus error
- **Symptom:** `ERROR: Unexpected bus error … insufficient shared memory (shm)` / `DataLoader worker … killed by signal: Bus error`.
- **Root cause:** the container's default 64 MB `/dev/shm` is too small for multi-worker 3D dataloaders.
- **Fix:** swarm clients run with `--ipc=host` (shares the host `/dev/shm`); ad-hoc containers can use `--shm-size=16g`.
- **Prevention:** keep `--ipc=host` on swarm clients (already in `master_template.yml`).

---

## F8 — Silent client dropout during configuration (the run trains on a subset)
- **Symptom (server job log):** `client configuration took 5.8 seconds` followed by
  `clients ['RUMC_1', 'UKA_1'] did not configure within timeout but min_clients=5 allows proceeding; they remain as participants and may rejoin in a later round`.
  The run then proceeds happily with the remaining sites and **reports success** — the missing sites contribute nothing.
- **Symptom (dropped site's `startup/nohup.out`):**
  ```
  CoreCell WARNING ... CH=credential_manager TP=key_exchange ... no connection to child <SITE>.<job_id>
  CoreCell ERROR   ... CH=credential_manager TP=key_exchange ... cannot forward req: no path
  ```
  then ~15 min later `PipeHandler: peer gone: no heartbeat for 900.0s`, `No best checkpoint found.`,
  `No last checkpoint found.` — the training subprocess started, idled, and exited having trained nothing.
- **Root cause:** the controller waits only until **`configure_min_clients`** sites have answered `swarm_config`, then advances. A site whose job cell takes a second or two longer to come up (worker process launched, cell not yet registered) receives the p2p `key_exchange` before its child cell exists — `no path` — and is left behind. It is a **race, not a site fault**: the affected sites are healthy, correctly provisioned, and their data loads.
- **Detection:** in the job log, count `successfully configured client` lines — it must equal the number of participating sites. `check_status server` showing all sites *registered* is **not** sufficient: registered ≠ configured ≠ training.
- **Fix:** submit the job with `configure_min_clients` (and `min_clients`) equal to the participating-site count:
  ```bash
  ./prepare_odelia_job.sh --job ODELIA_ternary_classification --warm-start fresh \
      --num-rounds N --min-clients 7 --configure-min-clients 7
  ```
  Job configs ship with the submitted job (byoc) — **no startup-kit rebuild needed**.
- **Prevention:** for any **benchmark** run, `configure_min_clients` must equal the number of sites, because a consortium benchmark requires every site to contribute. The default (`min_clients = 5`) exists for resilience during casual runs, but it will silently drop the **slowest** sites — which on a real consortium tend to be the **largest** ones, i.e. exactly the data you least want to lose.
- **Observed 2026-07-31:** a 7-site run dropped `RUMC_1` and `UKA_1` at 5.8 s with `min_clients=5`; re-submitting the identical job with `--min-clients 7 --configure-min-clients 7` configured all seven. Neither site needed any change.

## F9 — Stale startup kit: client "healthy" but never registers
- **Symptom:** the site is absent from `check_status server` while `docker ps` shows its client `Up N weeks (healthy)`. The site believes it is connected.
- **Symptom (client `startup/nohup.out`), repeating every ~10 s:**
  ```
  conn_manager ERROR - Connector [CH0000x ACTIVE http://<server>:8002] failed with exception ClientConnectorCertificateError
  CoreCell WARNING - ... no connection to server
  ```
- **Root cause:** the site is running a startup kit from an **older provisioning generation** than the server. VPN and routing are fine — the TLS handshake is rejected because the kit's certificates were issued by a superseded root.
- **Detection:** compare the client container-name suffix / image tag against the current kit
  (`docker ps --filter name=odelia_swarm_client`), and grep the site's `nohup.out` for `CertificateError`.
  Docker's `(healthy)` only means the process is alive — it says nothing about FL registration.
- **Fix:** issue the current startup kit, extract it into a **fresh empty directory** (do not overwrite an old kit — sites accumulate several), then:
  ```bash
  docker rm -f <old_client_container>
  rm -f <new_kit>/daemon_pid.fl <new_kit>/pid.fl      # see F3
  cd <new_kit>/startup && ./docker.sh --data_dir $DATADIR --scratch_dir $SCRATCHDIR --GPU device=0 --start_client
  ```
  Success looks like `Successfully registered client:<SITE> for project ...` / `Connected to server`.
- **Prevention:** after every kit roll-out, verify the expected site count in `check_status server` rather than assuming; a silently-stale site can persist for weeks.
- **Observed 2026-07-31:** one site had been looping on `ClientConnectorCertificateError` for **three weeks** on a v1.5.0 kit while reporting `(healthy)`; installing the current kit registered it immediately.

## F10 — Empty `cross_val_results.json` from event ordering

- **Symptom:** every peer-to-peer run leaves `cross_site_val/cross_val_results.json` as `{}` — on a
  two-day 20-round run and on a 52-second smoke run alike — so per-site figures have to be collected
  by logging into each hospital by hand.
- **What makes it deceptive:** the server log says the metrics arrived.
  ```
  PerSiteMetricCollector - INFO - Published metrics for 8 site(s):
      CAM_1, MHA_1, RSH_1, RUMC_1, UKA_1, UMCU_1, USZ_1, VHIO_1
  ```
  Every hop works — `ClientLogger` → `MLflowWriter` → metric `CellPipe` → `MetricRelay` →
  `fed.analytix_log_stats` → `ClientFedEventRunner` → `ServerFedEventRunner` → the collector.
  Nothing is missing and nothing errors.
- **Root cause:** ordering *within a single event*. `ValidationJsonGenerator` dumps the JSON in its
  own `END_RUN` handler; `AnalyticsReceiver.finalize` also runs on `END_RUN`; and
  `fire_event_to_components` invokes components in the order they are listed in
  `config_fed_server.conf`. With `json_generator` listed first — as it is in all seven job configs —
  the file is written and only then does the collector publish into the generator's in-memory dict.
- **Why it reads as a missing metric:** `ServerRunner` logs `END_RUN fired` *after* the dispatch
  returns, so the publish line appears ~2 s *before* it in the log. The two look sequential when
  they are in fact the same event.
- **Fix:** publish on `EventType.ABOUT_TO_END_RUN`, which is fired strictly before `END_RUN`, so the
  result does not depend on how a job config happens to be ordered. `END_RUN` remains a fallback;
  `finalize` is idempotent.
- **Prevention:** when two components react to the same event and one consumes what the other
  produces, do not rely on config order — separate them onto different events. And note that CI was
  green throughout: `pytest.importorskip("nvflare")` skipped the collector's tests entirely because
  the workflow never installed NVFlare (cf. #416/#423). A skipped test file is not a passing one.
- **Observed 2026-09-04:** job `7c6e72c6` reported all eight sites and still wrote `{}`.
- **Where the file is after a run:** for a *completed* job the server keeps nothing under
  `<server kit>/<job_id>/` — NVFlare packs the server workspace into its job store
  (`/tmp/nvflare/jobs-storage/<job_id>/workspace`, a zip **inside the server container**) and
  deletes the run dir. Retrieve it with `download_job <job_id>` from the admin console; it lands in
  the admin kit's `transfer/<job_id>/workspace/cross_site_val/`. Only an *aborted* run leaves a run
  dir behind — which is how the deploy test read the file on 12 Sep and found nothing after the
  clean 20-round run on 13 Sep (harness fixed to read the store).

## F11 — A wrong-architecture warm-start mirror that nobody labelled

- **Symptom (aggregating client, `startup/nohup.out`):**
  ```
  FaultTolerantSwarmClientController - ERROR - exception ending gatherer:
  ValueError: None of the 187 incoming model parameter(s) matched the local model's 450 parameter(s).
  ```
  Earlier on the same client: `WarmStart: /scratch/mediswarm_latest_global.pt carries no provenance; cannot confirm it was produced by 'MST'. … Proceeding.` and then
  `FLCallback - WARNING - There were missing keys when loading the global state_dict`.
- **Root cause:** every ODELIA job mirrors its latest global to one path, `/scratch/mediswarm_latest_global.pt`, and `warm_start_mode = "auto"` loads whatever is there. The #545 guard refused a mirror whose *sidecar* named another model, but a mirror **without** a sidecar — every one written before provenance existed, and anything copied by hand — was accepted with a warning. On 2026-09-11 a 722 MB 1DivideAndConquer mirror left by a failed run warm-started an MST client. The two key sets were disjoint from the first byte.
- **Detection:** the `carries no provenance` warning followed by `missing keys` on load is the tell. `checkpoint_keys()` in `warm_continue.py` lists a mirror's parameter names (and the model its own `train_conf` records) without loading it.
- **Fix:** #575 — the guard intersects the checkpoint's parameter names with the model's whether or not a sidecar exists; an empty intersection is refused with `WARM_START_MODEL_MISMATCH`, and a refusal now returns `None` from `load_model` instead of loading anyway. The deploy test wipes mirrors before each model (#573, `clear_stale_mirrors`; `DEPLOY_TEST_KEEP_MIRROR=1` to opt out).
- **Prevention:** never leave a mirror beside a run that did not write it. This is E2 (`docs/EVALUATION_PITFALLS.md`) arriving through the training path instead of the evaluation path — same lesson: the file's contents, not its name or location, say what model it is.

## F12 — Pin-memory thread dies at an epoch boundary (reads as F7; is not)

- **Symptom (client `startup/nohup.out`):**
  ```
  Epoch 8: 100%|██████████| 38/38 … Exception in thread Thread-10 (_pin_memory_loop):
  RuntimeError: unable to open shared memory object </torch_310_3681426278_102> in read-write mode: No such file or directory (2)
  threedcnn_ptl - ERROR - Error in main function: Pin memory thread exited unexpectedly
  ```
  No OOM in the kernel log; `/dev/shm` large; `--shm-size=16g --ipc=host` set. That rules out F7.
- **Root cause:** the `file_system` sharing strategy (chosen in `8ac8f85` to stop file-descriptor exhaustion — do not switch it back) hands tensors between DataLoader workers and the pin-memory thread by shm *filename*, and the segment can be cleaned before the reader opens it. Sixteen workers on a 38-volume set is close to the worst case: with batch size 1 the whole epoch is in shm at once.
- **Fix:** `cap_loader_workers` (#575, #574) — each worker gets at least four samples per epoch, so 16 → 9 on 38 volumes; on a real site the cap never binds. The fault-tolerant controller retries the round, but on a two-client test with `min_clients=2` a retry is a whole round.
- **Observed 2026-09-11:** `TEST_A_1` (dl0), 77 s into round 0; trained normally on the retry.

## F13 — Tolerant mode kept waiting for a site the server had already written off

- **Symptom (aggregating client's log, tolerant job profile only):** after one site is stopped, every later round ends with `gatherer for round N exit after 3600 seconds since received minimum responses` and the next scatter still lists the dead site: `broadcasting learn task of round N+1 to [..., 'TEST_D_1']` → `no connection to TEST_D_1 … cannot forward req: no path`. Six minutes of training, sixty minutes of waiting, per round. A second shape: `clients ['X'] had not configured when the quorum … was reached … proceeding without them`, then an hour later `Aborting current RUN due to FATAL_SYSTEM_ERROR received: failed to start workflow swarm_controller on client <starting client>` — the starting client's scatter was retrying delivery to X for `learn_task_ack_timeout` (a day) and never returned from the start task.
- **Root cause:** pruning happened on the server only. The clients' trainer, aggregator-candidate and result-recipient lists are fixed at configure time, so a site the server had deemed disconnected (or that never configured because its worker died at launch — F14) stayed in every round's roster (#595).
- **Fix:** the server announces every prune on the aux topic `swarm_ft.prune.<workflow>`; the surviving clients drop the site from all three lists and from a gatherer that is still waiting on it. Unconfigured sites are pruned before the start task goes out. A pruned site does not rejoin. Strict profiles (quorum = site count, the consortium benchmarks) are untouched: there a disconnected site keeps training locally and submits when its tunnel returns, and the strict gatherer waits for it.
- **Third shape, the dead site was the round's aggregator:** the survivors' logs fill with `got unexpected RC TIMEOUT for submission request from TEST_D_1` once a minute, forever. The aggregator is fixed in the learn task, so a list update alone cannot help. On the prune notice the survivors elect the first remaining aggregator candidate (the same choice everywhere), the elected client sets up the round's gatherer from the learn task it holds, pending permission requests and result sends are redirected to it, and a result the dead aggregator had already accepted is submitted again.
- **Fourth shape, at the very end:** the swarm completes, the server logs `Workflow … finished on all clients`, then addresses the end-of-workflow request to every original participant and waits `end_workflow_timeout` (100 h in this fork) for the pruned one. Pruning now also removes the client from the participant list the request is sent to.
- **Observed 2026-09-14/15:** four clients on dl3, one stopped in round 2; runs `mvp4_local_260914_1429` (trainer) and `mvp4_prune_260915_0817` (aggregator, by the random draw). Acceptance tests for the fix: the same injection with the stopped site forced to be the aggregator, and again as a plain trainer; six rounds complete with the three survivors in both.
- **Acceptance runs (fix on branch, 16 and 17 Sep):** `mvp4_aggrdie4_260916_0929` (the stopped site was the round's aggregator; take-over at 10:11, six rounds on three sites) and `mvp4_traindie2_260917_1251` (the stopped site was a trainer; pruned at 13:33, one minute after the server removed it, round-2 aggregation finished one second later, six rounds on three sites, workflow closed three seconds after the last result). Both passed the deploy-test harness.

## F14 — Client worker dies at job launch: `OMP: Error #15`

- **Symptom (client `startup/nohup.out`):**
  ```
  worker_process - INFO - Worker_process started.
  OMP: Error #15: Initializing libomp.so, but found unknown library already initialized.
  JobExecutor - INFO - run (…): child worker process finished with RC 1
  ```
  `log_error.txt` is empty. The coordinator sees a site that never configured; in a strict run the configure phase times out after 30 min and the run fails; in a tolerant run see F13.
- **Root cause:** three OpenMP runtimes in the image — numpy (conda/MKL) loads LLVM `libomp`, torch loads GNU `libgomp`, scikit-learn bundles its own `libgomp`. LLVM's aborts the process when another runtime initialised first; which one wins is a race, so it is intermittent (2 of 12 launches on dl3; once at CAM_1 on 2026-04-08).
- **Fix:** `KMP_DUPLICATE_LIB_OK=TRUE` in the image (#596, #597) turns the abort into a warning. The deploy-test harness now prints `WORKER DIED: …` for a client whose worker exited. Proper fix: one runtime (numpy without MKL).

## F15 — Upload host refuses every SSH login: logind session cap

- **Symptom (upload host, cosmos):** new SSH logins get no session (`XDG_RUNTIME_DIR` unset, VS Code Remote-SSH connects and drops); `loginctl list-sessions` is near 8192; the site uploads keep arriving right up to the cap. Seen 16 Sep 2026.
- **Root cause:** two things stacked. The live-sync daemon in every kit made every upload a separate SSH login (three to five per 30 s per kit, about two per second in total, 1,183 in ten minutes measured), and logind on the host leaked sessions in `closing` state, so the churn filled the cap.
- **Fix:** `kit_live_sync/live_sync.sh` multiplexes one connection per kit (#602); duplicate clients and leftover kits at a site multiply the load, so keep one kit per site. Host side: restart `systemd-logind` to recover; an alert on the session count is worth having.
- **Detection:** `journalctl -u ssh --since -10min | grep -c 'Accepted publickey for mediswarm-upload'` should be about the number of kits once they run the multiplexing daemon, not a thousand.

## F16 — An old kit's live_sync daemon outlives its client

- **Symptom (monitor):** after a site installed a new kit, its heartbeat shows `sync_status: error`, a job from weeks ago keeps reporting `running`, or the new kit's heartbeat never updates. Seen at CAM and UMCU on 24 Sep 2026 (#614).
- **Root cause:** live_sync is a host process started by `docker.sh --start_client`; stopping or replacing the client container left it running. The old daemon kept uploading for the same site, cleared the new kit's `_active` marker every cycle, or held the shared pid file so the new kit never started its own daemon.
- **Fix (1.9.0 kits):** the daemon ends about 10 minutes after its kit's client container stopped; `--start_client` stops the swarm daemons of other kits of the same site; `--migrate_from` stops the old kit's client and daemon in one step. On older kits: `pkill -f "<old kit folder>/startup/live_sync.sh"`.
- **Detection:** `./docker.sh --status` lists daemons and containers of older kits of the site. On the coordinator, `scripts/admin/fleet_status.py` reports the site as `OLD KIT` with "kit X still uploads for this site" while a second kit's daemon sends fresh heartbeats.

## F17 — Two clients of one site push each other out

- **Symptom:** the coordinator logs `already registered. Re-login` for a site every few seconds; the site drops in and out of `check_status`; a run aborts with `deemed disconnected` although the node is up.
- **Root cause:** two client containers of the same site run at once with the same identity, usually the old and the new kit after an upgrade, or a second `--start_client` after deleting the lock files of a running client.
- **Fix:** keep one client per site. 1.9.0's `--start_client` refuses while another kit's client of the site runs and never deletes lock files on the host; use `./docker.sh --migrate_from <old kit> --yes --start`.

## F18 — New containers lose the GPU after an unattended NVIDIA driver update

- **Symptom:** `nvidia-smi` on the host prints `Failed to initialize NVML: Driver/library version mismatch`; a newly started client or preflight sees no GPU, while a container started before the update still trains. Seen at UKA on 10 Oct 2026.
- **Root cause:** unattended upgrades installed a newer NVIDIA user-space library while the old kernel module stays loaded until the next reboot.
- **Fix:** reboot the host between runs, then hold the driver packages so it cannot recur in the middle of a run: `sudo apt-mark hold $(dpkg-query -W -f='${Package}\n' 'nvidia-*' 'libnvidia-*' | grep -v container)`. 1.9.0's docker.sh refuses to start a client on this host state and says so.

## F19 — A one-off mode collides with the running client's container name

- **Symptom:** `./docker.sh ... --preflight_check` (also `--local_training`, `--external_validation`, `--run_script`, `--dummy_training`) stops at once with `docker: Error response from daemon: Conflict. The container name "/odelia_swarm_client_<SITE>_<id>" is already in use`. Found on 16 Oct 2026 while verifying 1.9.3 with real kits.
- **Root cause:** docker.sh gives every mode the client's container name (`--name=$CONTAINER_NAME` in the common docker options). Since 1.9.x the client keeps running between runs, so any one-off mode started next to it collides.
- **Fix:** add `--container_name odelia_preflight` (any unused name) to the command; the one-off container then runs beside the client, sharing the GPU. A later kit should give one-off modes their own name automatically.

## F20 — Uploads fail on a host whose rsync predates `--mkpath`

- **Symptom:** the monitor shows no heartbeat, logs or metrics from a site, although the site's `ssh ... 'echo ok'` works and its daemon runs. `startup/.mediswarm_sync/live_sync_daemon.log` shows `rsync failed (exit 1)` after `rsync: --mkpath: unknown option` / `rsync error: syntax or usage error (code 1) at main.c(1601) [client=3.1.3]`; `./docker.sh --status` shows it as "the last upload failed". Seen at one DECADE site in November 2026 (rsync 3.1.3). Training is not affected.
- **Root cause:** live_sync passed `--mkpath` to every upload; rsync knows that option only since 3.2.3. The `echo ok` check and the `mkdir -p` of the job folder go through ssh alone, so the site looked connected.
- **Fix:** `live_sync_version` 5 checks `rsync --help` once and passes `--mkpath` only where it exists. Without it the daemon creates the destination's folder first with the `mkdir -p '<dir>'` the upload guard already allows (at most once per folder and cycle). Sites get it with their next kit; an older kit's daemon stays blind on such a host.
- **Detection:** `rsync --version | head -1` on the site host. A version 5 daemon logs `no --mkpath (rsync before 3.2.3), live_sync creates the upload folders with mkdir -p` when it starts.

## F21 — After a reboot a node runs its old container: per-case stays off and uploads stop

- **Symptom:** a site added `MEDISWARM_DOCKER_OPTIONS="--env ODELIA_RETURN_PER_CASE=1"` to `startup/image.conf`
  and later rebooted, yet no per-case files come back from it; its heartbeat and logs stopped reaching the
  monitor at the reboot, while the coordinator shows the client connected again with a new token. Seen at one
  site in November 2026.
- **Root cause:** Docker restarts the existing client container after a reboot (`--restart=unless-stopped`),
  with the environment it was created with; `image.conf` is read only when `docker.sh` creates a container.
  live_sync is a host process and is not restarted by Docker.
- **Fix:** between runs, `docker stop` and `docker rm` the client container, then the usual `--start_client`
  (handbook section 3); a `--start_client` next to a running client only starts the upload again.
- **Detection:** `docker inspect odelia_swarm_client_<SITE>_<id> | grep RETURN_PER_CASE`; on the coordinator,
  per-case files missing for the site in `cross_site_val/per_case_predictions/` of a job built with
  `--per-case site`.

## F22 — A crop folder without its image file stops a node in Run C

- **Symptom:** in a `CONFIG=unilateral_BD` job one site fails at the data hash with
  `[Errno 2] No such file or directory: '/data/<SITE>/data_unilateral_BD/<UID>/Sub_1.nii.gz'`; with every site
  mandatory the coordinator aborts the run some minutes later (`only N would remain`). Seen in a 1-round test on
  30 Nov 2026 (after 17 minutes).
- **Root cause:** a labelled crop folder exists without `Sub_1.nii.gz` (a crop still being written, or a failed
  one). Missing folders are skipped quietly, but an existing folder is loaded. The format check samples only 20
  folders and can miss it.
- **Fix:** the count check's `exam folders without Sub_1.nii.gz` must be 0 before Run C; move such folders out
  of `data_unilateral_BD/`. See [CROP_FOLDER_SELECTION.md](CROP_FOLDER_SELECTION.md).

## Operator diagnostic playbook

**Drive the live server** via the admin startup kit (run `./fl_admin.sh` in the odelia image with `--net=host`, username line first):
- `check_status server` — registered clients + last-connect times (a frozen last-connect = a stale/dead client).
- `check_status client` — per-client job state (`No Reply` = client registered but not responding).
- `list_jobs [<job_id>]` — job history/status.
- `abort_job <job_id>` (needs a `y` confirmation) — stop a hung/failed run.
- `submit_job <path>` — paths can be in-image (`/MediSwarm/application/jobs/<job>`) or mounted.

**Live job log** (server side): `/<server-kit>/<job_id>/log.txt` inside the server container — round events (`start_learn_task` / `finished_learn_task` / `better_aggregation`).

**Post-mortem of a FINISHED job:** the run workspace is moved to the job store at
`/tmp/nvflare/jobs-storage/<job_id>/workspace` (a zip) inside the server container — read `log_error.txt` for the abort reason and `log.txt` for the round timeline.

**Per-site logs:** each client keeps its NVFlare log at the kit root (`log.txt`), console at `startup/nohup.out`, and the global model under `<job_id>/app_<SITE>/{FL_global_model.pt,best_FL_global_model.pt}`.

**Monitoring a long run:** poll `list_jobs <job_id>` on a low frequency and act on a *round advance*, an error, or a terminal state — rather than watching continuously. Rounds are gated by the slowest site.

## Before every run
Run the pre-flight checks from the startup kit, **even if they passed before** — environments drift between runs (auto-updates, driver/IT changes, read-only mounts, re-synced or corrupted data):

```bash
./docker.sh --scratch_dir $SCRATCHDIR --GPU device=0 --dummy_training      # GPU + container smoke
./docker.sh --data_dir $DATADIR --scratch_dir $SCRATCHDIR --GPU device=0 --preflight_check   # data + 1 epoch
```

Both now print a `Pre-run checks` block covering F2/F3/F4/F6. Reserve enough time before the scheduled run to resolve anything they flag.

**On the coordinator, before submitting**, check that every participating site runs the
expected kit and image and is up. No fault tolerance: one site that is not `READY` blocks the
run, so the command must exit 0:

```bash
python3 scripts/admin/fleet_status.py --sites <the participating sites> --expect-kit 1.9.3 \
    --expect-image jefftud/odelia:1.9.3 --expect-image-id sha256:22f88f37efcc
```

It reads each site's newest heartbeat under `/srv/mediswarm/live` and gives one verdict per
site (`READY`, `OLD KIT`, `OLD IMAGE`, `STOPPED`, `STALE`, `NO HEARTBEAT`) with the reason;
docs/RELEASE_RUNBOOK.md §11 explains the verdicts, the image ids and what a heartbeat proves.
A `READY` site has a running client on the right image; whether it registered and configures
is what the checks below confirm. During the run, `scripts/admin/watch_run.py <server-kit>/startup/nohup.out`
follows the rounds from the server log and raises the #542 alarms.

**Immediately after submitting a job, verify participation** — a run that silently trains on a
subset still reports success (F8):

```bash
# 1. every participating site must have registered
#    (admin console) check_status server   -> "Registered clients: <N>"
# 2. every participating site must have CONFIGURED for this job
grep -c 'successfully configured client ' <server-kit>/<job_id>/log.txt   # must equal <N>
# 3. and each must reach the round
grep 'updated status of client' <server-kit>/<job_id>/log.txt | grep start_learn_task
```

Registered != configured != training. Check all three.
