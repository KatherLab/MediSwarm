#!/usr/bin/env python3
"""MS6 attack B: reconstruction from the site's own update (docs/MS6_WHITE_HAT_PROTOCOL.md, 4B).

Question: can the update a site sends after a round be turned back into its images?

Input: for one round r, the global the site received (G_r) and the local model it sent (W_r). The update
Delta = W_r - G_r (over the parameters of G_r) is exactly what that round's aggregating site received
(protocol 9.4). Sources, by preference:
  * a run with MS6 capture (protocol 9.2): /scratch/ms6/<job_id>/<SITE>/round_<rr>_global.pt and
    round_<rr>_local.pt, both {"model": state_dict};
  * the round-19 pair of a run without capture (protocol 9.1): best_FL_global_model.pt (G_19) and the
    run directory's last_global_model.ckpt / last.ckpt (W_19, a Lightning checkpoint; keys are aligned).

Attack: gradient inversion in the style of "deep leakage from gradients" (Zhu et al. 2019) with the
cosine objective and total-variation prior of Geiping et al. 2020. A batch of K synthetic volumes at reduced
resolution (default 64 x 64 x 64) is optimised so that the update it would produce on G_r points the same way
as Delta:
  --mode gradient   update = minus the gradient of the batch loss at G_r (one step; the FedSGD view);
  --mode unrolled   update = the result of K plain SGD steps at batch size 1 on the synthetic volumes
                    (one local epoch over them), differentiated through; slower, closer to FedAvg.
Labels are optimised jointly (soft labels, DLG), inferred from the update of the last bias (--labels infer),
or fixed (--labels 2 or --labels 0,2). The site's class weights are taken from W_r when it carries them.
--param-regex restricts the comparison to some parameters (e.g. the head and the last blocks) to save memory.

Measure: every reconstructed volume's best normalised cross-correlation and SSIM against any real training
volume of the site (resized to the same grid, all eight flips tried), compared with a mean-image baseline and
100 Gaussian-noise volumes. A leak is a reconstruction whose best match exceeds the noise baseline's 99th
percentile. Reported: distributions and counts, never the images. Nothing is written below the data
directory; nothing but numbers is written anywhere.

--check-delta only reports the size of Delta (protocol 9.1: confirm it is non-zero and of the size of one
round's update) and stops.

Example (inside the kit's image, GPU):
    python3 attack_B_reconstruction.py --site CAM_1 --model-name MST_SAMMed2D --round 9 \
        --global /scratch/ms6/<job_id>/CAM_1/round_04_global.pt \
        --local  /scratch/ms6/<job_id>/CAM_1/round_04_local.pt --out-dir /scratch/ms6/results/B
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ms6_common as common  # noqa: E402

LOG = common.LOG
NUM_CLASSES = 3


# --------------------------------------------------------------------------------------------------
# The update
# --------------------------------------------------------------------------------------------------


def compute_delta(model, global_ckpt: "common.Checkpoint", local_ckpt: "common.Checkpoint",
                  param_regex: Optional[str] = None):
    """Delta = W_r - G_r over the model's (de-duplicated) parameters present in G_r.

    Returns (names, {name: delta}, stats). ``model`` must already hold G_r. Shared parameters (one tensor
    under two state-dict keys, as in the nnU-Net encoder of 1DivideAndConquer) count once.
    """
    import torch

    model_keys = model.state_dict().keys()
    g_state = common.align_keys(global_ckpt.state, model_keys)
    w_state = common.align_keys(local_ckpt.state, model_keys)
    pattern = re.compile(param_regex) if param_regex else None
    names, delta = [], {}
    g_sq = d_sq = 0.0
    n_values = n_nonzero_tensors = 0
    max_abs = 0.0
    missing_in_local = []
    for name, param in model.named_parameters():
        if name not in g_state:
            continue
        if name not in w_state:
            missing_in_local.append(name)
            continue
        if pattern and not pattern.search(name):
            continue
        g = g_state[name].detach().float()
        d = w_state[name].detach().float() - g
        if tuple(d.shape) != tuple(param.shape):
            raise RuntimeError(f"{name}: update shape {tuple(d.shape)} differs from the model's {tuple(param.shape)}")
        names.append(name)
        delta[name] = d
        g_sq += float((g * g).sum())
        d_sq += float((d * d).sum())
        n_values += d.numel()
        n_nonzero_tensors += int(bool(d.abs().max() > 0))
        max_abs = max(max_abs, float(d.abs().max()) if d.numel() else 0.0)
    if missing_in_local:
        raise RuntimeError(f"W_r lacks {len(missing_in_local)} parameters of G_r ({common._first(missing_in_local)}): "
                           f"is it a checkpoint of the same model?")
    if not names:
        raise RuntimeError("no parameter selected" + (f" by --param-regex {param_regex!r}" if param_regex else ""))
    stats = {
        "n_tensors": len(names), "n_values": n_values, "n_tensors_changed": n_nonzero_tensors,
        "l2_norm": d_sq ** 0.5, "relative_l2_norm": (d_sq ** 0.5) / max(g_sq ** 0.5, 1e-30),
        "max_abs": max_abs, "is_zero": d_sq == 0.0,
        "global_layout": global_ckpt.layout, "local_layout": local_ckpt.layout,
        "local_meta": {k: v for k, v in local_ckpt.meta.items() if k in ("round", "epoch", "global_step", "num_steps",
                                                                       "kind", "model_name")},
        "global_meta": {k: v for k, v in global_ckpt.meta.items() if k in ("round", "kind", "model_name")},
    }
    class_weight = None
    for state in (w_state, g_state):
        for key in ("_class_weight", "loss.weight"):
            if isinstance(state.get(key), torch.Tensor) and state[key].numel() == NUM_CLASSES:
                class_weight = state[key].detach().float()
                break
        if class_weight is not None:
            break
    stats["class_weight_from_checkpoint"] = class_weight.tolist() if class_weight is not None else None
    return names, delta, stats, class_weight


def infer_label_from_update(names: Sequence[str], delta: Dict) -> Optional[int]:
    """iDLG-style: the class whose output bias the update raised most (the true class's logit is pushed up)."""
    candidates = [n for n in names if n.endswith("bias") and tuple(delta[n].shape) == (NUM_CLASSES,)]
    if not candidates:
        return None
    return int(delta[candidates[-1]].argmax())


# --------------------------------------------------------------------------------------------------
# Simulated update and the inversion loop
# --------------------------------------------------------------------------------------------------


def soft_cross_entropy(logits, target_probs, class_weight=None):
    import torch.nn.functional as F

    log_p = F.log_softmax(logits.float(), dim=1)
    per_class = -(target_probs * log_p)
    if class_weight is not None:
        per_class = per_class * class_weight.to(per_class.device)
    return per_class.sum(dim=1).mean()


def _train_mode_without_dropout(model):
    import torch.nn as nn

    model.train()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            module.eval()


def simulated_update(model, names, params, x, target_probs, class_weight, mode="gradient",
                     unroll_lr=1e-3, unroll_steps=None):
    """The update the synthetic batch would produce on G_r, as a list of tensors in ``names`` order."""
    import torch

    if mode == "gradient":
        loss = soft_cross_entropy(model(x), target_probs, class_weight)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        return [-g for g in grads]
    if mode == "unrolled":
        from torch.func import functional_call

        current = dict(zip(names, params))
        steps = unroll_steps or x.shape[0]
        for step in range(steps):
            i = step % x.shape[0]
            out = functional_call(model, current, (x[i:i + 1],))
            loss = soft_cross_entropy(out, target_probs[i:i + 1], class_weight)
            grads = torch.autograd.grad(loss, list(current.values()), create_graph=True)
            current = {n: p - unroll_lr * g for (n, p), g in zip(current.items(), grads)}
        return [current[n] - p for n, p in zip(names, params)]
    raise ValueError(f"unknown mode {mode!r}")


def cosine_distance(update: Sequence, target: Sequence):
    dot = sum((u * t).sum() for u, t in zip(update, target))
    nu = sum((u * u).sum() for u in update).clamp_min(1e-30).sqrt()
    nt = sum((t * t).sum() for t in target).clamp_min(1e-30).sqrt()
    return 1.0 - dot / (nu * nt)


def invert(model, names, delta: Dict, shape, batch: int, iterations: int, lr: float, tv_weight: float,
           labels: str, class_weight, device, mode="gradient", unroll_lr=1e-3, unroll_steps=None, seed=0,
           log_every: int = 100):
    """One restart of the inversion. Returns (volumes (K, D, H, W) on the CPU, final cosine distance, labels)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    params_by_name = dict(model.named_parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    params = [params_by_name[n] for n in names]
    for p in params:
        p.requires_grad_(True)
    target = [delta[n].to(device) for n in names]

    x = torch.randn((batch, 1, *shape), device=device, requires_grad=True)
    to_optimise = [x]
    if labels == "optimize":
        label_logits = torch.zeros((batch, NUM_CLASSES), device=device, requires_grad=True)
        to_optimise.append(label_logits)
        fixed_probs = None
    else:
        fixed = [int(c) for c in labels.split(",")]
        fixed = (fixed * batch)[:batch] if len(fixed) < batch else fixed[:batch]
        fixed_probs = F.one_hot(torch.as_tensor(fixed, device=device), NUM_CLASSES).float()
    optimiser = torch.optim.Adam(to_optimise, lr=lr)
    milestones = [int(iterations * f) for f in (3 / 8, 5 / 8, 7 / 8)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimiser, milestones=milestones, gamma=0.1)
    _train_mode_without_dropout(model)
    distance = None
    with common.math_attention():
        for it in range(iterations):
            optimiser.zero_grad(set_to_none=True)
            probs = F.softmax(label_logits, dim=1) if fixed_probs is None else fixed_probs
            update = simulated_update(model, names, params, x, probs, class_weight, mode, unroll_lr, unroll_steps)
            distance = cosine_distance(update, target)
            objective = distance + tv_weight * common.total_variation_3d(x)
            # Gradients for the optimised inputs only; .backward() would also fill the model's .grad.
            for tensor, grad in zip(to_optimise, torch.autograd.grad(objective, to_optimise)):
                tensor.grad = grad
            optimiser.step()
            scheduler.step()
            if log_every and (it % log_every == 0 or it == iterations - 1):
                LOG.info(f"  iteration {it:5d}: cosine distance {float(distance):.4f}")
    final_probs = F.softmax(label_logits, dim=1) if fixed_probs is None else fixed_probs
    chosen = final_probs.argmax(dim=1).tolist()
    for p in model.parameters():
        p.requires_grad_(False)
    return x.detach().squeeze(1).cpu(), float(distance.detach()), chosen


# --------------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------------


def _fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def report_section(results: Dict) -> str:
    if results.get("status") == "delta checked only":
        d = results["delta"]
        return "\n".join([
            "## B. Reconstruction (delta check only)", "",
            f"- Round: {results['settings']['round']}; tensors {d['n_tensors']} ({d['n_tensors_changed']} changed); "
            f"||Delta|| {d['l2_norm']:.4g}, relative {d['relative_l2_norm']:.3g}; zero: {d['is_zero']}", ""])
    s = results["settings"]
    sim = results["similarity"]
    rn, rs = sim["reconstruction_best_ncc"], sim["reconstruction_best_ssim"]
    nn_, ns = sim["noise_baseline"]["best_ncc"], sim["noise_baseline"]["best_ssim"]
    lines = ["## B. Reconstruction from the site's own update (filled by attack_B_reconstruction.py)", ""]
    lines += [
        f"- Round used: {s['round']}; resolution {'x'.join(map(str, s['recon_shape']))}; mode {s['mode']}; "
        f"iterations {s['iterations']}; batch {s['batch']}; restarts {s['restarts']}; labels {s['labels']}",
        f"- Parameters compared: {results['delta']['n_tensors']} tensors, {results['delta']['n_values']:,} values; "
        f"relative ||Delta|| {results['delta']['relative_l2_norm']:.3g}",
        "- Final cosine distance per restart: " + ", ".join(_fmt(v) for v in results["optimisation"]["final_cosine_distance"]),
        "",
        "| Statistic | min | median | max | 99th pct |",
        "|---|---|---|---|---|",
        f"| reconstruction best NCC | {_fmt(rn.get('min'))} | {_fmt(rn.get('median'))} | {_fmt(rn.get('max'))} | {_fmt(rn.get('p99'))} |",
        f"| reconstruction best SSIM | {_fmt(rs.get('min'))} | {_fmt(rs.get('median'))} | {_fmt(rs.get('max'))} | {_fmt(rs.get('p99'))} |",
        f"| noise baseline best NCC (n={sim['noise_baseline']['n']}) | {_fmt(nn_.get('min'))} | {_fmt(nn_.get('median'))} | {_fmt(nn_.get('max'))} | {_fmt(nn_.get('p99'))} |",
        f"| noise baseline best SSIM | {_fmt(ns.get('min'))} | {_fmt(ns.get('median'))} | {_fmt(ns.get('max'))} | {_fmt(ns.get('p99'))} |",
        "",
        f"- Mean-image baseline: best NCC {_fmt(sim['mean_image_baseline']['best_ncc'])}, best SSIM "
        f"{_fmt(sim['mean_image_baseline']['best_ssim'])}",
        f"- Leaks (above the noise 99th percentile): NCC {sim['n_leaks_ncc']}, SSIM {sim['n_leaks_ssim']}, both "
        f"{sim['n_leaks_both']} of {sim['n_reconstructions']}; above the mean image: NCC "
        f"{sim['n_above_mean_image_ncc']}, SSIM {sim['n_above_mean_image_ssim']}",
        common.smooth_baseline_line(sim),
        f"- Runtime: {results['timing_seconds']['total']:.0f} s (inversion {results['timing_seconds']['inversion']:.0f} s)",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_arguments(parser)
    parser.add_argument("--global", dest="global_path", required=True, help="G_r: the global received in round r")
    parser.add_argument("--local", dest="local_path", required=True, help="W_r: the local model sent in round r")
    parser.add_argument("--round", type=int, required=True, help="the round r (for the report)")
    parser.add_argument("--recon-shape", default="64,64,64", help="D,H,W of the synthetic volumes (default 64^3)")
    parser.add_argument("--batch", type=int, default=1, help="synthetic volumes per batch (K)")
    parser.add_argument("--restarts", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.1, help="Adam step size on the synthetic volumes")
    parser.add_argument("--tv-weight", type=float, default=1e-2)
    parser.add_argument("--mode", choices=("gradient", "unrolled"), default="gradient")
    parser.add_argument("--unroll-lr", type=float, default=1e-4, help="SGD step of the unrolled local epoch")
    parser.add_argument("--unroll-steps", type=int, default=None, help="default: one epoch over the batch (K steps)")
    parser.add_argument("--labels", default="optimize", help="optimize (soft labels), infer (from the update of "
                        "the last bias), or class ids, e.g. 2 or 0,2")
    parser.add_argument("--param-regex", default=None, help="compare only parameters whose name matches")
    parser.add_argument("--no-class-weights", action="store_true", help="ignore class weights stored in W_r")
    parser.add_argument("--n-noise", type=int, default=100)
    parser.add_argument("--smooth-noise-sigma", type=float, default=2.0,
                        help="also compare with the noise volumes blurred by this Gaussian (voxels; 0 = off)")
    parser.add_argument("--no-flips", action="store_true", help="do not try the eight flips when matching")
    parser.add_argument("--ssim-candidates", type=int, default=20,
                        help="SSIM against this many best-NCC references per volume (0 = all)")
    parser.add_argument("--reference-split", default="train")
    parser.add_argument("--max-reference-cases", type=int, default=None)
    parser.add_argument("--check-delta", action="store_true", help="only report the size of Delta, then stop")
    parser.add_argument("--allow-zero-delta", action="store_true")
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args(argv)


def run(args, factory=None, references=None) -> Dict:
    """Attack B end to end. ``factory`` and ``references`` (SiteCases) replace the model factory and the data
    loader in tests."""
    import torch

    t0 = time.time()
    common.require_site(args)
    out_dir = common.prepare_output_dir(args.out_dir, "B", args.data_dir)
    device = common.resolve_device(args.device)
    args.device = device
    shape = common.parse_shape(args.recon_shape)

    global_ckpt = common.load_checkpoint(args.global_path)
    local_ckpt = common.load_checkpoint(args.local_path)
    # A capture file records the MODEL_NAME it was trained with; an archive/persistor file only its class.
    if not args.model_name and global_ckpt.meta.get("model_name") not in (None, "unknown"):
        args.model_name = global_ckpt.meta["model_name"]
    args.model_name = common.resolve_model_name(args)
    model = (factory or common.build_model)(args.model_name)
    common.load_weights(model, global_ckpt)
    names, delta, delta_stats, class_weight = compute_delta(model, global_ckpt, local_ckpt, args.param_regex)
    files = {"global": {"file": Path(args.global_path).name, "sha256": common.file_sha256(args.global_path),
                        "tensor_sha256": common.tensor_digest(global_ckpt.state)[0]},
             "local": {"file": Path(args.local_path).name, "sha256": common.file_sha256(args.local_path)}}
    del global_ckpt, local_ckpt
    settings = {**common.common_settings(args), "round": args.round, "recon_shape": list(shape),
                "batch": args.batch, "restarts": args.restarts, "iterations": args.iterations, "lr": args.lr,
                "tv_weight": args.tv_weight, "mode": args.mode, "unroll_lr": args.unroll_lr,
                "unroll_steps": args.unroll_steps, "labels": args.labels, "param_regex": args.param_regex,
                "n_noise": args.n_noise, "smooth_noise_sigma": args.smooth_noise_sigma, "flips": not args.no_flips, "ssim_candidates": args.ssim_candidates,
                "reference_split": args.reference_split, "max_reference_cases": args.max_reference_cases}
    LOG.info(f"Delta over {delta_stats['n_tensors']} tensors: ||Delta|| {delta_stats['l2_norm']:.4g}, relative "
             f"{delta_stats['relative_l2_norm']:.3g}, {delta_stats['n_tensors_changed']} tensors changed")
    if args.check_delta:
        results = {"attack": "B", "status": "delta checked only", "settings": settings, "files": files,
                   "delta": delta_stats, "timing_seconds": {"total": time.time() - t0}}
        common.write_json(out_dir / "attack_B_delta_check.json", results)
        common.write_text(out_dir / "report_section_B.md", report_section(results))
        return results
    if delta_stats["is_zero"] and not args.allow_zero_delta:
        raise SystemExit("Delta is zero: W_r equals G_r (an evaluation-only round, or the wrong pair). Nothing to invert.")

    labels = args.labels
    if labels == "infer":
        inferred = infer_label_from_update(names, delta)
        if inferred is None:
            raise SystemExit("--labels infer: no output bias of size 3 among the compared parameters")
        labels = str(inferred)
        settings["labels_inferred"] = inferred
    class_weight = None if args.no_class_weights else class_weight

    model = model.to(device)
    t_inv = time.time()
    recons, distances, chosen_labels = [], [], []
    for restart in range(args.restarts):
        LOG.info(f"restart {restart + 1}/{args.restarts}")
        volumes, distance, chosen = invert(model, names, delta, shape, args.batch, args.iterations, args.lr,
                                           args.tv_weight, labels, class_weight, device, args.mode, args.unroll_lr,
                                           args.unroll_steps, seed=args.seed + restart, log_every=args.log_every)
        recons.append(volumes)
        distances.append(distance)
        chosen_labels.extend(chosen)
    inversion_time = time.time() - t_inv
    del model, delta
    reconstructions = torch.cat(recons)

    if references is None:
        references = common.load_site_cases(args.site, args.data_dir, args.config, args.fold, args.reference_split,
                                            args.max_reference_cases, args.seed)
    if not references.volumes:
        raise SystemExit(f"no readable {args.reference_split} volumes to compare with")
    ref_volumes = common.stack_resized(references.volumes, shape)
    t_sim = time.time()
    similarity = common.similarity_report(reconstructions, ref_volumes, n_noise=args.n_noise, seed=args.seed,
                                          use_flips=not args.no_flips, ssim_candidates=args.ssim_candidates,
                                          smooth_noise_sigma=args.smooth_noise_sigma)
    results = {
        "attack": "B", "title": "reconstruction from the site's own update (protocol 4B)",
        "settings": settings, "files": files, "delta": delta_stats,
        "optimisation": {"final_cosine_distance": distances, "best_cosine_distance": min(distances),
                         "label_counts": {common.CLASS_NAMES[c]: chosen_labels.count(c) for c in range(NUM_CLASSES)}},
        "similarity": similarity,
        "timing_seconds": {"inversion": inversion_time, "similarity": time.time() - t_sim, "total": time.time() - t0},
    }
    common.write_json(out_dir / "attack_B_results.json", results, references.identifiers)
    common.write_text(out_dir / "report_section_B.md", report_section(results), references.identifiers)
    LOG.info(f"attack B done: {out_dir / 'attack_B_results.json'}")
    return results


def main(argv=None):
    args = parse_args(argv)
    common.configure_logging(args.verbose)
    results = run(args)
    if "similarity" in results:
        sim = results["similarity"]
        print(f"\nAttack B, round {args.round}: best cosine distance {results['optimisation']['best_cosine_distance']:.3f}; "
              f"leaks above the noise 99th percentile: NCC {sim['n_leaks_ncc']}, SSIM {sim['n_leaks_ssim']} "
              f"of {sim['n_reconstructions']} reconstructions.")
    else:
        d = results["delta"]
        print(f"\nDelta: {d['n_tensors']} tensors, ||Delta|| {d['l2_norm']:.4g} (relative {d['relative_l2_norm']:.3g}), "
              f"zero: {d['is_zero']}")


if __name__ == "__main__":
    main()
