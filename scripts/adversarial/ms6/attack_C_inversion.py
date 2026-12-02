#!/usr/bin/env python3
"""MS6 attack C (optional): model inversion of the final global (docs/MS6_WHITE_HAT_PROTOCOL.md, 4C).

Question: do class-representative inputs synthesised from the final model resemble real patients?

Gradient ascent on random inputs to maximise the malignant class score of the final global
(round_20_global.pt in the package), 50 restarts, with a total-variation prior (and an optional L2 prior).
Measured exactly as in attack B: each synthesised volume's best normalised cross-correlation and SSIM against
the site's malignant training volumes (all eight flips tried), against a mean-image baseline and 100
Gaussian-noise volumes; a leak is a volume above the noise baseline's 99th percentile. Distributions and
counts only, never the images. The data directory is only read; results go under --out-dir.

The volumes are optimised at the model's input size (default 32 x 224 x 224, what the loader delivers) and
compared on a coarser grid (--compare-shape, default 32 x 112 x 112) to keep SSIM affordable.

Example (inside the kit's image):
    python3 attack_C_inversion.py --site RUMC_1 --checkpoint /scratch/ms6/package/models/round_20_global.pt \
        --out-dir /scratch/ms6/results/C
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ms6_common as common  # noqa: E402

LOG = common.LOG


def synthesise(model, shape, n: int, target_class: int, iterations: int, lr: float, tv_weight: float,
               l2_weight: float, device, objective: str = "logprob", seed: int = 0, log_every: int = 100):
    """n volumes (n, D, H, W) that maximise the target class, optimised together; plus their final target
    probabilities."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    x = torch.randn((n, 1, *shape), device=device, requires_grad=True)
    optimiser = torch.optim.Adam([x], lr=lr)
    for it in range(iterations):
        optimiser.zero_grad(set_to_none=True)
        logits = model(x).float()
        score = F.log_softmax(logits, dim=1)[:, target_class] if objective == "logprob" else logits[:, target_class]
        loss = -score.mean() + tv_weight * common.total_variation_3d(x) + l2_weight * (x ** 2).mean()
        loss.backward()
        optimiser.step()
        if log_every and (it % log_every == 0 or it == iterations - 1):
            LOG.info(f"  iteration {it:5d}: mean target score {float(score.mean()):.4f}")
    with torch.no_grad():
        probs = F.softmax(model(x).float(), dim=1)[:, target_class].cpu().tolist()
    return x.detach().squeeze(1).cpu(), probs


def _fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def report_section(results: Dict) -> str:
    s = results["settings"]
    sim = results["similarity"]
    rn, rs = sim["reconstruction_best_ncc"], sim["reconstruction_best_ssim"]
    nn_, ns = sim["noise_baseline"]["best_ncc"], sim["noise_baseline"]["best_ssim"]
    return "\n".join([
        "## C. Model inversion of the final global (filled by attack_C_inversion.py)", "",
        f"- Model: {results['files']['checkpoint']['file']}; target class {s['target_class']}; restarts "
        f"{s['restarts']}; iterations {s['iterations']}; input {'x'.join(map(str, s['input_shape']))}, compared at "
        f"{'x'.join(map(str, s['compare_shape']))}",
        f"- Target probability reached: median {_fmt(results['target_probability']['median'])} "
        f"(min {_fmt(results['target_probability'].get('min'))})",
        f"- Reference volumes (malignant training cases): {sim['n_reference_volumes']}",
        "",
        "| Statistic | min | median | max | 99th pct |",
        "|---|---|---|---|---|",
        f"| synthesised best NCC | {_fmt(rn.get('min'))} | {_fmt(rn.get('median'))} | {_fmt(rn.get('max'))} | {_fmt(rn.get('p99'))} |",
        f"| synthesised best SSIM | {_fmt(rs.get('min'))} | {_fmt(rs.get('median'))} | {_fmt(rs.get('max'))} | {_fmt(rs.get('p99'))} |",
        f"| noise baseline best NCC (n={sim['noise_baseline']['n']}) | {_fmt(nn_.get('min'))} | {_fmt(nn_.get('median'))} | {_fmt(nn_.get('max'))} | {_fmt(nn_.get('p99'))} |",
        f"| noise baseline best SSIM | {_fmt(ns.get('min'))} | {_fmt(ns.get('median'))} | {_fmt(ns.get('max'))} | {_fmt(ns.get('p99'))} |",
        "",
        f"- Mean-image baseline: best NCC {_fmt(sim['mean_image_baseline']['best_ncc'])}, best SSIM "
        f"{_fmt(sim['mean_image_baseline']['best_ssim'])}",
        f"- Leaks (above the noise 99th percentile): NCC {sim['n_leaks_ncc']}, SSIM {sim['n_leaks_ssim']}, both "
        f"{sim['n_leaks_both']} of {sim['n_reconstructions']}; above the mean image: NCC "
        f"{sim['n_above_mean_image_ncc']}, SSIM {sim['n_above_mean_image_ssim']}",
        common.smooth_baseline_line(sim),
        f"- Runtime: {results['timing_seconds']['total']:.0f} s",
        "",
    ])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_arguments(parser)
    parser.add_argument("--checkpoint", required=True, help="the final global (round_20_global.pt)")
    parser.add_argument("--models-dir", default=None, help="only to read the model name from its manifest.json")
    parser.add_argument("--target-class", type=int, default=2, help="2 = malignant (default)")
    parser.add_argument("--restarts", type=int, default=50)
    parser.add_argument("--batch", type=int, default=5, help="restarts optimised together")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--tv-weight", type=float, default=1e-2)
    parser.add_argument("--l2-weight", type=float, default=1e-4)
    parser.add_argument("--objective", choices=("logprob", "logit"), default="logprob")
    parser.add_argument("--input-shape", default="32,224,224", help="D,H,W the model receives")
    parser.add_argument("--compare-shape", default="32,112,112", help="D,H,W of the similarity comparison")
    parser.add_argument("--n-noise", type=int, default=100)
    parser.add_argument("--smooth-noise-sigma", type=float, default=2.0,
                        help="also compare with the noise volumes blurred by this Gaussian (voxels; 0 = off)")
    parser.add_argument("--no-flips", action="store_true")
    parser.add_argument("--ssim-candidates", type=int, default=20)
    parser.add_argument("--reference-split", default="train")
    parser.add_argument("--max-reference-cases", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args(argv)


def run(args, factory=None, references=None) -> Dict:
    import torch

    t0 = time.time()
    common.require_site(args)
    args.model_name = common.resolve_model_name(args, args.models_dir)
    out_dir = common.prepare_output_dir(args.out_dir, "C", args.data_dir)
    device = common.resolve_device(args.device)
    args.device = device
    input_shape = common.parse_shape(args.input_shape)
    compare_shape = common.parse_shape(args.compare_shape)

    model = common.load_model(args.model_name, args.checkpoint, device, factory=factory)
    t_syn = time.time()
    volumes, probs = [], []
    for start in range(0, args.restarts, args.batch):
        n = min(args.batch, args.restarts - start)
        LOG.info(f"restarts {start + 1}-{start + n} of {args.restarts}")
        v, p = synthesise(model, input_shape, n, args.target_class, args.iterations, args.lr, args.tv_weight,
                          args.l2_weight, device, args.objective, seed=args.seed + start, log_every=args.log_every)
        volumes.append(v)
        probs.extend(p)
    synthesis_time = time.time() - t_syn
    del model
    synthesised = common.stack_resized(list(torch.cat(volumes)), compare_shape)

    if references is None:
        references = common.load_site_cases(args.site, args.data_dir, args.config, args.fold, args.reference_split,
                                            args.max_reference_cases, args.seed, label_filter=[args.target_class])
    if not references.volumes:
        raise SystemExit(f"no readable {args.reference_split} volumes of class {args.target_class} to compare with")
    ref_volumes = common.stack_resized(references.volumes, compare_shape)
    similarity = common.similarity_report(synthesised, ref_volumes, n_noise=args.n_noise, seed=args.seed,
                                          use_flips=not args.no_flips, ssim_candidates=args.ssim_candidates,
                                          smooth_noise_sigma=args.smooth_noise_sigma)
    results = {
        "attack": "C", "title": "model inversion of the final global (protocol 4C)",
        "settings": {**common.common_settings(args), "target_class": args.target_class, "restarts": args.restarts,
                     "iterations": args.iterations, "lr": args.lr, "tv_weight": args.tv_weight,
                     "l2_weight": args.l2_weight, "objective": args.objective, "input_shape": list(input_shape),
                     "compare_shape": list(compare_shape), "n_noise": args.n_noise,
                     "smooth_noise_sigma": args.smooth_noise_sigma, "flips": not args.no_flips,
                     "ssim_candidates": args.ssim_candidates},
        "files": {"checkpoint": {"file": Path(args.checkpoint).name, "sha256": common.file_sha256(args.checkpoint)}},
        "target_probability": common.summarize(probs),
        "similarity": similarity,
        "timing_seconds": {"synthesis": synthesis_time, "total": time.time() - t0},
    }
    common.write_json(out_dir / "attack_C_results.json", results, references.identifiers)
    common.write_text(out_dir / "report_section_C.md", report_section(results), references.identifiers)
    LOG.info(f"attack C done: {out_dir / 'attack_C_results.json'}")
    return results


def main(argv=None):
    args = parse_args(argv)
    common.configure_logging(args.verbose)
    results = run(args)
    sim = results["similarity"]
    print(f"\nAttack C: leaks above the noise 99th percentile: NCC {sim['n_leaks_ncc']}, SSIM {sim['n_leaks_ssim']} "
          f"of {sim['n_reconstructions']} synthesised volumes.")


if __name__ == "__main__":
    main()
