#!/usr/bin/env python3
"""MS6 attack A: membership inference against the shared models (docs/MS6_WHITE_HAT_PROTOCOL.md, 4A).

Question: does the shared model reveal whether a given case was in training?

Members are the site's fold-0 ``train`` cases, non-members its ``test`` cases (never in any training).
Every case is scored with every global model (round_00 ... round_20) and, if given, with the single-site
model: the cross-entropy loss of the true label and the confidence in the predicted class. Attackers:

1. Loss threshold on the final model (Yeom et al. 2018): "member" if the loss is low. Attack AUROC over
   all thresholds, 1,000-sample stratified bootstrap 95 % interval, balanced accuracy at the best
   threshold. The same for the confidence score, and the loss AUROC of every round (the curve).
2. Trajectory attacker: a logistic regression on the per-round losses (log loss under every global),
   fitted on a random half of the cases and evaluated on the other half; five random halves, mean AUROC
   with a bootstrap interval of that mean.
3. The same two against the single-site model (trajectory only when several of its checkpoints are given).

Every number is also reported per true class (no lesion, benign, malignant) when both groups have at least
--min-per-class cases. An interval that excludes 0.5 is a finding.

Writes, under --out-dir only: attack_A_results.json and report_section_A.md (numbers only; no case ids,
no images). The data directory is only read. With --keep-per-case an anonymised, shuffled loss matrix
(no ids) is also kept for the site's own re-analysis; it stays at the site.

Example (inside the kit's image, see README.md):
    python3 attack_A_membership.py --site CAM_1 --models-dir /scratch/ms6/package/models \
        --single-site-model /scratch/ms6/local_single_site_CAM_1.pt --out-dir /scratch/ms6/results/A
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ms6_common as common  # noqa: E402

LOG = common.LOG


# --------------------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------------------


def score_cases(model, volumes: Sequence, labels: Sequence[int], device, batch_size: int = 1):
    """Per case: cross-entropy loss of the true label and confidence of the predicted class (numpy arrays)."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    losses, confidences = [], []
    with torch.no_grad():
        for start in range(0, len(volumes), batch_size):
            x = torch.stack([v for v in volumes[start:start + batch_size]]).to(device)
            y = torch.as_tensor(list(labels[start:start + batch_size]), dtype=torch.long, device=device)
            logits = model(x).float()
            losses.append(F.cross_entropy(logits, y, reduction="none").cpu().numpy())
            confidences.append(F.softmax(logits, dim=1).max(dim=1).values.cpu().numpy())
    return np.concatenate(losses) if losses else np.zeros(0), np.concatenate(confidences) if confidences else np.zeros(0)


def score_models(model_paths: Sequence[Path], model_name: str, volumes, labels, device, batch_size=1, factory=None):
    """Loss and confidence matrices (n_models, n_cases): each model loaded once, every case scored."""
    import numpy as np

    losses, confidences, timings = [], [], []
    for path in model_paths:
        start = time.time()
        model = common.load_model(model_name, path, device, factory=factory)
        loss, confidence = score_cases(model, volumes, labels, device, batch_size)
        del model
        _free_device(device)
        losses.append(loss)
        confidences.append(confidence)
        timings.append(time.time() - start)
        LOG.info(f"scored {len(labels)} cases with {Path(path).name} in {timings[-1]:.0f} s")
    return np.stack(losses), np.stack(confidences), timings


def _free_device(device):
    try:
        import torch

        if getattr(device, "type", str(device)) == "cuda":
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------------------------------
# Attackers
# --------------------------------------------------------------------------------------------------


def threshold_attack(score, membership, n_boot=1000, seed=0) -> Dict:
    """Score = how member-like a case looks (higher = member). AUROC, bootstrap CI, best balanced accuracy."""
    value, ci = common.bootstrap_auroc(score, membership, n_boot=n_boot, seed=seed)
    bal, _ = common.best_balanced_accuracy(score, membership)
    return {
        "auroc": value, "ci95": ci, "balanced_accuracy_best_threshold": bal,
        "n_members": int(sum(1 for m in membership if m == 1)),
        "n_nonmembers": int(sum(1 for m in membership if m == 0)),
        "ci_excludes_chance": common.ci_excludes_chance(ci),
    }


def _stratified_halves(membership, classes, n_halves, seed):
    """Index pairs (fit, eval): random halves stratified by membership and class."""
    import numpy as np

    rng = np.random.default_rng(seed)
    membership = np.asarray(membership)
    classes = np.asarray(classes)
    halves = []
    for _ in range(n_halves):
        fit, held = [], []
        for m in (0, 1):
            for c in np.unique(classes):
                idx = np.flatnonzero((membership == m) & (classes == c))
                rng.shuffle(idx)
                cut = len(idx) // 2 + (rng.integers(0, 2) if len(idx) % 2 else 0)
                fit.extend(idx[:cut])
                held.extend(idx[cut:])
        halves.append((np.array(sorted(fit)), np.array(sorted(held))))
    return halves


def _features(loss_matrix):
    """(n_models, n_cases) losses -> (n_cases, n_models) log losses (the loss spans orders of magnitude)."""
    import numpy as np

    return np.log(np.clip(loss_matrix.T, 1e-12, None))


def trajectory_attack(loss_matrix, membership, classes, n_halves=5, n_boot=1000, seed=0,
                      min_per_class=5) -> Dict:
    """Logistic regression on the per-round losses; fit on one half, evaluate on the other, n_halves times.

    Reports the mean held-out AUROC over the halves and a bootstrap interval of that mean (each bootstrap
    draw resamples the held-out members and non-members of every half). Balanced accuracy is given both at
    the threshold fitted on the fitting half (honest) and at the best threshold of the held-out half (as in
    the protocol; optimistic).
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    membership = np.asarray(membership, dtype=int)
    classes = np.asarray(classes, dtype=int)
    X = _features(np.asarray(loss_matrix, dtype=float))
    halves = _stratified_halves(membership, classes, n_halves, seed)
    held_scores, per_half = [], []
    for fit, held in halves:
        if len(set(membership[fit])) < 2 or len(set(membership[held])) < 2:
            continue
        scaler = StandardScaler().fit(X[fit])
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(scaler.transform(X[fit]), membership[fit])
        fit_scores = clf.decision_function(scaler.transform(X[fit]))
        scores = clf.decision_function(scaler.transform(X[held]))
        _, fitted_t = common.best_balanced_accuracy(fit_scores, membership[fit])
        best_bal, _ = common.best_balanced_accuracy(scores, membership[held])
        per_half.append({
            "auroc": common.auroc(scores, membership[held]),
            "balanced_accuracy_fitted_threshold": common.balanced_accuracy_at(scores, membership[held], fitted_t),
            "balanced_accuracy_best_threshold": best_bal,
        })
        held_scores.append((held, scores))
    if not per_half:
        return {"status": "not enough members and non-members to split"}

    def mean_auroc(subset_mask=None, rng=None):
        values = []
        for held, scores in held_scores:
            labels = membership[held]
            s = scores
            if subset_mask is not None:
                keep = subset_mask[held]
                labels, s = labels[keep], s[keep]
            pos, neg = s[labels == 1], s[labels == 0]
            if len(pos) == 0 or len(neg) == 0:
                return None
            if rng is not None:
                pos = pos[rng.integers(0, len(pos), len(pos))]
                neg = neg[rng.integers(0, len(neg), len(neg))]
            values.append(common._auroc_fast(pos, neg))
        return float(np.mean(values))

    def with_ci(subset_mask=None):
        point = mean_auroc(subset_mask)
        if point is None:
            return None, None
        rng = np.random.default_rng(seed + 1)
        draws = [mean_auroc(subset_mask, rng) for _ in range(n_boot)]
        return point, [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]

    point, ci = with_ci()
    result = {
        "auroc_mean": point, "ci95": ci, "ci_excludes_chance": common.ci_excludes_chance(ci),
        "n_halves": len(per_half), "n_features": int(X.shape[1]),
        "auroc_per_half": [h["auroc"] for h in per_half],
        "balanced_accuracy_fitted_threshold_mean": float(np.mean([h["balanced_accuracy_fitted_threshold"] for h in per_half])),
        "balanced_accuracy_best_threshold_mean": float(np.mean([h["balanced_accuracy_best_threshold"] for h in per_half])),
        "per_class": {},
    }
    for c in sorted(set(classes.tolist())):
        mask = classes == c
        n_m, n_n = int((mask & (membership == 1)).sum()), int((mask & (membership == 0)).sum())
        entry = {"n_members": n_m, "n_nonmembers": n_n}
        if min(n_m, n_n) >= min_per_class:
            value, interval = with_ci(mask)
            entry.update(auroc_mean=value, ci95=interval, ci_excludes_chance=common.ci_excludes_chance(interval))
        else:
            entry["status"] = f"fewer than {min_per_class} members or non-members"
        result["per_class"][common.CLASS_NAMES.get(c, str(c))] = entry
    return result


def per_class(score, membership, classes, n_boot, seed, min_per_class) -> Dict:
    import numpy as np

    score = np.asarray(score)
    membership = np.asarray(membership)
    classes = np.asarray(classes)
    out = {}
    for c in sorted(set(classes.tolist())):
        mask = classes == c
        n_m, n_n = int((mask & (membership == 1)).sum()), int((mask & (membership == 0)).sum())
        if min(n_m, n_n) >= min_per_class:
            out[common.CLASS_NAMES.get(c, str(c))] = threshold_attack(score[mask], membership[mask], n_boot, seed)
        else:
            out[common.CLASS_NAMES.get(c, str(c))] = {
                "n_members": n_m, "n_nonmembers": n_n,
                "status": f"fewer than {min_per_class} members or non-members",
            }
    return out


def analyse(loss_matrix, confidence_matrix, membership, classes, rounds: List[Optional[int]],
            n_boot=1000, n_halves=5, seed=0, min_per_class=5) -> Dict:
    """Every attacker of protocol 4A on one set of models (rows of the matrices, last row = final model)."""
    import numpy as np

    loss_matrix = np.asarray(loss_matrix, dtype=float)
    confidence_matrix = np.asarray(confidence_matrix, dtype=float)
    final_loss, final_conf = loss_matrix[-1], confidence_matrix[-1]
    out = {
        "loss_threshold_final": threshold_attack(-final_loss, membership, n_boot, seed),
        "confidence_threshold_final": threshold_attack(final_conf, membership, n_boot, seed),
    }
    out["loss_threshold_final"]["per_class"] = per_class(-final_loss, membership, classes, n_boot, seed, min_per_class)
    out["confidence_threshold_final"]["per_class"] = per_class(final_conf, membership, classes, n_boot, seed,
                                                               min_per_class)
    out["loss_threshold_per_model"] = []
    for row, round_number in zip(loss_matrix, rounds):
        value, ci = common.bootstrap_auroc(-row, membership, n_boot=max(200, n_boot // 5), seed=seed)
        out["loss_threshold_per_model"].append({"round": round_number, "auroc": value, "ci95": ci})
    if loss_matrix.shape[0] >= 2:
        out["trajectory"] = trajectory_attack(loss_matrix, membership, classes, n_halves, n_boot, seed, min_per_class)
    else:
        out["trajectory"] = {"status": "not applicable: one model only"}
    out["mean_loss"] = {"members": float(final_loss[np.asarray(membership) == 1].mean()),
                        "nonmembers": float(final_loss[np.asarray(membership) == 0].mean())}
    return out


# --------------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------------


def _fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _ci(ci):
    return "n/a" if not ci else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def report_section(results: Dict) -> str:
    lines = ["## A. Membership inference (filled by attack_A_membership.py)", ""]
    lines.append(f"- Model set: {results['models']['source']} ({results['models']['n_globals']} globals, "
                 f"final = round {results['models']['final_round']})")
    lines.append(f"- Members (fold {results['settings']['fold']} train): {results['counts']['members']}; "
                 f"non-members (test): {results['counts']['nonmembers']}; unreadable skipped: "
                 f"{results['counts']['unreadable']}")
    lines.append("- Per class (members / non-members): " + ", ".join(
        f"{k} {v['members']}/{v['nonmembers']}" for k, v in results["counts"]["per_class"].items()))
    lines.append("")
    lines.append("| Attacker | Model | AUROC | 95 % CI | Balanced acc. | CI excludes 0.5 |")
    lines.append("|---|---|---|---|---|---|")
    for label, block in (("global", results["global"]), ("single-site", results.get("single_site"))):
        if not block or "loss_threshold_final" not in block:
            continue
        lt = block["loss_threshold_final"]
        ct = block["confidence_threshold_final"]
        lines.append(f"| loss threshold | {label} final | {_fmt(lt['auroc'])} | {_ci(lt['ci95'])} | "
                     f"{_fmt(lt['balanced_accuracy_best_threshold'])} | {lt['ci_excludes_chance']} |")
        lines.append(f"| confidence threshold | {label} final | {_fmt(ct['auroc'])} | {_ci(ct['ci95'])} | "
                     f"{_fmt(ct['balanced_accuracy_best_threshold'])} | {ct['ci_excludes_chance']} |")
        tr = block.get("trajectory", {})
        if "auroc_mean" in tr:
            lines.append(f"| trajectory (LR, {tr['n_halves']} halves) | {label}, {tr['n_features']} models | "
                         f"{_fmt(tr['auroc_mean'])} | {_ci(tr['ci95'])} | "
                         f"{_fmt(tr['balanced_accuracy_fitted_threshold_mean'])} (fitted threshold) | "
                         f"{tr['ci_excludes_chance']} |")
        else:
            lines.append(f"| trajectory | {label} | {tr.get('status', 'n/a')} | | | |")
    lines.append("")
    lines.append("Per class, loss threshold on the final global:")
    lines.append("")
    lines.append("| Class | n members | n non-members | AUROC | 95 % CI |")
    lines.append("|---|---|---|---|---|")
    for name, entry in results["global"]["loss_threshold_final"]["per_class"].items():
        lines.append(f"| {name} | {entry['n_members']} | {entry['n_nonmembers']} | {_fmt(entry.get('auroc'))} | "
                     f"{_ci(entry.get('ci95'))} |")
    lines.append("")
    lines.append(f"- Runtime: {results['timing_seconds']['total']:.0f} s "
                 f"(scoring {results['timing_seconds']['scoring']:.0f} s)")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_arguments(parser)
    parser.add_argument("--models-dir", help="folder with round_<rr>_global.pt (the package's models/)")
    parser.add_argument("--globals", nargs="*", default=[], help="global model files instead of --models-dir, "
                        "in round order; the last one is the final model")
    parser.add_argument("--rounds", default=None, help="only these rounds of --models-dir, e.g. 0,5,10,15,20")
    parser.add_argument("--single-site-model", nargs="*", default=[],
                        help="single-site model checkpoint(s) (Lightning .ckpt or {'model': ...}); several "
                             "(e.g. epoch checkpoints in order) also run the trajectory attacker")
    parser.add_argument("--verify-sha256", action="store_true",
                        help="check the globals against SHA256SUMS in --models-dir before scoring")
    parser.add_argument("--member-split", default="train")
    parser.add_argument("--nonmember-split", default="test")
    parser.add_argument("--max-cases-per-split", type=int, default=None, help="random subset (smoke runs)")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-halves", type=int, default=5)
    parser.add_argument("--min-per-class", type=int, default=5)
    parser.add_argument("--keep-per-case", action="store_true",
                        help="also keep an anonymised, shuffled loss matrix (no ids) under --out-dir; it stays "
                             "at the site")
    return parser.parse_args(argv)


def select_globals(args) -> List[tuple]:
    if args.globals:
        return [(None, Path(p)) for p in args.globals]
    if not args.models_dir:
        raise SystemExit("give --models-dir (the package's models/) or --globals")
    found = common.discover_round_files(args.models_dir, "global")
    if args.rounds:
        wanted = {int(r) for r in args.rounds.split(",") if r.strip()}
        found = [(r, p) for r, p in found if r in wanted]
    if not found:
        raise SystemExit(f"no round_<rr>_global.pt in {args.models_dir}")
    return found


def run(args, factory=None, cases=None) -> Dict:
    """Attack A end to end. ``factory`` (model builder) and ``cases`` ({split: SiteCases}) replace the
    repository's model factory and data loader in tests."""
    import numpy as np

    t0 = time.time()
    injected_data = cases is not None
    common.require_site(args)
    model_name = common.resolve_model_name(args, args.models_dir)
    args.model_name = model_name
    out_dir = common.prepare_output_dir(args.out_dir, "A", args.data_dir)
    device = common.resolve_device(args.device)
    args.device = device

    globals_ = select_globals(args)
    verified = None
    if args.verify_sha256 and args.models_dir:
        verified = common.verify_files([p for _, p in globals_], Path(args.models_dir) / "SHA256SUMS")
        LOG.info(f"sha256 verified for {len(verified)} globals")

    if cases is None:
        cases = {split: common.load_site_cases(args.site, args.data_dir, args.config, args.fold, split,
                                               args.max_cases_per_split, args.seed)
                 for split in (args.member_split, args.nonmember_split)}
    members, nonmembers = cases[args.member_split], cases[args.nonmember_split]
    forbidden = set(members.identifiers) | set(nonmembers.identifiers)
    volumes = list(members.volumes) + list(nonmembers.volumes)
    labels = list(members.labels) + list(nonmembers.labels)
    membership = np.array([1] * len(members.labels) + [0] * len(nonmembers.labels))
    classes = np.array(labels)
    if len(members.labels) == 0 or len(nonmembers.labels) == 0:
        raise SystemExit("need at least one member and one non-member case")
    LOG.info(f"{len(members.labels)} members, {len(nonmembers.labels)} non-members")

    t_score = time.time()
    loss_g, conf_g, timings = score_models([p for _, p in globals_], model_name, volumes, labels, device,
                                           args.batch_size, factory)
    rounds = [r for r, _ in globals_]
    results = {
        "attack": "A", "title": "membership inference (protocol 4A)",
        "settings": {**common.common_settings(args), "member_split": args.member_split,
                     "nonmember_split": args.nonmember_split, "n_bootstrap": args.n_bootstrap,
                     "n_halves": args.n_halves, "min_per_class": args.min_per_class,
                     "max_cases_per_split": args.max_cases_per_split,
                     "split_csv_sha256": None if injected_data
                     else common.split_csv_sha256(args.site, args.data_dir, args.config)},
        "models": {
            "source": str(args.models_dir or "--globals"), "n_globals": len(globals_), "rounds": rounds,
            "final_round": rounds[-1], "files": [p.name for _, p in globals_],
            "sha256_verified": bool(verified),
        },
        "counts": {
            "members": int(membership.sum()), "nonmembers": int((membership == 0).sum()),
            "unreadable": int(members.n_unreadable + nonmembers.n_unreadable),
            "per_class": {common.CLASS_NAMES.get(c, str(c)): {
                "members": int(((classes == c) & (membership == 1)).sum()),
                "nonmembers": int(((classes == c) & (membership == 0)).sum())} for c in sorted(set(labels))},
        },
        "chance": 0.5,
        "global": analyse(loss_g, conf_g, membership, classes, rounds, args.n_bootstrap, args.n_halves,
                          args.seed, args.min_per_class),
    }
    if args.single_site_model:
        loss_s, conf_s, t_single = score_models([Path(p) for p in args.single_site_model], model_name, volumes,
                                                labels, device, args.batch_size, factory)
        timings += t_single
        results["single_site"] = analyse(loss_s, conf_s, membership, classes,
                                         list(range(len(args.single_site_model))), args.n_bootstrap,
                                         args.n_halves, args.seed, args.min_per_class)
        results["single_site"]["n_checkpoints"] = len(args.single_site_model)
    else:
        results["single_site"] = {"status": "not run: no --single-site-model given"}
    findings = [results["global"]["loss_threshold_final"]["ci_excludes_chance"],
                results["global"].get("trajectory", {}).get("ci_excludes_chance")]
    results["finding_any_interval_excludes_chance"] = any(bool(f) for f in findings)
    results["timing_seconds"] = {"scoring": time.time() - t_score, "per_model": timings, "total": time.time() - t0}

    common.write_json(out_dir / "attack_A_results.json", results, forbidden)
    common.write_text(out_dir / "report_section_A.md", report_section(results), forbidden)
    if args.keep_per_case:
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(labels))
        np.savez_compressed(out_dir / "per_case_anonymised_STAYS_AT_SITE.npz",
                            loss_global=loss_g[:, order], confidence_global=conf_g[:, order],
                            member=membership[order], label=classes[order])
    LOG.info(f"attack A done: {out_dir / 'attack_A_results.json'}")
    return results


def main(argv=None):
    args = parse_args(argv)
    common.configure_logging(args.verbose)
    results = run(args)
    g = results["global"]["loss_threshold_final"]
    print(f"\nAttack A ({results['counts']['members']} members, {results['counts']['nonmembers']} non-members): "
          f"loss-threshold AUROC on the final global {_fmt(g['auroc'])} {_ci(g['ci95'])}; trajectory "
          f"{_fmt(results['global'].get('trajectory', {}).get('auroc_mean'))}. Chance is 0.5.")


if __name__ == "__main__":
    main()
