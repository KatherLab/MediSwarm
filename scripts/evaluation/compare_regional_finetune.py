#!/usr/bin/env python3
"""Compare a regionally fine-tuned model against the pan-European baseline (D2.5 / T2.4, #526).

Design notes, because the obvious analysis is the wrong one here
----------------------------------------------------------------
The regional test partitions carved out of the 8-site run are small, and their
class support is very uneven:

    Dutch (RUMC + UMCU)   n=49   no-lesion 38   benign  2   malignant 9
    Greek (MHA)           n=26   no-lesion 18   benign  1   malignant 7

A macro AUROC over three classes therefore averages in a benign one-vs-rest
figure computed from one or two positive cases. That is not a measurement, and
ranking by it is exactly what produced the wrong conclusion about one centre --
recorded as E1 in ``docs/EVALUATION_PITFALLS.md``. So:

* the **primary endpoint is malignant-vs-rest AUROC**, the clinically decisive
  discrimination and the only one with usable support in both cohorts;
* ``lesion-vs-none`` is reported as a secondary;
* macro AUROC is reported only with per-class support attached, and never as the
  basis for a claim.

The comparison is **paired**. Both models score the *same* cases, so the
uncertainty that matters is on the difference, not on each arm separately.
Resampling cases (not sites) and recomputing the delta each draw gives a CI that
correctly cancels the shared case-difficulty variance; comparing two independent
per-arm CIs would be far more conservative and would hide a real effect at these
sample sizes. Cases are resampled jointly for both models, which is what makes it
paired.

Usage
-----
    compare_regional_finetune.py --baseline <dir> --finetuned <dir> \
        --sites RUMC_1 UMCU_1 --label "Dutch cohort" [--bootstrap 10000] \
        [--split test --model-kind final_global] [--restrict-to-common-cases]

Each directory is either a per-site tree of ``<SITE>/predictions_*.csv`` with
columns uid, ground_truth, prediction, prob_class_0..2 -- the layout
``scripts/evaluation/predict.py`` already writes -- or the coordinator's
``cross_site_val/per_case_predictions`` directory of a swarm job, with one file
per site, split and model kind (``<SITE>__<split>__<model_kind>.csv``, 1.9.0).
``--split``/``--model-kind`` pick which of those files is read; a site with
several candidates and no choice is an error, never a silent mix.

Rows are paired by case id (``uid``, or ``row_index`` for returned rows), never
by their order in the files. The two sets must score the same cases at every
requested site, with the same ground truth; anything else is refused, naming the
site. ``--restrict-to-common-cases`` compares on the cases both sets scored
instead and reports how many it dropped.
"""

import argparse
import csv
import glob
import json
import os
import random
from collections import Counter

CLS = {0: "No lesion", 1: "Benign", 2: "Malignant"}


def auroc(scores, labels):
    """One-vs-rest AUROC via the rank statistic. None if either class is absent.

    Same implementation as workspace/eval_87c5bbee/analyze_best.py, kept
    dependency-free so this runs anywhere the predictions land.
    """
    pos = sum(1 for l in labels if l == 1)
    neg = len(labels) - pos
    if not pos or not neg:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks, i = [0.0] * len(scores), 0
    while i < len(order):                        # average tied ranks
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rsum = sum(r for r, l in zip(ranks, labels) if l == 1)
    return (rsum - pos * (pos + 1) / 2.0) / (pos * neg)


def _returned_files(base, site, split=None, model_kind=None):
    """Per-case files a swarm job returned for ``site``, narrowed by split and model kind.

    1.9.0 writes ``<SITE>__<split>__<model_kind>.csv``. Up to 1.8 the job wrote one ``<SITE>.csv``, which held
    the local model's validation rows; it is read only where that is what was asked for.
    """
    pattern = f"{glob.escape(site)}__{split or '*'}__{model_kind or '*'}.csv"
    found = sorted(glob.glob(os.path.join(glob.escape(base), pattern)))
    if len(found) > 1:
        names = ", ".join(os.path.basename(f) for f in found)
        raise SystemExit(f"{base}: several per-case files for {site} ({names}); "
                         "choose one with --split and --model-kind")
    legacy = os.path.join(base, f"{site}.csv")
    if not found and split in (None, "val") and model_kind in (None, "site_local") and os.path.exists(legacy):
        found = [legacy]
    return found


def load(base, sites, split=None, model_kind=None):
    """Load per-case rows for the given sites, keyed by a stable case key.

    Two layouts are read, because the rows reach us two ways:

    * ``<site>/predictions_*.csv`` from ``scripts/evaluation/predict.py``, which
      has a ``uid`` column;
    * per-case rows returned through the swarm by ``per_case_predictions``,
      which deliberately have **no** identifier and carry ``row_index``
      instead -- a position within that site's own split. Since 1.9.0 there is
      one file per split and model kind (see ``_returned_files``), with a ``#``
      provenance header; ``split``/``model_kind`` select the file.

    Either way the key is namespaced by site, so two sites that both start
    their row indices at 0 cannot collide and silently pair a Radboud case
    with an Utrecht one.

    A case id seen twice for one site is an error, not last-one-wins: two
    ``predictions_*.csv`` of different models in one site directory would
    otherwise be mixed case by case. So is a row or file without an id. A site
    with no files comes back without rows; ``pair_cases`` refuses that.
    """
    rows, origin = {}, {}
    for site in sites:
        found = sorted(glob.glob(os.path.join(base, site, "predictions_*.csv")))
        found += _returned_files(base, site, split, model_kind)
        for f in found:
            with open(f) as fh:
                reader = csv.DictReader(line for line in fh if not line.startswith("#"))
                id_col = next((c for c in ("uid", "row_index") if c in (reader.fieldnames or ())), None)
                if id_col is None:
                    raise SystemExit(f"{f}: no case id column (uid or row_index); its rows cannot be paired")
                for r in reader:
                    key = (r.get(id_col) or "").strip()
                    if not key:
                        raise SystemExit(f"{f}: a row without a {id_col}; it cannot be paired")
                    uid = f"{site}:{key}"
                    if uid in rows:
                        where = f if origin[uid] == f else f"{origin[uid]} and {f}"
                        raise SystemExit(f"{site}: case {key!r} appears twice ({where}); "
                                         "keep one model's predictions per site")
                    r["_site"] = site
                    r["uid"] = uid
                    rows[uid] = r
                    origin[uid] = f
    return rows


def pair_cases(base_rows, fine_rows, sites, restrict=False):
    """The case keys to compare on, checked site by site to be the same cases in both sets.

    Returns (uids, excluded); ``excluded`` maps each site whose case sets differ to
    {"baseline_only": n, "finetuned_only": m}, and is empty unless ``restrict``. Refused,
    naming the site:

    * a requested site without rows in either set -- dropping it would quietly change the
      cohort, so this holds even with ``restrict``;
    * case sets that differ, unless ``restrict`` (``--restrict-to-common-cases``);
    * a paired case whose ground truth differs between the sets. Returned rows are keyed by
      their position in the site's split, so this is the check that the n-th row is the same
      case in both runs; a disagreement means the rows are not aligned.
    """
    uids, excluded = [], {}
    for site in sites:
        b = {u for u, r in base_rows.items() if r["_site"] == site}
        f = {u for u, r in fine_rows.items() if r["_site"] == site}
        counts = f"baseline {len(b)}, fine-tuned {len(f)}, shared {len(b & f)}"
        if not b or not f:
            empty = " and ".join(name for name, s in (("baseline", b), ("fine-tuned", f)) if not s)
            raise SystemExit(f"{site}: requested but without cases in the {empty} predictions ({counts}); "
                             "check the directory and --split/--model-kind")
        if b != f:
            if not restrict:
                raise SystemExit(f"{site}: the two prediction sets score different cases ({counts}; "
                                 f"{len(b - f)} only in baseline, {len(f - b)} only in fine-tuned). "
                                 "Pass --restrict-to-common-cases to compare on the shared cases.")
            if not b & f:
                raise SystemExit(f"{site}: no case is scored by both models ({counts})")
            excluded[site] = {"baseline_only": len(b - f), "finetuned_only": len(f - b)}
        mismatched = sorted(u for u in b & f if int(float(base_rows[u]["ground_truth"]))
                            != int(float(fine_rows[u]["ground_truth"])))
        if mismatched:
            raise SystemExit(f"{site}: ground truth differs between the two sets for {len(mismatched)} "
                             f"of {len(b & f)} paired cases (e.g. {', '.join(mismatched[:5])}); "
                             "these are not the same cases")
        uids += b & f
    return sorted(uids), excluded


def _scores(rows, uids, kind):
    if kind == "malignant_vs_rest":
        return [float(rows[u]["prob_class_2"]) for u in uids]
    if kind == "lesion_vs_none":
        return [float(rows[u]["prob_class_1"]) + float(rows[u]["prob_class_2"]) for u in uids]
    raise ValueError(kind)


def _labels(rows, uids, kind):
    gt = [int(float(rows[u]["ground_truth"])) for u in uids]
    if kind == "malignant_vs_rest":
        return [1 if g == 2 else 0 for g in gt]
    return [1 if g in (1, 2) else 0 for g in gt]


def paired_bootstrap(base_rows, fine_rows, uids, kind, draws, seed=0):
    """Bootstrap the *difference* in AUROC over jointly resampled cases.

    Returns (delta_point, lo, hi, frac_favouring_finetuned). Draws in which
    either arm is undefined (a resample with no positives or no negatives) are
    skipped rather than counted as zero -- counting them would drag the interval
    toward no-effect for reasons that have nothing to do with the models.
    """
    rng = random.Random(seed)
    b_lab = _labels(base_rows, uids, kind)
    a0 = auroc(_scores(base_rows, uids, kind), b_lab)
    a1 = auroc(_scores(fine_rows, uids, kind), _labels(fine_rows, uids, kind))
    if a0 is None or a1 is None:
        return None, None, None, None
    point = a1 - a0

    deltas = []
    n = len(uids)
    for _ in range(draws):
        pick = [uids[rng.randrange(n)] for _ in range(n)]
        d0 = auroc(_scores(base_rows, pick, kind), _labels(base_rows, pick, kind))
        d1 = auroc(_scores(fine_rows, pick, kind), _labels(fine_rows, pick, kind))
        if d0 is None or d1 is None:
            continue
        deltas.append(d1 - d0)
    if not deltas:
        return point, None, None, None
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[min(len(deltas) - 1, int(0.975 * len(deltas)))]
    favour = sum(1 for d in deltas if d > 0) / len(deltas)
    return point, lo, hi, favour


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True, help="per-site predictions dir, pan-European model")
    ap.add_argument("--finetuned", required=True, help="per-site predictions dir, fine-tuned model")
    ap.add_argument("--sites", required=True, nargs="+", help="sites forming the regional cohort")
    ap.add_argument("--label", default="cohort", help="cohort name for the report")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--split", choices=("val", "test"), default=None,
                    help="split of the per-case files returned through the swarm (1.9.0 layout)")
    ap.add_argument("--model-kind", choices=("site_local", "final_global"), default=None,
                    help="model kind of the per-case files returned through the swarm (1.9.0 layout)")
    ap.add_argument("--restrict-to-common-cases", action="store_true",
                    help="when a site's two prediction sets score different cases, compare on the cases "
                         "both scored and report the dropped ones (default: refuse)")
    args = ap.parse_args()

    base_rows = load(args.baseline, args.sites, args.split, args.model_kind)
    fine_rows = load(args.finetuned, args.sites, args.split, args.model_kind)
    uids, excluded = pair_cases(base_rows, fine_rows, args.sites, args.restrict_to_common_cases)
    n_excluded = sum(n for c in excluded.values() for n in c.values())
    gt = [int(float(base_rows[u]["ground_truth"])) for u in uids]
    support = {CLS[k]: v for k, v in sorted(Counter(gt).items())}

    print(f"\n{args.label} — {', '.join(args.sites)}")
    print(f"  paired cases: {len(uids)}"
          + (f"   (WARNING: {n_excluded} case(s) present in only one set, excluded)" if n_excluded else ""))
    for site, c in excluded.items():
        print(f"    {site}: {c['baseline_only']} only in baseline, {c['finetuned_only']} only in fine-tuned")
    print(f"  support: " + ", ".join(f"{k} {v}" for k, v in support.items()))

    report = {"label": args.label, "sites": args.sites, "n_paired": len(uids),
              "n_excluded": n_excluded, "excluded": excluded, "support": support, "endpoints": {}}

    for kind, role in (("malignant_vs_rest", "PRIMARY"), ("lesion_vs_none", "secondary")):
        b = auroc(_scores(base_rows, uids, kind), _labels(base_rows, uids, kind))
        f = auroc(_scores(fine_rows, uids, kind), _labels(fine_rows, uids, kind))
        d, lo, hi, favour = paired_bootstrap(base_rows, fine_rows, uids, kind,
                                             args.bootstrap, args.seed)
        npos = sum(_labels(base_rows, uids, kind))
        print(f"\n  [{role}] {kind}   (positives {npos} / negatives {len(uids)-npos})")
        if b is None or f is None:
            print("    undefined: a class is absent from this cohort")
            report["endpoints"][kind] = {"undefined": True}
            continue
        print(f"    pan-European : {b:.3f}")
        print(f"    fine-tuned   : {f:.3f}")
        if lo is None:
            print(f"    delta        : {d:+.3f}  (CI unavailable)")
        else:
            print(f"    delta        : {d:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]"
                  f"   favours fine-tuned in {favour:.0%} of draws")
            if lo < 0 < hi:
                print("    -> interval spans zero: no difference detectable at this sample size.")
        report["endpoints"][kind] = {"baseline": b, "finetuned": f, "delta": d,
                                     "ci_low": lo, "ci_high": hi, "favour_finetuned": favour,
                                     "n_pos": npos, "n_neg": len(uids) - npos}

    print("\n  Macro AUROC is deliberately not reported as a ranking metric for these")
    print("  cohorts: benign support is 1-2 cases. See docs/EVALUATION_PITFALLS.md (E1).\n")

    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"  wrote {args.json_out}\n")


if __name__ == "__main__":
    main()
