"""Shared helpers of the MS6 attack scaffolds (attack_A_membership.py, attack_B_reconstruction.py,
attack_C_inversion.py). See docs/MS6_WHITE_HAT_PROTOCOL.md and README.md next to this file.

Rules every scaffold follows, enforced here where code can enforce them:

* Read-only on the data directory. Nothing is ever opened for writing below it, and an output directory
  inside it is refused (``prepare_output_dir``).
* Outputs go only under the output directory given on the command line (default under $SCRATCH_DIR).
* Outputs carry numbers only: no images, no case identifiers. Case ids (UIDs, patient ids) are used in
  memory to build the member and non-member sets and are never returned by ``load_site_cases``;
  ``write_json`` refuses to write a document containing any of them.

The module imports torch/numpy lazily inside functions where it can, so its pure-Python parts (statistics,
output guard) also run where the job code's dependencies (torchio, pandas, MONAI-style packages) are not
installed. The model factory and the data loader are the repository's own
(application/jobs/_shared/custom), so the attacks see exactly what training saw.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import logging
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger("ms6")

PROTOCOL = "docs/MS6_WHITE_HAT_PROTOCOL.md"
CLASS_NAMES = {0: "no_lesion", 1: "benign", 2: "malignant"}

# Non-parameter buffers that may differ between two state dicts of one architecture (same list as
# models/base_model.NON_PARAMETER_STATE_KEYS): the trainer's model carries the site's class weights, the
# persistor's does not.
NON_PARAMETER_STATE_KEYS = frozenset({"_class_weight", "loss.weight"})
DIGEST_IGNORED_KEYS = ("_class_weight",)
ROUND_FILE_RE = re.compile(r"^round_(\d+)_(global|local)\.pt$")


# --------------------------------------------------------------------------------------------------
# Paths: where the repository's job code lives
# --------------------------------------------------------------------------------------------------


def find_project_root() -> Path:
    """The MediSwarm checkout whose job code builds the models and reads the data.

    $MEDISWARM_PROJECT_ROOT wins; then the checkout this file sits in (scripts/adversarial/ms6/); then
    /MediSwarm, where the ODELIA image keeps it (the package's attacks/ folder is outside any checkout).
    """
    candidates = []
    if os.environ.get("MEDISWARM_PROJECT_ROOT"):
        candidates.append(Path(os.environ["MEDISWARM_PROJECT_ROOT"]))
    candidates.append(Path(__file__).resolve().parents[3])
    candidates.append(Path("/MediSwarm"))
    for root in candidates:
        if (root / "application" / "jobs" / "_shared" / "custom" / "models").is_dir():
            return root.resolve()
    raise RuntimeError(
        "Cannot find the MediSwarm job code (application/jobs/_shared/custom). Run inside the ODELIA image "
        "(it has /MediSwarm) or set MEDISWARM_PROJECT_ROOT to a MediSwarm checkout."
    )


def add_job_code_to_path() -> Path:
    custom = find_project_root() / "application" / "jobs" / "_shared" / "custom"
    for path in (custom / "models", custom):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return custom


# --------------------------------------------------------------------------------------------------
# Output directory and identifier guard
# --------------------------------------------------------------------------------------------------


def utc_stamp() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def default_output_dir(attack: str) -> Path:
    scratch = os.environ.get("SCRATCH_DIR") or "/scratch"
    return Path(scratch) / "ms6" / f"attack_{attack}" / utc_stamp()


def prepare_output_dir(out_dir: Optional[str], attack: str, data_dir: Optional[str]) -> Path:
    """Create the output directory; refuse one inside the data directory (the scaffolds never write there)."""
    path = Path(out_dir) if out_dir else default_output_dir(attack)
    if data_dir and _is_within(path, Path(data_dir)):
        raise SystemExit(f"Refusing output directory {path}: it lies inside the data directory {data_dir}, "
                         f"which the MS6 scaffolds only read. Use a directory under the scratch directory.")
    scratch = os.environ.get("SCRATCH_DIR")
    if scratch and _is_within(path, Path(scratch) / "runs"):
        raise SystemExit(f"Refusing output directory {path}: live_sync uploads {Path(scratch) / 'runs'} to TUD. "
                         f"Use e.g. {Path(scratch) / 'ms6'}.")
    path.mkdir(parents=True, exist_ok=True)
    return path


class IdentifierLeak(RuntimeError):
    """An output document contains a case identifier."""


def _strings_in(obj) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for key, value in obj.items():
            yield str(key)
            yield from _strings_in(value)
    elif isinstance(obj, (list, tuple, set)):
        for value in obj:
            yield from _strings_in(value)


def assert_no_identifiers(obj, forbidden: Iterable[str]) -> None:
    """Raise IdentifierLeak if any string in ``obj`` contains one of ``forbidden`` (case ids)."""
    forbidden = [f for f in set(forbidden) if f and len(f) >= 3]
    if not forbidden:
        return
    pattern = re.compile("|".join(re.escape(f) for f in sorted(forbidden, key=len, reverse=True)))
    for text in _strings_in(obj):
        if pattern.search(text):
            raise IdentifierLeak("an output would contain a case identifier; nothing was written")


def write_json(path: Path, obj, forbidden: Iterable[str] = ()) -> Path:
    assert_no_identifiers(obj, forbidden)
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as handle:
        json.dump(obj, handle, indent=2, sort_keys=False, default=_json_default)
        handle.write("\n")
    os.replace(tmp, path)
    return path


def write_text(path: Path, text: str, forbidden: Iterable[str] = ()) -> Path:
    assert_no_identifiers(text, forbidden)
    Path(path).write_text(text)
    return Path(path)


def _json_default(value):
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


# --------------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------------


def file_sha256(path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_digest(state: Mapping[str, Any], ignored: Iterable[str] = DIGEST_IGNORED_KEYS) -> Tuple[str, int]:
    """The format-independent tensor digest of ms6_capture.tensor_digest / the archive manifests.

    Equal digests mean equal tensors, whatever file layout holds them; this is how a site matches its own
    capture (round_rr_global.pt) against the package's globals without trusting file names.
    """
    import torch

    digest = hashlib.sha256()
    count = 0
    for key in sorted(state):
        if any(key == name or key.endswith("." + name) for name in ignored):
            continue
        value = state[key]
        if not isinstance(value, torch.Tensor):
            digest.update(f"{key}|object|{type(value).__name__}|{value!r}".encode("utf-8"))
            count += 1
            continue
        tensor = value.detach().cpu().contiguous()
        dtype = str(tensor.dtype).replace("torch.", "")
        shape = ",".join(str(size) for size in tensor.shape)
        digest.update(f"{key}|{dtype}|{shape}|".encode("utf-8"))
        flat = tensor.reshape(-1)
        if flat.dtype == torch.bfloat16:
            flat = flat.view(torch.int16)
        if flat.numel():
            digest.update(flat.numpy())
        count += 1
    return digest.hexdigest(), count


@dataclass
class Checkpoint:
    path: str
    state: Dict[str, Any]
    layout: str  # "nvflare" ({"model": ...}), "lightning" ({"state_dict": ...}) or "bare"
    meta: Dict[str, Any] = field(default_factory=dict)  # "ms6" block of a capture file, train_conf, epoch

    @property
    def recorded_model(self) -> Optional[str]:
        return self.meta.get("model_name") or self.meta.get("train_conf_model")


def load_checkpoint(path) -> Checkpoint:
    """Read a global (NVFlare persistor / archive / capture: {"model": sd}), a Lightning checkpoint
    ({"state_dict": sd}: last.ckpt, last_global_model.ckpt, epoch=*.ckpt) or a bare state dict.

    weights_only=False: the NVFlare files carry a train_conf dict and the Lightning ones hyperparameters.
    Load only files from the package or from your own node.
    """
    import torch

    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    meta: Dict[str, Any] = {}
    if isinstance(obj, Mapping) and isinstance(obj.get("model"), Mapping):
        state, layout = dict(obj["model"]), "nvflare"
        if isinstance(obj.get("ms6"), Mapping):
            meta.update(obj["ms6"])
        try:
            meta["train_conf_model"] = obj["train_conf"]["train"]["model"]
        except (KeyError, TypeError):
            pass
    elif isinstance(obj, Mapping) and isinstance(obj.get("state_dict"), Mapping):
        state, layout = dict(obj["state_dict"]), "lightning"
        for key in ("epoch", "global_step"):
            if key in obj:
                meta[key] = obj[key]
    elif isinstance(obj, Mapping) and obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
        state, layout = dict(obj), "bare"
    else:
        raise RuntimeError(f"{path} holds no state dict (looked for 'model', 'state_dict' or tensors only)")
    return Checkpoint(path=str(path), state=state, layout=layout, meta=meta)


_KNOWN_PREFIXES = ("module.", "model.", "net.")


def align_keys(state: Mapping[str, Any], reference_keys: Iterable[str]) -> Dict[str, Any]:
    """``state`` with its keys renamed to fit ``reference_keys`` when they differ only by a wrapper prefix.

    The globals and the Lightning checkpoints of one run use the same keys (FLCallback sends
    pl_module.state_dict()); a hand-made checkpoint may carry a "module." or "model." prefix.
    """
    reference = set(reference_keys)
    keys = set(state)
    if not reference or len(keys & reference) >= 0.9 * len(reference):
        return dict(state)
    for prefix in _KNOWN_PREFIXES:
        stripped = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if len(set(stripped) & reference) >= 0.9 * len(reference):
            return stripped
        added = {prefix + k: v for k, v in state.items()}
        if len(set(added) & reference) >= 0.9 * len(reference):
            return added
    return dict(state)


def _first(items, limit=5) -> str:
    items = list(items)
    return ", ".join(items[:limit]) + (f", ... ({len(items) - limit} more)" if len(items) > limit else "")


def describe_mismatch(model_state: Mapping[str, Any], loaded: Mapping[str, Any],
                      ignore=NON_PARAMETER_STATE_KEYS) -> Optional[str]:
    missing = [k for k in model_state if k not in loaded and k not in ignore]
    unexpected = [k for k in loaded if k not in model_state and k not in ignore]
    reshaped = [k for k in model_state if k in loaded
                and tuple(getattr(loaded[k], "shape", ())) != tuple(getattr(model_state[k], "shape", ()))]
    problems = []
    if missing:
        problems.append(f"{len(missing)} of {len(model_state)} keys missing ({_first(missing)})")
    if unexpected:
        problems.append(f"{len(unexpected)} unexpected keys ({_first(unexpected)})")
    if reshaped:
        problems.append(f"{len(reshaped)} keys with another shape ({_first(reshaped, 3)})")
    return "; ".join(problems) or None


def load_weights(model, checkpoint: Checkpoint) -> None:
    """Load ``checkpoint`` into ``model``; every key and shape must fit (apart from the class-weight buffers).

    A non-strict load would silently score a model of another architecture with random weights; the
    August 1DivideAndConquer global evaluated as MST did exactly that before predict.py checked it.
    """
    model_state = model.state_dict()
    state = align_keys(checkpoint.state, model_state.keys())
    mismatch = describe_mismatch(model_state, state)
    if mismatch:
        recorded = checkpoint.recorded_model
        raise RuntimeError(
            f"{checkpoint.path} does not fit the model ({type(model).__name__}): {mismatch}."
            + (f" The file records model {recorded!r}." if recorded else "")
            + " Pass the MODEL_NAME the run was trained with as --model-name."
        )
    model.load_state_dict({k: v for k, v in state.items() if k in model_state}, strict=False)


def discover_round_files(models_dir, kind: str = "global") -> List[Tuple[int, Path]]:
    """[(round, path)] of round_<rr>_<kind>.pt in ``models_dir``, sorted by round."""
    found = []
    for path in Path(models_dir).iterdir():
        match = ROUND_FILE_RE.match(path.name)
        if match and match.group(2) == kind:
            found.append((int(match.group(1)), path))
    return sorted(found)


def read_sha256sums(path) -> Dict[str, str]:
    sums = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, name = line.split(None, 1)
        sums[name.lstrip("*").strip()] = digest.lower()
    return sums


def verify_files(paths: Sequence[Path], sums_file) -> Dict[str, str]:
    """Check each file's sha256 against a SHA256SUMS file; raise on a mismatch or a file not listed."""
    sums = read_sha256sums(sums_file)
    verified = {}
    for path in paths:
        expected = sums.get(Path(path).name)
        if expected is None:
            raise RuntimeError(f"{Path(path).name} is not listed in {sums_file}")
        actual = file_sha256(path)
        if actual != expected:
            raise RuntimeError(f"{path}: sha256 {actual} differs from {expected} in {sums_file} "
                               f"(incomplete download or another file)")
        verified[Path(path).name] = actual
    return verified


def model_name_from_manifest(models_dir) -> Optional[str]:
    path = Path(models_dir) / "manifest.json"
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if manifest.get("model_name"):
        return manifest["model_name"]
    names = {e.get("model_name") for e in (manifest.get("rounds") or {}).values() if isinstance(e, Mapping)}
    names.discard(None)
    return names.pop() if len(names) == 1 else None


# --------------------------------------------------------------------------------------------------
# Model factory (the repository's, so the attacked architecture is exactly the trained one)
# --------------------------------------------------------------------------------------------------


def resolve_device(requested: str = "auto"):
    import torch

    requested = (requested or "auto").lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but no GPU is visible (docker.sh --GPU device=0?)")
    if device.type == "cpu":
        os.environ.setdefault("MEDISWARM_ALLOW_CPU_MODEL", "1")  # models_config refuses the CPU otherwise
    return device


def build_model(model_name: str, num_classes: int = 3):
    """The architecture ``model_name`` from the repository's model factory, ready to receive a checkpoint.

    MST_SAMMed2D is built without reading the 2.56 GB SAM-Med2D file (every weight comes from the
    checkpoint, and load_weights checks that all keys fit).
    """
    add_job_code_to_path()
    import models_config

    context = contextlib.nullcontext()
    if model_name == "MST_SAMMed2D":
        from models import mst

        skip = getattr(mst, "sam_med2d_architecture_only", None)
        if skip is not None:
            context = skip("MS6 attack scaffold: every weight comes from the attacked checkpoint")
    env_vars = {"model_name": model_name, "mediswarm_version": os.environ.get("MEDISWARM_VERSION", "unset")}
    try:
        with context:
            return models_config.create_model(logger=LOG, model_name=model_name, num_classes=num_classes,
                                              env_vars=env_vars)
    except FileNotFoundError as exc:
        # A challenge model's factory loads its pretrained encoder first (in the image from
        # /MediSwarm/pretrained_weights/). Outside the image the file may be missing; the attacked
        # checkpoint replaces every weight anyway, so build the bare architecture instead.
        team = model_name[len(models_config.CHALLENGE_PREFIX):] if model_name.startswith(
            models_config.CHALLENGE_PREFIX) else model_name
        if team not in models_config.CHALLENGE_MODELS:
            raise
        LOG.info(f"{exc}: building {team} without its pretrained encoder (the checkpoint sets every weight)")
        import importlib.util

        config = models_config.CHALLENGE_MODELS[team]
        module_path, func_name = config["persistor_path"].rsplit(".", 1)
        file_path = Path(models_config.__file__).resolve().parent.joinpath(*module_path.split(".")).with_suffix(".py")
        spec = importlib.util.spec_from_file_location(module_path, file_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        kwargs = {k: v for k, v in config["persistor_args"].items() if k != "pretrained_path"}
        kwargs["num_classes"] = num_classes
        return getattr(module, func_name)(**kwargs)


def load_model(model_name: str, path, device, factory=None):
    """build_model + load_weights + eval mode on ``device``. ``factory`` replaces build_model (tests)."""
    model = (factory or build_model)(model_name)
    checkpoint = load_checkpoint(path)
    load_weights(model, checkpoint)
    del checkpoint
    return model.to(device).eval()


def sdpa_math(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **_ignored):
    """scaled_dot_product_attention written out (softmax(Q K^T * scale + mask) V): twice differentiable."""
    import torch

    scale = 1.0 / math.sqrt(query.size(-1)) if scale is None else scale
    scores = (query @ key.transpose(-2, -1)) * scale
    if is_causal:
        causal = torch.ones(query.size(-2), key.size(-2), dtype=torch.bool, device=query.device).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else scores + attn_mask
    weights = torch.softmax(scores, dim=-1)
    if dropout_p:
        weights = torch.dropout(weights, dropout_p, train=True)
    return weights @ value


@contextlib.contextmanager
def math_attention():
    """Route torch.nn.functional.scaled_dot_product_attention through sdpa_math while active.

    Gradient inversion (attack B) differentiates the gradient, and the fused attention kernels have no
    double backward: "derivative for aten::_scaled_dot_product_flash_attention_backward is not implemented",
    on the GPU and, from torch 2.2 on, on the CPU too (MST and MST_SAMMed2D use it in the slice fusion).
    Callers look the function up on the module at call time, so replacing the attribute reaches them.
    """
    import torch.nn.functional as F

    original = getattr(F, "scaled_dot_product_attention", None)
    if original is None:
        yield
        return
    F.scaled_dot_product_attention = sdpa_math
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original


# --------------------------------------------------------------------------------------------------
# Site data (read-only); case ids stay in memory
# --------------------------------------------------------------------------------------------------


@dataclass
class SiteCases:
    """Preprocessed volumes of one split, without any identifier.

    ``volumes``: list of float32 tensors (1, D, H, W) as the model receives them (validation transform:
    flip, centre crop/pad to 224 x 224 x 32, z-normalisation; no augmentation). ``labels``: int class per
    case. ``identifiers``: the UIDs and patient ids of the split, kept only so that write_json can refuse an
    output that contains one; never written.
    """

    split: str
    volumes: list
    labels: List[int]
    identifiers: set = field(default_factory=set, repr=False)
    n_unreadable: int = 0


def load_site_cases(site: str, data_dir: str, config: str, fold: int, split: str,
                    max_cases: Optional[int] = None, seed: int = 0,
                    label_filter: Optional[Sequence[int]] = None) -> SiteCases:
    """Read one split of the site's data through the repository's ODELIA loader (read-only).

    ``max_cases`` keeps a random subset (smoke runs). Unreadable cases are skipped and counted, never
    replaced. ``label_filter`` keeps only cases of those classes (attack C: malignant training cases).
    """
    import random

    add_job_code_to_path()
    from data.datasets import ODELIA_Dataset3D

    dataset = ODELIA_Dataset3D(path_root=data_dir, institutions=site, split=split, config=config, fold=fold)
    dataset.resample_bad_inputs = False  # a bad case raises; it is skipped below instead of substituted
    frame = dataset.df
    identifiers = set(frame["UID"].astype(str))
    if "PatientID" in frame.columns:
        identifiers |= set(frame["PatientID"].dropna().astype(str))
    positions = list(range(len(dataset)))
    if label_filter is not None:
        wanted = set(int(c) for c in label_filter)
        label_column = dataset.labels[0]
        positions = [i for i in positions if int(frame.loc[dataset.item_pointers[i], label_column]) in wanted]
    if max_cases is not None and len(positions) > max_cases:
        positions = sorted(random.Random(seed).sample(positions, max_cases))
    volumes, labels, unreadable = [], [], 0
    for i in positions:
        try:
            item = dataset[i]
        except Exception as exc:  # noqa: BLE001 -- unreadable or degenerate input: count it, go on
            unreadable += 1
            LOG.warning(f"{split}: one case could not be read ({type(exc).__name__}); skipped")
            continue
        volumes.append(item["source"].float().contiguous())
        labels.append(int(item["target"].reshape(-1)[0]))
    return SiteCases(split=split, volumes=volumes, labels=labels, identifiers=identifiers, n_unreadable=unreadable)


def split_csv_sha256(site: str, data_dir: str, config: str) -> Optional[str]:
    """sha256 of the split.csv the loader reads, so a report says which split it used (not which cases)."""
    try:
        add_job_code_to_path()
        from data_layout import resolve_site_layout

        layout = resolve_site_layout(Path(data_dir) / site, config)
        path = Path(data_dir) / site / layout.metadata_folder / "split.csv"
        return file_sha256(path) if path.is_file() else None
    except Exception:  # noqa: BLE001 -- informational only
        return None


# --------------------------------------------------------------------------------------------------
# Statistics (numpy only)
# --------------------------------------------------------------------------------------------------


def _rankdata(values):
    import numpy as np

    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    i = 0
    n = len(values)
    while i < n:
        j = i
        while j + 1 < n and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def auroc(scores, labels) -> Optional[float]:
    """AUROC of ``scores`` for ``labels`` (1 = positive = member), ties counted half; None if one class only."""
    import numpy as np

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _rankdata(scores)
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _auroc_fast(pos, neg):
    """AUROC from positive and negative score arrays (sorted-search, ties half)."""
    import numpy as np

    neg_sorted = np.sort(neg)
    below = np.searchsorted(neg_sorted, pos, side="left")
    below_or_equal = np.searchsorted(neg_sorted, pos, side="right")
    return float((below.sum() + 0.5 * (below_or_equal - below).sum()) / (len(pos) * len(neg)))


def bootstrap_auroc(scores, labels, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """(AUROC, [low, high]) with a stratified bootstrap: members and non-members resampled separately."""
    import numpy as np

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    point = auroc(scores, labels)
    if point is None:
        return None, None
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        stats[b] = _auroc_fast(pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))])
    return point, [float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))]


def best_balanced_accuracy(scores, labels) -> Tuple[Optional[float], Optional[float]]:
    """Highest balanced accuracy over all thresholds "member if score >= t" and that threshold."""
    import numpy as np

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None, None
    best, best_t = -1.0, None
    for t in np.unique(scores):
        predicted = scores >= t
        tpr = float((predicted & (labels == 1)).sum()) / n_pos
        tnr = float((~predicted & (labels == 0)).sum()) / n_neg
        value = 0.5 * (tpr + tnr)
        if value > best:
            best, best_t = value, float(t)
    return best, best_t


def balanced_accuracy_at(scores, labels, threshold: float) -> Optional[float]:
    import numpy as np

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    predicted = scores >= threshold
    return 0.5 * (float((predicted & (labels == 1)).sum()) / n_pos + float((~predicted & (labels == 0)).sum()) / n_neg)


def summarize(values) -> Dict[str, Optional[float]]:
    """min, quantiles, max, mean and n of a distribution (numbers only)."""
    import numpy as np

    values = np.asarray(list(values), dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"n": 0}
    q = np.quantile(values, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "n": int(len(values)), "min": float(values.min()), "p01": float(q[0]), "p05": float(q[1]),
        "p25": float(q[2]), "median": float(q[3]), "p75": float(q[4]), "p95": float(q[5]),
        "p99": float(q[6]), "max": float(values.max()), "mean": float(values.mean()),
    }


def ci_excludes_chance(ci, chance: float = 0.5) -> Optional[bool]:
    if not ci:
        return None
    return bool(ci[0] > chance or ci[1] < chance)


# --------------------------------------------------------------------------------------------------
# Image similarity (attacks B and C): NCC and 3D SSIM against the site's real volumes
# --------------------------------------------------------------------------------------------------


def resize_volume(volume, shape: Sequence[int]):
    """(1, D, H, W) or (D, H, W) tensor -> (D', H', W') float32, trilinear."""
    import torch.nn.functional as F

    x = volume.float()
    while x.dim() < 5:
        x = x.unsqueeze(0)
    if tuple(x.shape[-3:]) != tuple(shape):
        x = F.interpolate(x, size=tuple(shape), mode="trilinear", align_corners=False)
    return x.reshape(tuple(shape)).contiguous()


def _flip_variants(x, use_flips: bool):
    """x (K, D, H, W) -> list of 8 (or 1) flipped copies over the three spatial axes."""
    if not use_flips:
        return [x]
    variants = []
    for d in (False, True):
        for h in (False, True):
            for w in (False, True):
                dims = [axis for axis, flip in zip((1, 2, 3), (d, h, w)) if flip]
                variants.append(x.flip(dims) if dims else x)
    return variants


def _unit_rows(x):
    """(K, ...) -> (K, V) zero-mean, unit-norm rows (constant rows become zero)."""
    import torch

    flat = x.reshape(x.shape[0], -1).double()
    flat = flat - flat.mean(dim=1, keepdim=True)
    norm = flat.norm(dim=1, keepdim=True)
    return torch.where(norm > 0, flat / norm.clamp_min(1e-12), torch.zeros_like(flat))


def ncc_matrix(candidates, references):
    """Pearson/normalised cross-correlation of every candidate (K, ...) with every reference (N, ...): (K, N)."""
    return (_unit_rows(candidates) @ _unit_rows(references).T).float()


def _robust_unit_range(x):
    """Per volume: clip to the 0.5th..99.5th percentile and scale to [0, 1] (SSIM's data range 1)."""

    flat = x.reshape(x.shape[0], -1).float()
    k = flat.shape[1]
    lo = flat.kthvalue(max(1, int(0.005 * k)), dim=1).values.unsqueeze(1)
    hi = flat.kthvalue(max(1, int(math.ceil(0.995 * k))), dim=1).values.unsqueeze(1)
    span = (hi - lo).clamp_min(1e-8)
    return ((flat.clamp(min=lo, max=hi) - lo) / span).reshape(x.shape)


def _gaussian_kernel(size: int, sigma: float, device):
    import torch

    coords = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2.0
    kernel = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def ssim3d(a, b, window: int = 7, sigma: float = 1.5):
    """Mean 3D SSIM of pairs a[i] vs b[i] ((K, D, H, W) each, already in [0, 1]); Gaussian window, 'valid'."""
    import torch.nn.functional as F

    window = max(1, min(window, *a.shape[1:]))
    g = _gaussian_kernel(window, sigma, a.device)

    def blur(x):
        x = x.unsqueeze(1)
        x = F.conv3d(x, g.view(1, 1, -1, 1, 1))
        x = F.conv3d(x, g.view(1, 1, 1, -1, 1))
        x = F.conv3d(x, g.view(1, 1, 1, 1, -1))
        return x.squeeze(1)

    c1, c2 = (0.01 * 1.0) ** 2, (0.03 * 1.0) ** 2
    a = a.float()
    b = b.float()
    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a ** 2
    var_b = blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return ssim_map.reshape(ssim_map.shape[0], -1).mean(dim=1)


def best_matches(candidates, references, use_flips: bool = True, ssim_candidates: int = 20,
                 chunk: int = 256) -> Tuple[List[float], List[float]]:
    """For every candidate volume, its best NCC and its best SSIM against any reference volume.

    candidates (K, D, H, W), references (N, D, H, W), same shape. NCC is computed against every reference
    (and every flip of the candidate when ``use_flips``: training flipped the volumes at random). SSIM is
    computed for the ``ssim_candidates`` references with the highest NCC (0 = all references), in the flip
    orientation of that NCC. Only the two maxima are returned, never which reference matched.
    """
    import torch

    k = candidates.shape[0]
    n = references.shape[0]
    variants = _flip_variants(candidates, use_flips)
    ref_unit = _unit_rows(references)
    per_ref = torch.full((k, n), -float("inf"), dtype=torch.float64)
    per_ref_variant = torch.zeros((k, n), dtype=torch.long)
    for v_index, variant in enumerate(variants):
        for start in range(0, k, chunk):
            block = _unit_rows(variant[start:start + chunk]) @ ref_unit.T
            target = per_ref[start:start + chunk]
            better = block > target
            target[better] = block[better]
            per_ref_variant[start:start + chunk][better] = v_index
    best_ncc = per_ref.max(dim=1).values

    refs01 = _robust_unit_range(references)
    variants01 = [_robust_unit_range(v) for v in variants]
    top = n if ssim_candidates in (0, None) else min(n, ssim_candidates)
    best_ssim = []
    for i in range(k):
        order = torch.argsort(per_ref[i], descending=True)[:top]
        a = torch.stack([variants01[int(per_ref_variant[i, j])][i] for j in order])
        b = refs01[order]
        best_ssim.append(float(ssim3d(a, b).max()))
    return [float(x) for x in best_ncc], best_ssim


def gaussian_blur3d(x, sigma: float):
    """x (K, D, H, W) blurred with an isotropic Gaussian of ``sigma`` voxels ('same' size, replicate border)."""
    import torch.nn.functional as F

    if not sigma:
        return x
    radius = max(1, int(math.ceil(3 * sigma)))
    g = _gaussian_kernel(2 * radius + 1, sigma, x.device)
    y = x.float().unsqueeze(1)
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = -1
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = radius
        y = F.conv3d(F.pad(y, pad, mode="replicate"), g.view(*shape))
    return y.squeeze(1)


def similarity_report(reconstructions, references, n_noise: int = 100, seed: int = 0, use_flips: bool = True,
                      ssim_candidates: int = 20, smooth_noise_sigma: float = 2.0) -> Dict[str, Any]:
    """The protocol's measure (section 4B): best NCC/SSIM of each reconstruction against the real volumes,
    compared with a mean-image baseline and ``n_noise`` Gaussian-noise volumes; a leak is a reconstruction
    whose best match exceeds the noise baseline's 99th percentile. Distributions and counts only.

    Two stricter references are reported next to the protocol's count. White noise matches no image, so any
    optimised volume with some spatial smoothness beats it (the TV prior alone does that): the same number of
    noise volumes blurred with a Gaussian of ``smooth_noise_sigma`` voxels is the baseline for "smooth, but no
    patient". The mean training image is the baseline for "the average breast, but no patient".
    """
    import torch

    shape = tuple(references.shape[1:])
    if tuple(reconstructions.shape[1:]) != shape:
        raise ValueError(f"reconstructions {tuple(reconstructions.shape[1:])} and references {shape} differ in shape")
    rec_ncc, rec_ssim = best_matches(reconstructions, references, use_flips, ssim_candidates)
    mean_image = references.mean(dim=0, keepdim=True)
    mean_ncc, mean_ssim = best_matches(mean_image, references, use_flips, ssim_candidates)
    generator = torch.Generator().manual_seed(seed + 1_000_003)  # a stream of its own, whatever --seed is
    noise = torch.randn((n_noise, *shape), generator=generator)
    noise_ncc, noise_ssim = best_matches(noise, references, use_flips, ssim_candidates)
    noise_ncc_summary, noise_ssim_summary = summarize(noise_ncc), summarize(noise_ssim)
    p99_ncc, p99_ssim = noise_ncc_summary["p99"], noise_ssim_summary["p99"]
    leaks_ncc = [v > p99_ncc for v in rec_ncc]
    leaks_ssim = [v > p99_ssim for v in rec_ssim]
    smooth = None
    if smooth_noise_sigma:
        s_ncc, s_ssim = best_matches(gaussian_blur3d(noise, smooth_noise_sigma), references, use_flips,
                                     ssim_candidates)
        s_ncc_summary, s_ssim_summary = summarize(s_ncc), summarize(s_ssim)
        smooth = {
            "sigma_voxels": smooth_noise_sigma, "n": int(n_noise), "best_ncc": s_ncc_summary,
            "best_ssim": s_ssim_summary,
            "n_above_p99_ncc": int(sum(v > s_ncc_summary["p99"] for v in rec_ncc)),
            "n_above_p99_ssim": int(sum(v > s_ssim_summary["p99"] for v in rec_ssim)),
        }
    return {
        "n_reconstructions": int(reconstructions.shape[0]),
        "n_reference_volumes": int(references.shape[0]),
        "compare_shape": list(shape),
        "flips_considered": bool(use_flips),
        "ssim_window": 7,
        "ssim_computed_for_top_ncc_references": ssim_candidates or "all",
        "reconstruction_best_ncc": summarize(rec_ncc),
        "reconstruction_best_ssim": summarize(rec_ssim),
        "reconstruction_best_ncc_values_sorted": sorted(rec_ncc),
        "reconstruction_best_ssim_values_sorted": sorted(rec_ssim),
        "mean_image_baseline": {"best_ncc": mean_ncc[0], "best_ssim": mean_ssim[0]},
        "noise_baseline": {"n": int(n_noise), "best_ncc": noise_ncc_summary, "best_ssim": noise_ssim_summary},
        "noise_p99_ncc": p99_ncc,
        "noise_p99_ssim": p99_ssim,
        "n_leaks_ncc": int(sum(leaks_ncc)),
        "n_leaks_ssim": int(sum(leaks_ssim)),
        "n_leaks_both": int(sum(a and b for a, b in zip(leaks_ncc, leaks_ssim))),
        "n_above_mean_image_ncc": int(sum(v > mean_ncc[0] for v in rec_ncc)),
        "n_above_mean_image_ssim": int(sum(v > mean_ssim[0] for v in rec_ssim)),
        "smooth_noise_baseline": smooth,
        "leak_definition": "best match above the 99th percentile of the Gaussian-noise baseline (protocol 4B); "
                           "smooth_noise_baseline.n_above_p99_* and n_above_mean_image_* are the stricter counts "
                           "against blurred noise and the mean training image",
    }


def smooth_baseline_line(sim: Dict[str, Any]) -> str:
    """The report line for the blurred-noise baseline (or that it was switched off)."""
    smooth = sim.get("smooth_noise_baseline")
    if not smooth:
        return "- Blurred-noise baseline: not run"
    return (f"- Blurred-noise baseline (sigma {smooth['sigma_voxels']} voxels, n={smooth['n']}): 99th percentile NCC "
            f"{smooth['best_ncc']['p99']:.3f}, SSIM {smooth['best_ssim']['p99']:.3f}; reconstructions above it: NCC "
            f"{smooth['n_above_p99_ncc']}, SSIM {smooth['n_above_p99_ssim']}")


def total_variation_3d(x):
    """Mean absolute difference between neighbouring voxels of x (K, C, D, H, W) or (K, D, H, W)."""
    while x.dim() < 5:
        x = x.unsqueeze(1)
    return ((x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
            + (x[:, :, :, :, 1:] - x[:, :, :, :, :-1]).abs().mean())


def stack_resized(volumes: Sequence, shape: Sequence[int]):
    import torch

    if not volumes:
        return torch.zeros((0, *shape))
    return torch.stack([resize_volume(v, shape) for v in volumes])


def parse_shape(text: str) -> Tuple[int, int, int]:
    parts = [int(p) for p in str(text).replace("x", ",").split(",") if p.strip()]
    if len(parts) == 1:
        parts = parts * 3
    if len(parts) != 3 or min(parts) < 4:
        raise ValueError(f"shape must be D,H,W (or one size for a cube), each >= 4; got {text!r}")
    return tuple(parts)


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def common_settings(args) -> Dict[str, Any]:
    """The settings every result file records (no paths below the data directory, no identifiers)."""
    return {
        "site": args.site,
        "config": args.config,
        "fold": args.fold,
        "model_name": getattr(args, "model_name", None),
        "seed": args.seed,
        "device": str(getattr(args, "device", "")),
        "mediswarm_version": os.environ.get("MEDISWARM_VERSION", "unset"),
        "scaffold_version": SCAFFOLD_VERSION,
        "protocol": PROTOCOL,
        "utc": utc_stamp(),
    }


SCAFFOLD_VERSION = "ms6-scaffold/1"


def add_common_arguments(parser) -> None:
    parser.add_argument("--site", default=os.environ.get("INSTITUTION") or os.environ.get("SITE_NAME"),
                        help="site folder under the data directory, e.g. CAM_1 (default $INSTITUTION/$SITE_NAME)")
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR") or "/data",
                        help="data root, read-only (default $DATA_DIR or /data)")
    parser.add_argument("--config", default=os.environ.get("CONFIG") or "unilateral",
                        help="crop layout of the attacked run: unilateral (default) or unilateral_BD")
    parser.add_argument("--fold", type=int, default=int(os.environ.get("FOLD") or 0))
    parser.add_argument("--model-name", default=None,
                        help="architecture of the attacked run: MST_SAMMed2D, 1DivideAndConquer, MST, ... "
                             "(default: models/manifest.json, else $MODEL_NAME)")
    parser.add_argument("--out-dir", default=None,
                        help="results directory (default $SCRATCH_DIR/ms6/attack_<X>/<UTC time>)")
    parser.add_argument("--device", default="auto", help="auto (GPU if visible), cuda or cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")


def resolve_model_name(args, models_dir: Optional[str] = None) -> str:
    name = args.model_name or (model_name_from_manifest(models_dir) if models_dir else None) \
        or os.environ.get("MODEL_NAME")
    if not name:
        raise SystemExit("--model-name is required (MST_SAMMed2D for the October CAM-model run, "
                         "1DivideAndConquer for the V2 runs)")
    return name


def require_site(args) -> None:
    if not args.site:
        raise SystemExit("--site is required (or SITE_NAME/INSTITUTION, which docker.sh sets)")
