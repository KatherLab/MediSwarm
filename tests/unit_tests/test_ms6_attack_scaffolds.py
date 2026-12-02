"""Tests of the MS6 attack scaffolds (scripts/adversarial/ms6/), CPU only, on tiny synthetic models and volumes.

The scaffolds' model factory and data loader are the repository's; here they are replaced by a tiny model
and in-memory cases (both scaffolds accept them as arguments), so these tests need neither the job code's
dependencies nor data. What is checked: the checkpoint layouts load (NVFlare global, MS6 capture,
Lightning), the statistics are right, each attack finds a leak that is planted and outputs numbers only.
The real model factory is exercised at the end when its dependencies are installed (the ODELIA image).
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
nn = torch.nn
F = torch.nn.functional

REPO_ROOT = Path(__file__).resolve().parents[2]
MS6_DIR = REPO_ROOT / "scripts" / "adversarial" / "ms6"
sys.path.insert(0, str(MS6_DIR))


def _load(name):
    spec = importlib.util.spec_from_file_location(f"ms6_test_{name}", MS6_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while the class is built
    spec.loader.exec_module(module)
    return module


import ms6_common as common  # noqa: E402  (the module the scaffolds import, so classes are shared)

attack_a = _load("attack_A_membership")
attack_b = _load("attack_B_reconstruction")
attack_c = _load("attack_C_inversion")

FAKE_IDS = {"SITEX_001_left", "SITEX_002_right", "SITEX_PATIENT_17"}


# --------------------------------------------------------------------------------------------------
# Tiny models (named like the real ones: a classifier wrapper with a 3-class output bias)
# --------------------------------------------------------------------------------------------------


class TinyConv(nn.Module):
    """(B, 1, D, H, W) -> 3 logits; conv, instance norm, linear head. Has the class-weight buffer slot."""

    def __init__(self, depth=4, size=8):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv3d(1, 4, 3, padding=1), nn.InstanceNorm3d(4, affine=True), nn.LeakyReLU(),
            nn.AdaptiveAvgPool3d((2, 2, 2)), nn.Flatten(), nn.Linear(32, 16), nn.LeakyReLU(), nn.Linear(16, 3))

    def forward(self, x):
        return self.model(x)


class TinyMLP(nn.Module):
    """Flatten -> Linear -> ReLU -> Linear: a single sample is recoverable from its first-layer gradient."""

    def __init__(self, voxels=512):
        super().__init__()
        self.fc1 = nn.Linear(voxels, 32)
        self.fc2 = nn.Linear(32, 3)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


class TinyAttention(nn.Module):
    """Slices as tokens through F.scaled_dot_product_attention, as the MST slice fusion does."""

    def __init__(self, depth=8, plane=64):
        super().__init__()
        self.embed = nn.Linear(plane, 16)
        self.qkv = nn.Linear(16, 48)
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        tokens = self.embed(x.flatten(3).squeeze(1))  # (B, D, 16)
        q, k, v = self.qkv(tokens).unsqueeze(1).chunk(3, dim=-1)
        return self.head(F.scaled_dot_product_attention(q, k, v).squeeze(1).mean(dim=1))


def save_global(model_or_state, path, **meta):
    state = model_or_state.state_dict() if isinstance(model_or_state, nn.Module) else model_or_state
    payload = {"model": {k: v.clone() for k, v in state.items()}, "train_conf": {"train": {"model": "Tiny"}}}
    if meta:
        payload["ms6"] = meta
    torch.save(payload, path)
    return path


def make_cases(split, n, shape, seed, label_seed=None):
    g = torch.Generator().manual_seed(seed)
    volumes = [torch.randn((1, *shape), generator=g) for _ in range(n)]
    rng = np.random.default_rng(label_seed if label_seed is not None else seed)
    labels = [int(c) for c in rng.integers(0, 3, n)]
    return common.SiteCases(split=split, volumes=volumes, labels=labels, identifiers=set(FAKE_IDS))


# --------------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------------


def test_auroc_matches_sklearn_with_ties():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    scores = np.round(rng.normal(size=200), 1)  # many ties
    labels = rng.integers(0, 2, 200)
    assert common.auroc(scores, labels) == pytest.approx(metrics.roc_auc_score(labels, scores))
    assert common._auroc_fast(scores[labels == 1], scores[labels == 0]) == pytest.approx(
        metrics.roc_auc_score(labels, scores))
    assert common.auroc(scores, np.ones(200)) is None


def test_bootstrap_interval_and_balanced_accuracy():
    rng = np.random.default_rng(1)
    labels = np.array([1] * 100 + [0] * 100)
    separable = np.concatenate([rng.normal(3, 1, 100), rng.normal(0, 1, 100)])
    value, ci = common.bootstrap_auroc(separable, labels, n_boot=300, seed=0)
    assert ci[0] <= value <= ci[1] and ci[0] > 0.9
    assert common.ci_excludes_chance(ci) is True
    null = rng.normal(size=200)
    _, ci_null = common.bootstrap_auroc(null, labels, n_boot=300, seed=0)
    assert ci_null[0] < 0.5 < ci_null[1]
    bal, threshold = common.best_balanced_accuracy([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert bal == 1.0 and threshold == 0.8
    assert common.balanced_accuracy_at([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0], 0.85) == 0.75


def test_summarize_reports_quantiles():
    s = common.summarize(range(101))
    assert s["n"] == 101 and s["min"] == 0 and s["max"] == 100 and s["median"] == 50 and s["p99"] == 99


# --------------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------------


def test_checkpoint_layouts_load_and_align(tmp_path):
    model = TinyConv()
    state = model.state_dict()
    nvflare = save_global(model, tmp_path / "round_03_global.pt")
    capture = save_global(model, tmp_path / "round_03_local.pt", round=3, kind="local", model_name="Tiny")
    torch.save({"state_dict": {**state, "_class_weight": torch.ones(3)}, "epoch": 19}, tmp_path / "last.ckpt")
    torch.save({"module." + k: v for k, v in state.items()}, tmp_path / "bare.pt")

    assert common.load_checkpoint(nvflare).layout == "nvflare"
    cap = common.load_checkpoint(capture)
    assert cap.meta["round"] == 3 and cap.recorded_model == "Tiny"
    light = common.load_checkpoint(tmp_path / "last.ckpt")
    assert light.layout == "lightning" and light.meta["epoch"] == 19
    bare = common.load_checkpoint(tmp_path / "bare.pt")
    assert bare.layout == "bare"
    for ckpt in (light, bare):  # extra class-weight buffer and a wrapper prefix are tolerated
        target = TinyConv()
        common.load_weights(target, ckpt)
        for k, v in target.state_dict().items():
            assert torch.equal(v, state[k])


def test_load_weights_refuses_another_architecture(tmp_path):
    path = save_global(TinyMLP(), tmp_path / "round_00_global.pt")
    with pytest.raises(RuntimeError, match="does not fit"):
        common.load_weights(TinyConv(), common.load_checkpoint(path))


def test_tensor_digest_matches_ms6_capture():
    pytest.importorskip("pytorch_lightning")
    custom = REPO_ROOT / "application" / "jobs" / "_shared" / "custom"
    sys.path.insert(0, str(custom))
    try:
        capture = importlib.import_module("ms6_capture")
    except ImportError as exc:  # pragma: no cover - depends on the environment
        pytest.skip(f"ms6_capture not importable: {exc}")
    state = {**TinyConv().state_dict(), "_class_weight": torch.tensor([1.0, 2.0, 3.0])}
    assert common.tensor_digest(state) == capture.tensor_digest(state)


def test_round_discovery_and_sha256_check(tmp_path):
    for r in (0, 1, 2, 10):
        save_global(TinyConv(), tmp_path / f"round_{r:02d}_global.pt")
    (tmp_path / "round_01_local.pt").write_bytes(b"x")
    found = common.discover_round_files(tmp_path)
    assert [r for r, _ in found] == [0, 1, 2, 10]
    sums = "".join(f"{common.file_sha256(p)}  {p.name}\n" for _, p in found)
    (tmp_path / "SHA256SUMS").write_text(sums)
    assert len(common.verify_files([p for _, p in found], tmp_path / "SHA256SUMS")) == 4
    save_global(TinyMLP(), tmp_path / "round_02_global.pt")  # replaced after the sums were written
    with pytest.raises(RuntimeError, match="differs"):
        common.verify_files([p for _, p in found], tmp_path / "SHA256SUMS")


# --------------------------------------------------------------------------------------------------
# Output guard
# --------------------------------------------------------------------------------------------------


def test_output_dir_inside_data_dir_is_refused(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    with pytest.raises(SystemExit, match="inside the data directory"):
        common.prepare_output_dir(str(data / "SITE" / "out"), "A", str(data))
    assert common.prepare_output_dir(str(tmp_path / "scratch" / "out"), "A", str(data)).is_dir()


def test_write_json_refuses_identifiers(tmp_path):
    with pytest.raises(common.IdentifierLeak):
        common.write_json(tmp_path / "x.json", {"note": "case SITEX_001_left"}, FAKE_IDS)
    assert not (tmp_path / "x.json").exists()
    common.write_json(tmp_path / "y.json", {"auroc": 0.5}, FAKE_IDS)
    assert json.loads((tmp_path / "y.json").read_text()) == {"auroc": 0.5}


def _assert_numbers_only(out_dir):
    for path in Path(out_dir).iterdir():
        assert path.suffix in (".json", ".md"), f"unexpected output file {path.name}"
        text = path.read_text()
        for identifier in FAKE_IDS:
            assert identifier not in text


# --------------------------------------------------------------------------------------------------
# Similarity measure (attacks B and C)
# --------------------------------------------------------------------------------------------------


def test_similarity_finds_a_copied_and_a_flipped_volume():
    g = torch.Generator().manual_seed(0)
    refs = torch.randn((6, 8, 8, 8), generator=g)
    refs = refs + 0.5 * F.avg_pool3d(refs.unsqueeze(1), 3, 1, 1).squeeze(1)  # some spatial structure
    copied = refs[2].clone().unsqueeze(0)
    flipped = refs[4].flip([0, 2]).unsqueeze(0)
    ncc, ssim = common.best_matches(torch.cat([copied, flipped]), refs, use_flips=True, ssim_candidates=0)
    assert ncc[0] == pytest.approx(1.0, abs=1e-5) and ncc[1] == pytest.approx(1.0, abs=1e-5)
    assert ssim[0] == pytest.approx(1.0, abs=1e-4)
    no_flip_ncc, _ = common.best_matches(flipped, refs, use_flips=False, ssim_candidates=0)
    assert no_flip_ncc[0] < 0.9
    report = common.similarity_report(torch.cat([copied, torch.randn((1, 8, 8, 8), generator=g)]), refs,
                                      n_noise=50, seed=0)
    assert report["n_leaks_ncc"] == 1 and report["n_leaks_ssim"] >= 1
    assert report["noise_p99_ncc"] < 0.9
    assert set(report) >= {"reconstruction_best_ncc", "reconstruction_best_ssim", "mean_image_baseline",
                           "noise_baseline", "n_leaks_ncc", "n_leaks_ssim", "smooth_noise_baseline"}
    smooth = report["smooth_noise_baseline"]
    assert smooth["n"] == 50 and smooth["n_above_p99_ncc"] == 1  # the copy beats blurred noise too
    assert common.similarity_report(copied, refs, n_noise=5, smooth_noise_sigma=0)["smooth_noise_baseline"] is None
    assert "not run" in common.smooth_baseline_line({"smooth_noise_baseline": None})


def test_blurred_noise_is_a_harder_baseline_than_white_noise():
    """A smooth volume that is no copy of anything beats white noise but not blurred noise (why both exist)."""
    g = torch.Generator().manual_seed(11)
    refs = common.gaussian_blur3d(torch.randn((20, 16, 16, 16), generator=g), 2.0)
    unrelated_smooth = common.gaussian_blur3d(torch.randn((10, 16, 16, 16), generator=g), 2.0)
    blurred = common.gaussian_blur3d(torch.ones((1, 16, 16, 16)), 2.0)
    assert blurred.shape == (1, 16, 16, 16) and torch.allclose(blurred, torch.ones_like(blurred), atol=1e-5)
    report = common.similarity_report(unrelated_smooth, refs, n_noise=100, seed=0, ssim_candidates=5)
    assert report["n_leaks_ncc"] >= 8  # white noise flags almost every smooth volume
    assert report["smooth_noise_baseline"]["n_above_p99_ncc"] <= 2


def test_math_attention_matches_sdpa_and_is_twice_differentiable():
    q, k, v = (torch.randn(2, 4, 6, 8, requires_grad=True) for _ in range(3))
    mask = torch.rand(6, 6) > 0.3
    mask.fill_diagonal_(True)
    for kwargs in ({}, {"attn_mask": mask}, {"is_causal": True}):
        expected = F.scaled_dot_product_attention(q, k, v, **kwargs)
        assert torch.allclose(common.sdpa_math(q, k, v, **kwargs), expected, atol=1e-5)
    original = F.scaled_dot_product_attention
    with common.math_attention():
        assert F.scaled_dot_product_attention is common.sdpa_math
        out = F.scaled_dot_product_attention(q, k, v).sum()
        (grad_q,) = torch.autograd.grad(out ** 2, q, create_graph=True)
        grad_q.sum().backward()  # the double backward the fused kernels lack
    assert F.scaled_dot_product_attention is original
    assert v.grad is not None


# --------------------------------------------------------------------------------------------------
# Attack A
# --------------------------------------------------------------------------------------------------


def _overfit_globals(models_dir, members, rounds=4, epochs_per_round=100):
    """Round files of a TinyConv that memorises the member cases (random labels): a planted leak."""
    torch.manual_seed(0)
    model = TinyConv()
    x = torch.stack(members.volumes)
    y = torch.tensor(members.labels)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
    save_global(model, models_dir / "round_00_global.pt")
    for r in range(1, rounds + 1):
        for _ in range(epochs_per_round):
            optimiser.zero_grad()
            F.cross_entropy(model(x), y).backward()
            optimiser.step()
        save_global(model, models_dir / f"round_{r:02d}_global.pt")
    return model


def _args_a(tmp_path, models_dir, extra=()):
    return attack_a.parse_args(["--site", "SITEX_1", "--data-dir", str(tmp_path / "data"), "--model-name", "Tiny",
                                "--models-dir", str(models_dir), "--out-dir", str(tmp_path / "out_A"),
                                "--device", "cpu", "--n-bootstrap", "200", *extra])


def test_attack_a_detects_memorised_members_and_writes_numbers_only(tmp_path):
    shape = (4, 8, 8)
    members = make_cases("train", 36, shape, seed=1)
    nonmembers = make_cases("test", 36, shape, seed=2)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    final = _overfit_globals(models_dir, members)
    (models_dir / "SHA256SUMS").write_text("".join(f"{common.file_sha256(p)}  {p.name}\n"
                                                   for _, p in common.discover_round_files(models_dir)))
    single = save_global(final, tmp_path / "local_single_site_SITEX_1.pt")
    args = _args_a(tmp_path, models_dir, ["--verify-sha256", "--single-site-model", str(single)])
    results = attack_a.run(args, factory=lambda name: TinyConv(), cases={"train": members, "test": nonmembers})

    g = results["global"]
    assert results["counts"]["members"] == 36 and results["counts"]["nonmembers"] == 36
    assert results["models"]["rounds"] == [0, 1, 2, 3, 4] and results["models"]["sha256_verified"]
    assert g["loss_threshold_final"]["auroc"] > 0.8 and g["loss_threshold_final"]["ci_excludes_chance"]
    assert g["trajectory"]["auroc_mean"] > 0.75 and g["trajectory"]["n_halves"] == 5
    assert g["loss_threshold_per_model"][0]["round"] == 0
    assert abs(g["loss_threshold_per_model"][0]["auroc"] - 0.5) < 0.25  # the untrained model knows nothing
    assert set(g["loss_threshold_final"]["per_class"]) <= {"no_lesion", "benign", "malignant"}
    assert results["single_site"]["loss_threshold_final"]["auroc"] > 0.8
    assert results["single_site"]["trajectory"]["status"].startswith("not applicable")
    assert results["finding_any_interval_excludes_chance"] is True
    out = Path(args.out_dir)
    assert {p.name for p in out.iterdir()} == {"attack_A_results.json", "report_section_A.md"}
    _assert_numbers_only(out)
    assert "| loss threshold | global final |" in (out / "report_section_A.md").read_text()


def test_attack_a_null_model_stays_near_chance(tmp_path):
    shape = (4, 8, 8)
    members = make_cases("train", 40, shape, seed=3)
    nonmembers = make_cases("test", 40, shape, seed=4)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    torch.manual_seed(1)
    for r in range(3):
        save_global(TinyConv(), models_dir / f"round_{r:02d}_global.pt")
    args = _args_a(tmp_path, models_dir)
    results = attack_a.run(args, factory=lambda name: TinyConv(), cases={"train": members, "test": nonmembers})
    lt = results["global"]["loss_threshold_final"]
    assert lt["ci95"][0] < 0.5 < lt["ci95"][1]


# --------------------------------------------------------------------------------------------------
# Attack B
# --------------------------------------------------------------------------------------------------


def _one_step_pair(tmp_path, x0, label, lr=0.5, lightning_local=False):
    torch.manual_seed(0)
    model = TinyMLP()
    g_path = save_global(model, tmp_path / "round_05_global.pt", round=5, kind="global", model_name="Tiny")
    loss = F.cross_entropy(model(x0.unsqueeze(0)), torch.tensor([label]))
    grads = torch.autograd.grad(loss, list(model.parameters()))
    with torch.no_grad():
        for p, gr in zip(model.parameters(), grads):
            p -= lr * gr
    if lightning_local:
        w_path = tmp_path / "last.ckpt"
        torch.save({"state_dict": {**model.state_dict(), "_class_weight": torch.tensor([1.0, 1.0, 1.0])},
                    "epoch": 5}, w_path)
    else:
        w_path = save_global(model, tmp_path / "round_05_local.pt", round=5, kind="local", model_name="Tiny")
    return g_path, w_path


def _args_b(tmp_path, g_path, w_path, extra=()):
    return attack_b.parse_args(["--site", "SITEX_1", "--data-dir", str(tmp_path / "data"), "--global", str(g_path),
                                "--local", str(w_path), "--round", "5", "--recon-shape", "8,8,8", "--model-name", "Tiny",
                                "--out-dir", str(tmp_path / "out_B"), "--device", "cpu", "--n-noise", "40",
                                "--ssim-candidates", "0", "--log-every", "0", *extra])


def test_attack_b_reconstructs_a_single_case_from_its_update(tmp_path):
    references = make_cases("train", 8, (8, 8, 8), seed=5)
    x0 = references.volumes[3]
    g_path, w_path = _one_step_pair(tmp_path, x0, label=2, lightning_local=True)
    args = _args_b(tmp_path, g_path, w_path, ["--iterations", "400", "--lr", "0.1", "--tv-weight", "0",
                                              "--labels", "infer", "--no-flips"])
    results = attack_b.run(args, factory=lambda name: TinyMLP(), references=references)
    assert results["settings"]["labels_inferred"] == 2
    assert results["delta"]["class_weight_from_checkpoint"] == [1.0, 1.0, 1.0]
    assert results["delta"]["local_layout"] == "lightning" and not results["delta"]["is_zero"]
    assert results["optimisation"]["best_cosine_distance"] < 0.05
    sim = results["similarity"]
    assert sim["reconstruction_best_ncc"]["max"] > 0.95
    assert sim["n_leaks_ncc"] == 1 and sim["n_above_mean_image_ncc"] == 1
    _assert_numbers_only(args.out_dir)


def test_attack_b_unrolled_mode_and_soft_labels_run(tmp_path):
    references = make_cases("train", 4, (8, 8, 8), seed=6)
    g_path, w_path = _one_step_pair(tmp_path, references.volumes[0], label=1)
    args = _args_b(tmp_path, g_path, w_path, ["--iterations", "20", "--mode", "unrolled", "--batch", "2",
                                              "--restarts", "2", "--unroll-lr", "0.5"])
    results = attack_b.run(args, factory=lambda name: TinyMLP(), references=references)
    assert results["similarity"]["n_reconstructions"] == 4
    assert len(results["optimisation"]["final_cosine_distance"]) == 2
    assert sum(results["optimisation"]["label_counts"].values()) == 4


def test_attack_b_runs_through_attention(tmp_path):
    """Gradient inversion differentiates the gradient: through attention that needs math_attention()."""
    torch.manual_seed(0)
    model = TinyAttention()
    g_path = save_global(model, tmp_path / "round_02_global.pt")
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1e-3 * torch.randn_like(p))
    w_path = save_global(model, tmp_path / "round_02_local.pt")
    args = _args_b(tmp_path, g_path, w_path, ["--iterations", "3"])
    results = attack_b.run(args, factory=lambda name: TinyAttention(),
                           references=make_cases("train", 3, (8, 8, 8), seed=9))
    assert len(results["optimisation"]["final_cosine_distance"]) == 1


def test_attack_b_check_delta_and_zero_delta(tmp_path):
    g_path = save_global(TinyMLP(), tmp_path / "round_20_global.pt")
    args = _args_b(tmp_path, g_path, g_path, ["--check-delta"])
    results = attack_b.run(args, factory=lambda name: TinyMLP())
    assert results["delta"]["is_zero"] is True
    assert (Path(args.out_dir) / "attack_B_delta_check.json").is_file()
    args = _args_b(tmp_path, g_path, g_path)
    with pytest.raises(SystemExit, match="Delta is zero"):
        attack_b.run(args, factory=lambda name: TinyMLP(), references=make_cases("train", 2, (8, 8, 8), 0))


def test_attack_b_param_regex_and_model_name_from_capture(tmp_path):
    references = make_cases("train", 3, (8, 8, 8), seed=7)
    g_path, w_path = _one_step_pair(tmp_path, references.volumes[0], label=0)
    args = _args_b(tmp_path, g_path, w_path, ["--check-delta", "--param-regex", r"^fc2\."])
    args.model_name = None  # taken from the capture file's ms6 block
    results = attack_b.run(args, factory=lambda name: TinyMLP() if name == "Tiny" else None)
    assert results["delta"]["n_tensors"] == 2 and results["settings"]["model_name"] == "Tiny"


# --------------------------------------------------------------------------------------------------
# Attack C
# --------------------------------------------------------------------------------------------------


def test_attack_c_runs_and_reports_the_protocol_measure(tmp_path):
    references = make_cases("train", 5, (8, 8, 8), seed=8)
    ckpt = save_global(TinyConv(), tmp_path / "round_20_global.pt")
    args = attack_c.parse_args(["--site", "SITEX_1", "--data-dir", str(tmp_path / "data"), "--model-name", "Tiny",
                                "--checkpoint", str(ckpt), "--out-dir", str(tmp_path / "out_C"), "--device", "cpu",
                                "--restarts", "4", "--batch", "2", "--iterations", "30", "--input-shape", "8,8,8",
                                "--compare-shape", "8,8,8", "--n-noise", "30", "--log-every", "0"])
    results = attack_c.run(args, factory=lambda name: TinyConv(), references=references)
    assert results["similarity"]["n_reconstructions"] == 4
    assert results["target_probability"]["n"] == 4 and results["target_probability"]["median"] > 0.34
    _assert_numbers_only(args.out_dir)
    assert "## C. Model inversion" in (Path(args.out_dir) / "report_section_C.md").read_text()


# --------------------------------------------------------------------------------------------------
# Report template and README
# --------------------------------------------------------------------------------------------------


def test_report_template_has_every_protocol_field():
    text = (MS6_DIR / "report_template.md").read_text().lower()
    for field in ("auroc", "95 % ci", "balanced accuracy", "n members", "n non-members", "per class",
                  "trajectory", "single-site", "round used", "resolution", "iterations", "ncc", "ssim",
                  "99th percentile", "noise-baseline", "number of leaks", "not run", "changed in the scaffold",
                  "how long"):
        assert field in text, field


def test_readme_names_every_scaffold():
    text = (MS6_DIR / "README.md").read_text()
    for name in ("attack_A_membership.py", "attack_B_reconstruction.py", "attack_C_inversion.py",
                 "report_template.md", "--run_script", "--container_name"):
        assert name in text


# --------------------------------------------------------------------------------------------------
# The real model factory (only where the job code's dependencies are installed, e.g. the ODELIA image)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model_name", ["1DivideAndConquer", "MST_SAMMed2D"])
def test_real_factory_builds_and_round_trips(tmp_path, model_name, monkeypatch):
    for module in ("einops", "x_transformers", "torchio", "dynamic_network_architectures"):
        pytest.importorskip(module)
    monkeypatch.setenv("MEDISWARM_ALLOW_CPU_MODEL", "1")
    model = common.build_model(model_name)
    path = save_global(model, tmp_path / "round_00_global.pt")
    loaded = common.load_model(model_name, path, torch.device("cpu"))
    assert set(loaded.state_dict()) == set(model.state_dict())
