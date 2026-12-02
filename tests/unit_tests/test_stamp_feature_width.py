"""A site whose feature files have another width than the swarm must stop at --preflight_check.

STAMP builds the model with the width of the first training batch and ignores
STAMP_DIM_INPUT. On 30 Nov 2026 a DECADE site with 1536-wide features (the
swarm uses UNI, 1024) passed its preflight check and local training, and its
swarm job failed only when the first global model arrived:
"shape mismatch: expected (512, 1536), got (512, 1024)". check_feature_width()
reads the width from the feature files right after the data is loaded, in every
mode, and stops with the reason in plain words.

The logic tests use a stand-in reader, so they run without h5py (the unit-test
CI does not install it). test_reads_real_h5_files needs h5py and is skipped
without it; the image always has h5py.
"""

import io
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
STAMP_CUSTOM_DIR = REPO_ROOT / "application" / "jobs" / "STAMP_classification" / "app" / "custom"
SHARED_CUSTOM_DIR = REPO_ROOT / "application" / "jobs" / "_shared" / "custom"
STAMP_MODULES = [
    "stamp", "stamp.modeling", "stamp.modeling.data",
    "stamp.modeling.config", "stamp.modeling.train",
    "stamp.modeling.transforms", "stamp.modeling.registry",
]


@pytest.fixture
def st():
    """stamp_training with the STAMP package mocked (it is not installed in CI)."""
    pytest.importorskip("torch")
    pytest.importorskip("lightning")
    original_path = sys.path[:]
    for p in (str(STAMP_CUSTOM_DIR), str(SHARED_CUSTOM_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    with patch.dict(sys.modules, {m: MagicMock() for m in STAMP_MODULES}):
        sys.modules.pop("stamp_training", None)
        import stamp_training
        yield stamp_training
        sys.modules.pop("stamp_training", None)
    sys.path[:] = original_path


def _patients(files_per_patient):
    return {
        f"P{i}": SimpleNamespace(ground_truth="no", feature_files=set(files))
        for i, files in enumerate(files_per_patient)
    }


def _reader(widths, extractor="UNI-extract-v0.3.0_uni"):
    """Stand-in for read_feature_file_width: width by file name."""
    def read(path):
        w = widths[Path(path).name]
        if isinstance(w, Exception):
            raise w
        return w, (extractor if w is not None else None)
    return read


def test_matching_width_passes_and_is_logged(st, caplog):
    patients = _patients([["/data/S/features/a.h5", "/data/S/features/b.h5"], ["/data/S/features/c.h5"]])
    read = _reader({"a.h5": 1024, "b.h5": 1024, "c.h5": 1024})
    with caplog.at_level(logging.INFO, logger="stamp_training"):
        found = st.check_feature_width(patients, 1024, read_width=read)
    assert found == {1024: 3}
    assert "Feature width: 1024 values per tile in all 3 feature files" in caplog.text
    assert "UNI-extract-v0.3.0_uni" in caplog.text


def test_site_with_1536_wide_features_stops_with_the_reason(st):
    """The 30 Nov case: UNI2-h-like features at a site of a UNI (1024) swarm."""
    patients = _patients([[f"/data/SITE_B/features/s{i}.h5"] for i in range(3)])
    read = _reader({f"s{i}.h5": 1536 for i in range(3)}, extractor="uni2")
    with pytest.raises(ValueError) as exc:
        st.check_feature_width(patients, 1024, read_width=read)
    msg = str(exc.value)
    assert "STAMP_DIM_INPUT is 1024 values per tile" in msg
    assert "1536 values in 3 files" in msg
    assert "extractor attribute: uni2" in msg
    assert "same feature extractor" in msg
    assert "1024 = UNI" in msg and "1536 = UNI2-h" in msg
    assert "Changing STAMP_DIM_INPUT does not help" in msg


def test_mixed_widths_in_one_folder_stop(st):
    patients = _patients([["/f/a.h5"], ["/f/b.h5"], ["/f/c.h5"]])
    read = _reader({"a.h5": 1024, "b.h5": 1024, "c.h5": 1536})
    with pytest.raises(ValueError) as exc:
        st.check_feature_width(patients, 1024, read_width=read)
    msg = str(exc.value)
    assert "1024 values in 2 files" in msg
    assert "1536 values in 1 files (for example c.h5)" in msg


def test_unreadable_files_are_left_to_stamp(st, caplog):
    """A broken or feats-less file is STAMP's to report; the check must not mask that error."""
    patients = _patients([["/f/broken.h5"], ["/f/nofeats.h5"]])
    read = _reader({"broken.h5": OSError("truncated"), "nofeats.h5": None})
    with caplog.at_level(logging.WARNING, logger="stamp_training"):
        assert st.check_feature_width(patients, 1024, read_width=read) == {}
    assert "Feature width not checked" in caplog.text
    assert "2 unreadable" in caplog.text


def test_readable_files_still_decide_next_to_unreadable_ones(st):
    patients = _patients([["/f/broken.h5"], ["/f/ok.h5"]])
    assert st.check_feature_width(
        patients, 1024, read_width=_reader({"broken.h5": OSError("x"), "ok.h5": 1024})
    ) == {1024: 1}
    with pytest.raises(ValueError):
        st.check_feature_width(
            patients, 1024, read_width=_reader({"broken.h5": OSError("x"), "ok.h5": 1536})
        )


def test_open_file_objects_are_skipped(st):
    patients = {"P0": SimpleNamespace(feature_files=[io.BytesIO(b"")])}
    assert st.check_feature_width(patients, 1024, read_width=_reader({})) == {}


def test_load_stamp_data_runs_the_check_with_stamp_dim_input(st, tmp_path):
    """Every mode (preflight, local, swarm) loads data through load_stamp_data."""
    patients = _patients([["/f/a.h5"]])
    sys.modules["stamp.modeling.data"].load_patient_level_data.return_value = patients
    env = {
        "clini_table": str(tmp_path / "clini.csv"), "feature_dir": str(tmp_path),
        "task": "classification", "ground_truth_label": "MSI-High", "patient_label": "PATIENT",
        "time_label": "", "status_label": "", "slide_table": "", "filename_label": "FILENAME",
        "feature_type": "tile", "model_name": "vit", "dim_input": 1024,
    }
    with patch.object(st, "check_feature_width") as check:
        loaded, feature_type = st.load_stamp_data(env)
    assert loaded is patients and feature_type == "tile"
    check.assert_called_once_with(patients, 1024)


def test_reads_real_h5_files(st, tmp_path):
    h5py = pytest.importorskip("h5py")
    np = pytest.importorskip("numpy")
    uni, uni2, nofeats = tmp_path / "uni.h5", tmp_path / "uni2.h5", tmp_path / "nofeats.h5"
    with h5py.File(uni, "w") as h:
        h["feats"] = np.zeros((5, 1024), dtype="float32")
        h.attrs["extractor"] = b"UNI-extract-v0.3.0_uni"
    with h5py.File(uni2, "w") as h:
        h["feats"] = np.zeros((5, 1536), dtype="float32")
        h.attrs["extractor"] = "uni2"
    with h5py.File(nofeats, "w") as h:
        h["coords"] = np.zeros((5, 2), dtype="float32")

    assert st.read_feature_file_width(uni) == (1024, "UNI-extract-v0.3.0_uni")
    assert st.read_feature_file_width(uni2) == (1536, "uni2")
    assert st.read_feature_file_width(nofeats) == (None, None)

    assert st.check_feature_width(_patients([[uni], [nofeats]]), 1024) == {1024: 1}
    with pytest.raises(ValueError, match="1536 values in 1 files"):
        st.check_feature_width(_patients([[uni], [uni2]]), 1024)
