"""A patient whose slide-table rows are not next to each other must keep all its slides.

STAMP's filter_complete_patient_data_ (2.4.0, unchanged in 2.5.0) builds
patient -> slides with itertools.groupby in slide-table row order and keeps only
the last group of each patient, so slides in a patient's earlier rows are lost
without a warning. load_stamp_data puts each patient's slides together before
calling it (group_slides_by_patient). The STAMP package is not installed in the
unit-test CI, so STAMP's grouping expression is copied below to show the loss.
"""

import logging
import sys
from itertools import groupby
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

# Rows of a slide table where P1's slides are split by a row of P2.
SCATTERED = {"s1.h5": "P1", "s2.h5": "P2", "s3.h5": "P1", "s4.h5": "P2", "s5.h5": "P3"}


def stamp_grouping(slide_to_patient):
    """The expression in STAMP 2.4.0 filter_complete_patient_data_ (stamp/modeling/data.py)."""
    return {
        patient: set(slides)
        for patient, slides in groupby(slide_to_patient, lambda slide: slide_to_patient[slide])
    }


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


def test_stamp_grouping_loses_slides_of_scattered_patients():
    """Documents the STAMP behaviour the fix works around."""
    grouped = stamp_grouping(SCATTERED)
    assert grouped["P1"] == {"s3.h5"}  # s1.h5 lost
    assert grouped["P2"] == {"s4.h5"}  # s2.h5 lost


def test_grouped_slides_keep_every_slide(st):
    ordered, scattered = st.group_slides_by_patient(SCATTERED)
    assert scattered == 2
    assert stamp_grouping(ordered) == {
        "P1": {"s1.h5", "s3.h5"}, "P2": {"s2.h5", "s4.h5"}, "P3": {"s5.h5"},
    }
    # patients in the order of their first row, slides in row order within a patient
    assert list(ordered) == ["s1.h5", "s3.h5", "s2.h5", "s4.h5", "s5.h5"]


def test_sorted_table_is_unchanged(st):
    rows = {"a.h5": "P1", "b.h5": "P1", "c.h5": "P2", "d.h5": "P3", "e.h5": "P3"}
    ordered, scattered = st.group_slides_by_patient(rows)
    assert scattered == 0
    assert list(ordered.items()) == list(rows.items())


def test_empty_table(st):
    assert st.group_slides_by_patient({}) == ({}, 0)


def test_load_stamp_data_groups_before_stamp_filters(st, tmp_path, caplog):
    slide_table = tmp_path / "slide_table.csv"
    slide_table.write_text("PATIENT,FILENAME\n")
    data = sys.modules["stamp.modeling.data"]
    data.slide_to_patient_from_slide_table_.return_value = dict(SCATTERED)
    data.patient_to_ground_truth_from_clini_table_.return_value = {"P1": "yes", "P2": "no", "P3": "no"}

    def filter_like_stamp(*, patient_to_ground_truth, slide_to_patient, **_):
        grouped = stamp_grouping(slide_to_patient)
        return {p: SimpleNamespace(ground_truth=g, feature_files=grouped[p])
                for p, g in patient_to_ground_truth.items() if p in grouped}

    data.filter_complete_patient_data_.side_effect = filter_like_stamp
    env = {
        "clini_table": str(tmp_path / "clini.csv"), "feature_dir": str(tmp_path),
        "task": "classification", "ground_truth_label": "MSI-High", "patient_label": "PATIENT",
        "time_label": "", "status_label": "", "slide_table": str(slide_table),
        "filename_label": "FILENAME", "feature_type": "tile", "model_name": "vit", "dim_input": 1024,
    }
    with patch.object(st, "check_feature_width"), caplog.at_level(logging.INFO, logger="stamp_training"):
        patients, _ = st.load_stamp_data(env)

    assert sum(len(p.feature_files) for p in patients.values()) == 5
    assert patients["P1"].feature_files == {"s1.h5", "s3.h5"}
    assert "the rows of 2 patients are not next to each other" in caplog.text
    assert "5 slides -> 3 patients, 5 slides used" in caplog.text
