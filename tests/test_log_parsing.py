"""Unit tests for shared log parsing helpers."""

import pytest

from backend.log_parsing import parse_tag_files_metrics_line

pytestmark = [pytest.mark.full, pytest.mark.core]


def test_parse_tag_files_metrics_line_extracts_all_fields():
    line = (
        "tag_files metrics wall_onnx_predict_s=1.25 wall_hydrus_fetch_s=0.45 "
        "skipped_pre_infer_marker_files=3 inferred_files=9"
    )
    assert parse_tag_files_metrics_line(line) == {
        "wall_onnx_predict_s": 1.25,
        "wall_hydrus_fetch_s": 0.45,
        "skipped_pre_infer_marker_files": 3,
        "inferred_files": 9,
    }


def test_parse_tag_files_metrics_line_empty():
    assert parse_tag_files_metrics_line("unrelated log line") == {}
