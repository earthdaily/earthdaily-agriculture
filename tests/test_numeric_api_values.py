"""Numeric API values that arrive as text ("NaN") must never break a parquet export.

Regression for a client run (MRTSExtractor, S2REP / NDMI, export_format: parquet) that failed with
``ArrowInvalid: Could not convert 'NaN' with type str: tried to convert to double``: some MRTS
responses carry the string "NaN" in ``rawData`` / ``smoothedData`` ``value`` and in
``coveragePercent``, and a block without a smoothed series got ``smoothed_value = None``.
"""

import numpy as np
import pandas as pd
import pytest

from earthdaily.agriculture.core.api_utils import coerce_numeric_columns, export_results

pytestmark = pytest.mark.public


def _mixed_frame():
    return pd.DataFrame(
        {
            "entity_id": ["101", "102", "103", "104"],
            "Field_No": ["0799", "0794", "0685", "0700"],  # numeric-looking text, a passthrough column
            "date": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
            "value": [0.5, "NaN", None, 0.75],  # API number + text "NaN" + missing
            "noised": [True, False, None, True],
            "label": ["low", "high", "mid", None],  # all text
        }
    )


class TestCoerceNumericColumns:
    def test_auto_converts_numbers_with_text_nan(self):
        out = coerce_numeric_columns(_mixed_frame())
        assert out["value"].dtype == "float64"
        assert out["value"].iloc[0] == 0.5
        assert np.isnan(out["value"].iloc[1]) and np.isnan(out["value"].iloc[2])

    def test_auto_leaves_ids_dates_booleans_and_text_alone(self):
        df = _mixed_frame()
        out = coerce_numeric_columns(df)
        for col in ("entity_id", "date", "noised", "label"):
            pd.testing.assert_series_equal(out[col], df[col])

    def test_auto_converts_numeric_text_but_mixed_only_keeps_it(self):
        df = _mixed_frame()
        assert pd.api.types.is_numeric_dtype(coerce_numeric_columns(df)["Field_No"])
        kept = coerce_numeric_columns(df, mixed_only=True)
        pd.testing.assert_series_equal(kept["Field_No"], df["Field_No"])
        assert kept["value"].dtype == "float64"  # the mixed column is still fixed

    def test_explicit_columns_convert_exactly_those(self):
        df = _mixed_frame()
        out = coerce_numeric_columns(df, columns=["entity_id", "missing_col"])
        assert out["entity_id"].tolist() == [101, 102, 103, 104]
        pd.testing.assert_series_equal(out["value"], df["value"])  # not listed -> untouched

    def test_input_not_modified_and_clean_frame_returned_as_is(self):
        df = _mixed_frame()
        snapshot = df.copy()
        coerce_numeric_columns(df)
        pd.testing.assert_frame_equal(df, snapshot)

        clean = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
        assert coerce_numeric_columns(clean) is clean
        assert coerce_numeric_columns(clean, mixed_only=True) is clean

    def test_all_text_column_unchanged(self):
        df = pd.DataFrame({"label": ["low", "NaN", "high"]})
        assert coerce_numeric_columns(df) is df


@pytest.fixture
def mrts_response_text_nan():
    return {
        "rawData": [
            {
                "date": "2025-05-10",
                "value": 0.42,
                "noised": False,
                "coveragePercent": 100,
                "image": {"id": "img1"},
            },
            {
                "date": "2025-05-20",
                "value": "NaN",
                "noised": True,
                "coveragePercent": "NaN",
                "image": {"id": "img2"},
            },
        ],
        "smoothedData": [
            {"date": "2025-05-10", "value": 0.40},
            {"date": "2025-05-20", "value": "NaN"},
        ],
    }


class TestFormatMrtsJsonNumeric:
    def test_text_nan_becomes_float_nan(self, configured_mrts_extractor, mrts_response_text_nan, sample_mrts_entity):
        df = configured_mrts_extractor.format_mrts_json(mrts_response_text_nan, entity_data=sample_mrts_entity)
        for col in ("raw_value", "smoothed_value", "coveragePercent"):
            assert df[col].dtype == "float64", col
        assert df["raw_value"].iloc[0] == 0.42
        assert np.isnan(df["raw_value"].iloc[1])
        assert np.isnan(df["smoothed_value"].iloc[1])
        assert np.isnan(df["coveragePercent"].iloc[1])
        assert df["noised"].tolist() == [False, True]  # booleans untouched

    def test_empty_smoothed_series_is_float_nan(
        self, configured_mrts_extractor, mrts_response_text_nan, sample_mrts_entity
    ):
        response = {**mrts_response_text_nan, "smoothedData": []}
        df = configured_mrts_extractor.format_mrts_json(response, entity_data=sample_mrts_entity)
        assert df["smoothed_value"].dtype == "float64"
        assert df["smoothed_value"].isna().all()

    def test_empty_raw_series_is_float_nan(self, configured_mrts_extractor, mrts_response_text_nan, sample_mrts_entity):
        response = {**mrts_response_text_nan, "rawData": None}
        df = configured_mrts_extractor.format_mrts_json(response, entity_data=sample_mrts_entity)
        assert df["raw_value"].dtype == "float64"
        assert df["raw_value"].isna().all()

    def test_formatted_frame_writes_parquet(
        self, configured_mrts_extractor, mrts_response_text_nan, sample_mrts_entity, tmp_path
    ):
        df = configured_mrts_extractor.format_mrts_json(mrts_response_text_nan, entity_data=sample_mrts_entity)
        df.to_parquet(tmp_path / "mrts.parquet", index=False)


class TestExportResultsParquetSafetyNet:
    def test_object_numbers_with_text_nan_round_trip_as_float(self, tmp_path):
        df = pd.DataFrame(
            {
                "entity_id": ["b1", "b1", "b2"],
                "Field_No": ["0799", "0799", "0685"],
                "S2REP_smoothed": [712.5, "NaN", None],
            }
        )
        path, _ = export_results(df, [], str(tmp_path), prefix="mrts", export_format="parquet", verbose=False)
        back = pd.read_parquet(path)
        assert back["S2REP_smoothed"].dtype == "float64"
        assert back["S2REP_smoothed"].iloc[0] == 712.5
        assert back["S2REP_smoothed"].iloc[1:].isna().all()
        assert back["Field_No"].tolist() == ["0799", "0799", "0685"]  # text passthrough kept

    def test_partial_parquet_also_protected(self, tmp_path):
        df = pd.DataFrame({"value": [1.0, "NaN"]})
        path, _ = export_results(
            df, [], str(tmp_path), prefix="p", partial=True, export_format="parquet", verbose=False
        )
        assert pd.read_parquet(path)["value"].dtype == "float64"

    def test_csv_unchanged_for_numeric_data(self, tmp_path):
        df = pd.DataFrame({"entity_id": ["a", "b"], "value": [0.1, 0.25], "n": [1, 2]})
        path, _ = export_results(df, [], str(tmp_path), prefix="c", export_format="csv", verbose=False)
        with open(path, "rb") as fh:
            assert fh.read() == df.to_csv(index=False).encode()
