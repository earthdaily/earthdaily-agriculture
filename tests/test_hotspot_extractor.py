"""HotspotExtractor: setup validation, request building per map type, parsing, file saving, bulk.

The API responses are shaped on live prod answers (2026-12-11): every route returns
``{"Metadata": {...}, "OutputData": {"Hotspots": [...]}}``; the /samples routes return a
zip (shp.zip) or XML (kml, gml).
"""

import io
import time
import zipfile
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from earthdaily.agriculture.processors.processor_hotspot_functions import (
    HotspotExtractor,
    image_acquisition_date,
    image_date_label,
    normalize_image_ids,
)

pytestmark = pytest.mark.public

FIELD = "POLYGON ((-93.700 42.000, -93.695 42.000, -93.695 42.004, -93.700 42.004, -93.700 42.000))"
IMG1 = "sentinel-2-c1-l2a|S2B_T15TVG_20250927T170813_L2A"
IMG2 = "landsat-c2l2-sr|LC08_L2SP_026031_20250926_20251002_02_T1_SR"

VEG_RESPONSE = {
    "Metadata": {"geometry": FIELD, "image_id": [IMG1]},
    "OutputData": {
        "Hotspots": [
            {"value": 0.459, "segmentId": 2, "position": "Median", "geometry": "POINT (-93.6985 42.0011)"},
            {"value": 0.616, "segmentId": 3, "position": "Median", "geometry": "POINT (-93.6965 42.0008)"},
        ]
    },
}
ELEV_RESPONSE = {
    "Metadata": {"geometry": FIELD},
    "OutputData": {
        "Hotspots": [{"value": 308.6, "segmentId": 1, "position": "Median", "geometry": "POINT (-93.6951 42.0023)"}]
    },
}


@pytest.fixture
def extractor(tmp_path):
    config = {"env": "prod", "output_result_dir": str(tmp_path), "project_root": str(tmp_path)}
    with patch.object(HotspotExtractor, "get_new_token", return_value=("fake-token", time.time() + 3600)):
        ext = HotspotExtractor("fake-token", time.time() + 3600, config)
    ext.output_path = ext.partial_path = str(tmp_path)
    ext.output_uri = None
    return ext


def _entity(**kw):
    return {"id": "f1", "geometry": FIELD, "image_id": IMG1, **kw}


def _response(json_body=None, content=b"", status=200):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = json_body
    resp.content = content
    resp.raise_for_status.return_value = None
    return resp


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def test_defaults(extractor):
    extractor.setup_hotspot_parameters()
    p = extractor.hotspot_params
    assert p["map_type"] == "vegetation"
    assert p["vegetation_index"] == "NDVI"
    assert p["hotspot_type"] == "Polygon"
    assert p["positions"] == ["Median"]
    assert p["zones_count"] == 5
    assert p["output_format"] == "api"
    assert p["output_path"] is None
    assert extractor.use_cache is False


def test_auth0_supported():
    assert HotspotExtractor.AUTH0_SUPPORTED is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"map_type": "ndvi"},
        {"vegetation_index": "LAI"},
        {"hotspot_type": "Field"},
        {"positions": ["Max"]},
        {"positions": []},
        {"output_format": "png"},
        {"zones_count": 0},
        {"zones_count": 2.5},
        {"zones_count": True},
        {"map_type": "zoning", "zones_count": 21},
        {"output_epsg": 0},
        {"output_epsg": "4326"},
        {"output_epsg": True},
    ],
)
def test_invalid_setup_raises(extractor, kwargs):
    with pytest.raises(ValueError):
        extractor.setup_hotspot_parameters(**kwargs)


def test_single_position_string_is_accepted(extractor):
    extractor.setup_hotspot_parameters(positions="Maximum")
    assert extractor.hotspot_params["positions"] == ["Maximum"]


def test_vegetation_zones_count_above_20_is_allowed(extractor):
    extractor.setup_hotspot_parameters(zones_count=25)
    assert extractor.hotspot_params["zones_count"] == 25


def test_file_format_defaults_to_results_maps(extractor, tmp_path):
    extractor.setup_hotspot_parameters(output_format="kml")
    assert str(extractor.hotspot_params["output_path"]).replace("\\", "/").endswith("/maps")


# ---------------------------------------------------------------------------
# image_id normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        (IMG1, [IMG1]),
        ([IMG1, IMG2], [IMG1, IMG2]),
        ((IMG1,), [IMG1]),
        (f"{IMG1}, {IMG2}", [IMG1, IMG2]),
        (None, []),
        (float("nan"), []),
        ("", []),
    ],
)
def test_normalize_image_ids(value, expected):
    assert normalize_image_ids(value) == expected


# ---------------------------------------------------------------------------
# Request building
# ---------------------------------------------------------------------------


def test_vegetation_request(extractor):
    extractor.setup_hotspot_parameters(vegetation_index="EVI", positions=["Maximum", "Minimum"], zones_count=3)
    url, query, body = extractor.build_hotspot_request(_entity())
    assert url == "https://hotspots.aws.geosys.com/hotspots-processor/vegetation"
    assert query == [
        ("MapType", "EVI"),
        ("Type", "Polygon"),
        ("Position", "Maximum"),
        ("Position", "Minimum"),
        ("ZonesCount", "3"),
        ("$epsg-out", "4326"),
    ]
    assert body["image_id"] == [IMG1]
    assert body["geometry"].startswith("POLYGON")


def test_zoning_request_has_no_maptype_nor_position(extractor):
    extractor.setup_hotspot_parameters(map_type="zoning", hotspot_type="Zone")
    url, query, body = extractor.build_hotspot_request(_entity(image_id=[IMG1, IMG2]))
    assert url.endswith("/hotspots-processor/management-zones")
    keys = [k for k, _ in query]
    assert "MapType" not in keys and "Position" not in keys
    assert ("Type", "Zone") in query
    assert body["image_id"] == [IMG1, IMG2]


def test_elevation_request_needs_no_image(extractor):
    extractor.setup_hotspot_parameters(map_type="elevation")
    url, query, body = extractor.build_hotspot_request({"id": "f1", "geometry": FIELD})
    assert url.endswith("/hotspots-processor/topology-map")
    assert "image_id" not in body
    assert ("Position", "Median") in query
    assert "MapType" not in [k for k, _ in query]


@pytest.mark.parametrize("fmt", ["shp.zip", "kml", "gml"])
def test_file_formats_call_samples(extractor, fmt):
    extractor.setup_hotspot_parameters(output_format=fmt)
    url, query, _ = extractor.build_hotspot_request(_entity())
    assert url.endswith("/hotspots-processor/vegetation/samples")
    assert ("extension", fmt) in query


def test_preprod_host(extractor):
    extractor.hotspot_url = "https://hotspots.aws-dev.geosys.com"
    extractor.setup_hotspot_parameters()
    url, _, _ = extractor.build_hotspot_request(_entity())
    assert url.startswith("https://hotspots.aws-dev.geosys.com/")


@pytest.mark.parametrize(
    "entity,map_type",
    [
        ({"id": "f1", "geometry": FIELD}, "vegetation"),
        ({"id": "f1", "geometry": FIELD, "image_id": "not-an-image-id"}, "vegetation"),
        ({"id": "f1", "geometry": FIELD, "image_id": [IMG1] * 21}, "zoning"),
        ({"id": "f1", "image_id": IMG1}, "vegetation"),
    ],
)
def test_invalid_entities_raise(extractor, entity, map_type):
    extractor.setup_hotspot_parameters(map_type=map_type)
    with pytest.raises(ValueError):
        extractor.build_hotspot_request(entity)


def test_column_mapping_applies_to_image_id(extractor):
    extractor.setup_hotspot_parameters(column_mapping={"image_id": "best_image"})
    _, _, body = extractor.build_hotspot_request({"id": "f1", "geometry": FIELD, "best_image": IMG2})
    assert body["image_id"] == [IMG2]


# ---------------------------------------------------------------------------
# API call + parsing
# ---------------------------------------------------------------------------


def test_get_hotspot_api_sends_bearer_and_query(extractor):
    extractor.setup_hotspot_parameters()
    with patch("earthdaily.agriculture.processors.processor_hotspot_functions.requests.post") as post:
        post.return_value = _response(VEG_RESPONSE)
        out = extractor.get_hotspot_api(_entity())
    assert out == VEG_RESPONSE
    kwargs = post.call_args.kwargs
    assert kwargs["headers"]["Authorization"] == "Bearer fake-token"
    assert ("Position", "Median") in kwargs["params"]
    assert kwargs["json"]["image_id"] == [IMG1]


def test_format_hotspot_json(extractor):
    extractor.setup_hotspot_parameters()
    df = extractor.format_hotspot_json(VEG_RESPONSE)
    assert list(df.columns) == [
        "map_type",
        "vegetation_index",
        "hotspot_type",
        "image_id",
        "segment_id",
        "position",
        "value",
        "hotspot_geometry",
    ]
    assert len(df) == 2
    assert df["segment_id"].tolist() == [2, 3]
    assert df["image_id"].iloc[0] == IMG1
    assert df["hotspot_geometry"].iloc[0].startswith("POINT")


def test_format_elevation_has_no_index_nor_image(extractor):
    extractor.setup_hotspot_parameters(map_type="elevation")
    df = extractor.format_hotspot_json(ELEV_RESPONSE)
    assert df["vegetation_index"].isna().all()
    assert df["image_id"].isna().all()
    assert df["value"].iloc[0] == pytest.approx(308.6)


@pytest.mark.parametrize("body", [{}, {"OutputData": {"Hotspots": []}}, {"OutputData": None}, None])
def test_format_empty_response(extractor, body):
    extractor.setup_hotspot_parameters()
    assert extractor.format_hotspot_json(body).empty


def test_single_entity_api_rows(extractor):
    extractor.setup_hotspot_parameters()
    with patch.object(HotspotExtractor, "get_hotspot_api", return_value=VEG_RESPONSE):
        out = extractor.process_single_entity_hotspot(pd.Series(_entity(name="North")))
    df = out["data"]
    assert out["error"] is None
    assert len(df) == 2
    assert (df["entity_id"] == "f1").all()
    assert (df["name"] == "North").all()


def test_single_entity_invalid_input_is_not_sent(extractor):
    extractor.setup_hotspot_parameters()
    with patch.object(HotspotExtractor, "get_hotspot_api") as api:
        out = extractor.process_single_entity_hotspot({"id": "f1", "geometry": FIELD})
    api.assert_not_called()
    assert out["data"] is None and "image_id" in out["error"]["message"]


def test_single_entity_no_hotspots_is_an_error(extractor):
    extractor.setup_hotspot_parameters()
    with patch.object(HotspotExtractor, "get_hotspot_api", return_value={"OutputData": {"Hotspots": []}}):
        out = extractor.process_single_entity_hotspot(_entity())
    assert out["data"] is None
    assert out["error"]["message"] == "No hotspots returned"


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def _shp_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for ext in (".shp", ".shx", ".dbf", ".prj"):
            zf.writestr(f"tmp/shapefile_vegetation/shapefile_vegetation{ext}", b"x" * 10)
    return buf.getvalue()


def test_shp_zip_is_unpacked(extractor, tmp_path):
    extractor.setup_hotspot_parameters(output_format="shp.zip", output_path=str(tmp_path))
    with patch.object(HotspotExtractor, "get_hotspot_api", return_value=_response(content=_shp_zip())):
        out = extractor.process_single_entity_hotspot(_entity())
    row = out["data"].iloc[0]
    assert row["status"] == "downloaded" and row["file_count"] == 4
    assert row["total_size_bytes"] == 40  # the extracted files, 4 x 10 bytes
    assert row["zip_size_bytes"] > 0
    names = sorted(p.name for p in tmp_path.iterdir() if p.is_file())
    assert names == [f"f1_NDVI_20250927_5zones_hotspots{e}" for e in (".dbf", ".prj", ".shp", ".shx")]


@pytest.mark.parametrize("fmt", ["kml", "gml"])
def test_xml_formats_are_saved(extractor, tmp_path, fmt):
    extractor.setup_hotspot_parameters(map_type="elevation", output_format=fmt, output_path=str(tmp_path))
    content = b'<?xml version="1.0" encoding="utf-8" ?><root/>'
    with patch.object(HotspotExtractor, "get_hotspot_api", return_value=_response(content=content)):
        out = extractor.process_single_entity_hotspot({"id": "f1", "geometry": FIELD})
    assert out["error"] is None
    saved = tmp_path / f"f1_elevation_5zones_hotspots.{fmt}"  # elevation: no image date
    assert saved.read_bytes() == content
    assert out["data"].iloc[0]["total_size_bytes"] == len(content)
    assert pd.isna(out["data"].iloc[0]["zip_size_bytes"])


def test_bad_zip_is_a_per_entity_error(extractor, tmp_path):
    extractor.setup_hotspot_parameters(output_format="shp.zip", output_path=str(tmp_path))
    with patch.object(HotspotExtractor, "get_hotspot_api", return_value=_response(content=b"not a zip")):
        out = extractor.process_single_entity_hotspot(_entity())
    assert out["data"] is None and "Failed to save file" in out["error"]["message"]


# ---------------------------------------------------------------------------
# Bulk
# ---------------------------------------------------------------------------


def test_bulk_mixes_success_and_failure(extractor):
    extractor.setup_hotspot_parameters()
    entities = pd.DataFrame(
        [
            {"id": "f1", "geometry": FIELD, "image_id": IMG1},
            {"id": "f2", "geometry": FIELD, "image_id": f"{IMG1},{IMG2}"},
            {"id": "f3", "geometry": FIELD, "image_id": None},
        ]
    )
    with patch.object(HotspotExtractor, "get_hotspot_api", return_value=VEG_RESPONSE):
        out = extractor.process_hotspot_bulk_extraction_parallel(
            entities, max_workers=2, skip_export=True, fail_safe=True
        )
    assert out["successful_calculations"] == 2
    assert out["failed_ids"] == ["f3"]
    df = out["results_df"]
    assert set(df["entity_id"]) == {"f1", "f2"}
    assert "geometry" not in df.columns  # dropped by the default output formatting


# ---------------------------------------------------------------------------
# Wide layout (one row per entity)
# ---------------------------------------------------------------------------

ZONE_RESPONSE = {
    "Metadata": {"geometry": FIELD, "image_id": [IMG1]},
    "OutputData": {
        "Hotspots": [
            {"value": 0.25, "segmentId": 1, "position": "Maximum", "geometry": "POINT (1 1)"},
            {"value": 0.61, "segmentId": 2, "position": "Maximum", "geometry": "POINT (2 2)"},
            {"value": 0.06, "segmentId": 1, "position": "Minimum", "geometry": "POINT (3 3)"},
            {"value": 0.15, "segmentId": 2, "position": "Minimum", "geometry": "POINT (4 4)"},
        ]
    },
}


def test_layout_defaults_to_long_and_is_validated(extractor):
    extractor.setup_hotspot_parameters()
    assert extractor.hotspot_params["output_layout"] == "long"
    with pytest.raises(ValueError):
        extractor.setup_hotspot_parameters(output_layout="pivot")


def test_widen_numbers_by_zone_then_api_order(extractor):
    extractor.setup_hotspot_parameters(hotspot_type="Zone", positions=["Maximum", "Minimum"])
    wide = HotspotExtractor.widen_hotspots(extractor.format_hotspot_json(ZONE_RESPONSE))
    assert len(wide) == 1
    row = wide.iloc[0]
    assert row["hotspot_count"] == 4
    assert [row[f"hotspot_{i}_segment_id"] for i in range(1, 5)] == [1, 1, 2, 2]
    assert [row[f"hotspot_{i}_position"] for i in range(1, 5)] == ["Maximum", "Minimum", "Maximum", "Minimum"]
    assert [row[f"hotspot_{i}_value"] for i in range(1, 5)] == [0.25, 0.06, 0.61, 0.15]
    assert row["hotspot_1_geometry"] == "POINT (1 1)"
    assert row["map_type"] == "vegetation" and row["image_id"] == IMG1
    for long_only in ("segment_id", "position", "value", "hotspot_geometry"):
        assert long_only not in wide.columns


def test_widen_empty():
    assert HotspotExtractor.widen_hotspots(pd.DataFrame()).empty


def test_wide_bulk_gives_one_row_per_entity(extractor):
    extractor.setup_hotspot_parameters(output_layout="wide")
    entities = pd.DataFrame(
        [
            {"id": "f1", "geometry": FIELD, "image_id": IMG1, "farm": "A"},
            {"id": "f2", "geometry": FIELD, "image_id": IMG1, "farm": "B"},
        ]
    )
    with patch.object(HotspotExtractor, "get_hotspot_api", return_value=VEG_RESPONSE):
        out = extractor.process_hotspot_bulk_extraction_parallel(entities, max_workers=2, skip_export=True)
    df = out["results_df"].sort_values("entity_id").reset_index(drop=True)
    assert df["entity_id"].tolist() == ["f1", "f2"]
    assert df["farm"].tolist() == ["A", "B"]
    assert (df["hotspot_count"] == 2).all()
    assert {"hotspot_1_value", "hotspot_2_value", "hotspot_2_geometry"} <= set(df.columns)


def test_wide_entities_with_different_counts_align(extractor):
    extractor.setup_hotspot_parameters(output_layout="wide")
    entities = pd.DataFrame(
        [{"id": "f1", "geometry": FIELD, "image_id": IMG1}, {"id": "f2", "geometry": FIELD, "image_id": IMG2}]
    )

    def fake_api(self, row, params=None):
        return ZONE_RESPONSE if row["id"] == "f1" else VEG_RESPONSE

    with patch.object(HotspotExtractor, "get_hotspot_api", fake_api):
        out = extractor.process_hotspot_bulk_extraction_parallel(entities, max_workers=1, skip_export=True)
    df = out["results_df"].set_index("entity_id")
    assert df.loc["f1", "hotspot_count"] == 4 and df.loc["f2", "hotspot_count"] == 2
    assert pd.isna(df.loc["f2", "hotspot_4_value"])  # fewer hotspots: trailing columns are empty


def test_wide_is_ignored_for_files(extractor, tmp_path):
    extractor.setup_hotspot_parameters(output_format="kml", output_layout="wide", output_path=str(tmp_path))
    with patch.object(HotspotExtractor, "get_hotspot_api", return_value=_response(content=b"<kml/>")):
        out = extractor.process_single_entity_hotspot(_entity())
    assert out["data"].iloc[0]["status"] == "downloaded"


# ---------------------------------------------------------------------------
# File names: image date(s) and zone count
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("image_id", "expected"),
    [
        (IMG1, "20250927"),
        (IMG2, "20250926"),  # Landsat: acquisition date, not the processing date after it
        ("sentinel-2-c1-l2a|no_date_here", None),
        ("sentinel-2-c1-l2a|S2B_T15TVG_99999999_L2A", None),  # not a calendar date
    ],
)
def test_image_acquisition_date(image_id, expected):
    assert image_acquisition_date(image_id) == expected


@pytest.mark.parametrize(
    ("image_ids", "expected"),
    [
        (None, None),
        ([], None),
        (IMG1, "20250927"),
        ([IMG1, IMG2], "20250926-20250927_2img"),
        (f"{IMG2},{IMG1}", "20250926-20250927_2img"),
        ([IMG1, IMG1.replace("S2B", "S2A")], "20250927_2img"),
    ],
)
def test_image_date_label(image_ids, expected):
    assert image_date_label(image_ids) == expected


def test_image_date_label_without_date_uses_a_hash():
    label = image_date_label("sentinel-2-c1-l2a|no_date_here")
    assert label.startswith("img") and len(label) == 11
    assert label != image_date_label("sentinel-2-c1-l2a|other_scene")


@pytest.mark.parametrize(
    ("setup", "entity", "expected"),
    [
        ({}, _entity(), "f1_NDVI_20250927_5zones_hotspots.kml"),
        ({"zones_count": 3}, _entity(), "f1_NDVI_20250927_3zones_hotspots.kml"),
        (
            {"map_type": "zoning"},
            _entity(image_id=[IMG1, IMG2]),
            "f1_zoning_20250926-20250927_2img_5zones_hotspots.kml",
        ),
        ({"map_type": "elevation"}, {"id": "f1", "geometry": FIELD}, "f1_elevation_5zones_hotspots.kml"),
        ({}, _entity(name="North/Field"), "North_Field_f1_NDVI_20250927_5zones_hotspots.kml"),
    ],
)
def test_file_name_carries_images_and_zones(extractor, tmp_path, setup, entity, expected):
    extractor.setup_hotspot_parameters(output_format="kml", output_path=str(tmp_path), **setup)
    with patch.object(HotspotExtractor, "get_hotspot_api", return_value=_response(content=b"<kml/>")):
        out = extractor.process_single_entity_hotspot(entity)
    assert out["error"] is None
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == [expected]


def test_runs_with_other_zones_or_images_do_not_overwrite(extractor, tmp_path):
    for zones, image in ((5, IMG1), (3, IMG1), (5, IMG2)):
        extractor.setup_hotspot_parameters(output_format="kml", output_path=str(tmp_path), zones_count=zones)
        with patch.object(HotspotExtractor, "get_hotspot_api", return_value=_response(content=b"<kml/>")):
            extractor.process_single_entity_hotspot(_entity(image_id=image))
    assert len([p for p in tmp_path.iterdir() if p.is_file()]) == 3


def test_multi_layer_shp_zip_keeps_every_layer(extractor, tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for layer in ("points", "zones"):
            for ext in (".shp", ".dbf"):
                zf.writestr(f"out/{layer}{ext}", layer.encode())
        zf.writestr("out/readme.prj", b"prj")  # one of its kind: no layer suffix
    extractor.setup_hotspot_parameters(output_format="shp.zip", output_path=str(tmp_path))
    with patch.object(HotspotExtractor, "get_hotspot_api", return_value=_response(content=buf.getvalue())):
        out = extractor.process_single_entity_hotspot(_entity())
    assert out["data"].iloc[0]["file_count"] == 5
    stem = "f1_NDVI_20250927_5zones_hotspots"
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == sorted(
        [f"{stem}_points.shp", f"{stem}_points.dbf", f"{stem}_zones.shp", f"{stem}_zones.dbf", f"{stem}.prj"]
    )


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

POLYGON_RESPONSE = {
    "Metadata": {"geometry": FIELD, "image_id": [IMG1]},
    "OutputData": {
        "Hotspots": [
            # hotspot_type='Polygon': two parts of zone 2, same zone and position
            {"value": 0.459, "segmentId": 2, "position": "Median", "geometry": "POINT (-93.6985 42.0011)"},
            {"value": 0.471, "segmentId": 2, "position": "Median", "geometry": "POINT (-93.6962 42.0031)"},
            {"value": 0.616, "segmentId": 3, "position": "Median", "geometry": "POINT (-93.6965 42.0008)"},
        ]
    },
}

FIELD_B = "POLYGON ((-93.800 42.100, -93.795 42.100, -93.795 42.104, -93.800 42.104, -93.800 42.100))"


def _cached_run(extractor, entity=None, **setup):
    """One cached bulk run; returns (API call count, results)."""
    extractor.setup_hotspot_parameters(use_cache=True, **setup)
    entities = pd.DataFrame([entity or {"id": "f1", "geometry": FIELD, "image_id": IMG1}])
    with patch.object(HotspotExtractor, "get_hotspot_api", return_value=POLYGON_RESPONSE) as api:
        out = extractor.process_hotspot_bulk_extraction_parallel(entities, skip_export=True, use_cache=True)
    return api.call_count, out["results_df"]


@pytest.mark.parametrize(("layout", "rows"), [("long", 3), ("wide", 1)])
def test_cache_keeps_every_hotspot(extractor, layout, rows):
    calls, first = _cached_run(extractor, output_layout=layout)
    assert calls == 1
    calls, second = _cached_run(extractor, output_layout=layout)
    assert calls == 0  # served from the cache
    assert len(first) == rows
    assert len(second) == rows
    assert not {"_input_hash", "_cached_at"} & set(second.columns)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"setup": {"map_type": "zoning", "zones_count": 5}}, {"setup": {"map_type": "zoning", "zones_count": 3}}),
        ({}, {"entity": {"id": "f1", "geometry": FIELD, "image_id": IMG2}}),
        ({}, {"entity": {"id": "f1", "geometry": FIELD_B, "image_id": IMG1}}),
    ],
    ids=["zones_count", "image", "geometry"],
)
def test_cache_refetches_when_the_input_changes(extractor, first, second):
    _cached_run(extractor, first.get("entity"), **first.get("setup", {}))
    calls, _ = _cached_run(extractor, second.get("entity"), **second.get("setup", {}))
    assert calls == 1


def test_cache_ignores_how_the_same_input_is_written(extractor):
    """Same polygon from another vertex, and the image list as CSV text instead of a list: a hit."""
    _cached_run(extractor, {"id": "f1", "geometry": FIELD, "image_id": f"{IMG1},{IMG2}"})
    same_polygon = "POLYGON ((-93.695 42.000, -93.695 42.004, -93.700 42.004, -93.700 42.000, -93.695 42.000))"
    calls, _ = _cached_run(extractor, {"id": "f1", "geometry": same_polygon, "image_id": [IMG1, IMG2]})
    assert calls == 0


def test_single_entity_cache_follows_the_input(extractor):
    extractor.setup_hotspot_parameters(use_cache=True)
    with patch.object(HotspotExtractor, "get_hotspot_api", return_value=POLYGON_RESPONSE) as api:
        assert len(extractor.process_single_entity_hotspot(_entity())["data"]) == 3
        assert len(extractor.process_single_entity_hotspot(_entity())["data"]) == 3
        assert api.call_count == 1
        extractor.process_single_entity_hotspot(_entity(geometry=FIELD_B))
        assert api.call_count == 2


def test_cache_one_field_several_images_in_one_run(extractor):
    """One field, one row per image (as CoverageExtractor gives): each image keeps its own rows."""

    def per_image(self, entity_data, *args, **kwargs):
        image = normalize_image_ids(self.get_entity_value(entity_data, "image_id"))[0]
        value = 0.1 if image == IMG1 else 0.9
        hotspot = {"value": value, "segmentId": 1, "position": "Median", "geometry": f"POINT ({value} 0)"}
        return {"Metadata": {"geometry": FIELD, "image_id": [image]}, "OutputData": {"Hotspots": [hotspot]}}

    entities = pd.DataFrame([_entity(image_id=IMG1), _entity(image_id=IMG2)])
    for _ in range(2):
        extractor.setup_hotspot_parameters(use_cache=True)
        with patch.object(HotspotExtractor, "get_hotspot_api", per_image):
            out = extractor.process_hotspot_bulk_extraction_parallel(entities, skip_export=True, use_cache=True)
        assert sorted(out["results_df"]["image_id"]) == sorted([IMG1, IMG2])
