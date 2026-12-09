"""Per-environment API generations for harvest, greenness and ZARC (2026-12 processor release).

Prod serves the legacy APIs and preprod the v1 ones until promotion, so each extractor
builds the route, parameter names and crop spelling of the generation its environment
serves (``config.urls.processor_api_versions``). Promotion = flip ``prod`` to ``"v1"``.

Expected shapes were verified live on 2026-12-01
(``src/scripts/processor_release_check/release_requests.py``):

- harvest   legacy POST /launch, crop SECOND CORN | v1 POST /v1/launch, crop 2ND_CORN (SECOND CORN -> 422)
- greenness legacy POST /greenness-detection, snake_case | v1 POST /v1/launch, camelCase (legacy route -> 404)
- zarc      legacy POST /zarc, date_emergence ... | v1 POST /v1/launch, emergenceDate ... (legacy route -> 404)

No network: ``requests.post`` is patched and the request it receives is asserted on.
"""

import time
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import parse_qs, urlparse

import pytest

from earthdaily.agriculture.config.urls import agro_urls, processor_api_versions
from earthdaily.agriculture.processors.processor_harvest_functions import HarvestExtractor, available_crops
from earthdaily.agriculture.processors.processor_zarc_functions import ZARCExtractor
from tests.conftest import FAKE_GREENNESS_URL, FAKE_HARVEST_URL

pytestmark = pytest.mark.public

HARVEST_MOD = "earthdaily.agriculture.processors.processor_harvest_functions"
GREENNESS_MOD = "earthdaily.agriculture.processors.processor_greenness_functions"
ZARC_POST = "earthdaily.agriculture.processors.processor_zarc_functions.requests.post"
GEOM = "POLYGON ((-50 -15, -50 -14.99, -49.99 -14.99, -50 -15))"


def _ok(data=None):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"id": "x", "data": data or {}}
    return resp


def _query(url):
    return {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}


# ===================================================================
# config
# ===================================================================


class TestConfig:
    @pytest.mark.parametrize("service", ["harvest", "greenness", "zarc"])
    def test_every_env_names_a_known_generation(self, service):
        assert set(processor_api_versions[service]) == {"prod", "preprod"}
        assert set(processor_api_versions[service].values()) <= {"legacy", "v1"}

    def test_state_after_promotion(self):
        """Prod was promoted to the v1 APIs (verified live 2026-12-07): both envs serve v1."""
        for service in ("harvest", "greenness", "zarc"):
            assert processor_api_versions[service] == {"preprod": "v1", "prod": "v1"}

    @pytest.mark.parametrize("key", ["greenness_urls", "baresoil_processor_url"])
    def test_moved_off_shared_lambda_urls(self, key):
        """Both used one Lambda function URL for prod AND preprod; each env has its own host now."""
        urls = agro_urls[key]
        assert urls["prod"] != urls["preprod"]
        assert not any("lambda-url" in u for u in urls.values())

    def test_crop_risk_url_present(self):
        assert agro_urls["crop_risk_url"]["prod"].endswith("/v1")
        assert agro_urls["crop_risk_url"]["preprod"].endswith("/v1")

    @pytest.mark.parametrize("env", ["prod", "preprod"])
    def test_disease_calls_crop_risk_not_the_lambda_url(self, env):
        """DiseaseExtractor moved off the per-env Lambda function URLs to the CropRisk hosts."""
        from earthdaily.agriculture.processors.processor_disease_risk_functions import DiseaseExtractor

        ext = DiseaseExtractor("tok", None, {"env": env})
        assert ext.disease_url == agro_urls["crop_risk_url"][env]
        assert "lambda-url" not in ext.disease_url
        assert "disease_url" not in agro_urls


# ===================================================================
# harvest
# ===================================================================


@pytest.mark.parametrize(
    "api, route, crop_in, crop_sent",
    [
        ("legacy", "/launch", "SECOND CORN", "SECOND CORN"),
        ("legacy", "/launch", "2ND_CORN", "SECOND CORN"),
        ("v1", "/v1/launch", "SECOND CORN", "2ND_CORN"),
        ("v1", "/v1/launch", "2ND_CORN", "2ND_CORN"),
        ("v1", "/v1/launch", "CORN", "CORN"),
    ],
)
@patch(f"{HARVEST_MOD}.validate_wkt", side_effect=lambda x: x)
@patch(f"{HARVEST_MOD}.requests.post")
def test_harvest_route_and_crop_follow_generation(
    mock_post, _wkt, configured_harvest_extractor, api, route, crop_in, crop_sent
):
    configured_harvest_extractor.harvest_api = api
    mock_post.return_value = _ok()
    with patch.object(configured_harvest_extractor, "ensure_token_valid"):
        configured_harvest_extractor.get_harvest_api({"id": "f1", "geometry": GEOM, "crop": crop_in})

    url = mock_post.call_args.args[0]
    assert urlparse(url).path == urlparse(f"{FAKE_HARVEST_URL}{route}").path
    assert _query(url)["crop"] == crop_sent


def test_harvest_accepts_both_second_corn_spellings():
    assert HarvestExtractor.validate_crop("2nd_corn", available_crops) == "2ND_CORN"
    assert HarvestExtractor.validate_crop("second corn", available_crops) == "SECOND CORN"


@pytest.mark.parametrize(
    "kwargs",
    [{"season_duration": 0}, {"season_duration": 366}, {"year": 1999}, {"year": 2101}, {"year": "abc"}],
)
def test_harvest_setup_rejects_out_of_bounds(harvest_extractor, kwargs):
    """harvest v1.2.1 answers 400 outside these; legacy computed nonsense (400 days) or crashed (1999)."""
    with pytest.raises(ValueError, match="Must be an integer between"):
        harvest_extractor.setup_harvest_parameters(**kwargs)


@pytest.mark.parametrize("kwargs", [{"season_duration": 1}, {"season_duration": 365}, {"year": 2000}, {"year": 2100}])
def test_harvest_setup_accepts_bounds(harvest_extractor, kwargs):
    harvest_extractor.setup_harvest_parameters(**kwargs)


# ===================================================================
# greenness
# ===================================================================

GREENNESS_LEGACY = {
    "season_duration",
    "season_start_day",
    "season_start_month",
    "year",
    "sowing_date",
    "crop",
    "data_source",
}
GREENNESS_V1 = {"seasonDuration", "seasonStartDay", "seasonStartMonth", "year", "sowingDate", "crop", "dataSource"}


@pytest.mark.parametrize(
    "api, route, names",
    [("legacy", "/greenness-detection", GREENNESS_LEGACY), ("v1", "/v1/launch", GREENNESS_V1)],
)
@patch(f"{GREENNESS_MOD}.validate_wkt", side_effect=lambda x: x)
@patch(f"{GREENNESS_MOD}.requests.post")
def test_greenness_route_and_params_follow_generation(
    mock_post, _wkt, configured_extractor, sample_entity, api, route, names
):
    configured_extractor.greenness_api = api
    mock_post.return_value = _ok()
    with patch.object(configured_extractor, "ensure_token_valid"):
        configured_extractor.get_greenness_api(sample_entity)

    assert mock_post.call_args.args[0] == f"{FAKE_GREENNESS_URL}{route}"
    sent = mock_post.call_args.kwargs["params"]
    assert set(sent) == names
    assert sent["year"] == configured_extractor.greenness_params["year"]


# ===================================================================
# zarc
# ===================================================================


@pytest.fixture
def zarc(tmp_path):
    ex = ZARCExtractor(
        "fake-token",
        time.time() + 3600,
        {"env": "prod", "output_result_dir": str(tmp_path), "project_root": str(tmp_path)},
    )
    ex.setup_zarc_parameters(crop="SOYBEANS", use_cache=False)
    return ex


def _zarc_ok():
    resp = Mock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"id": "f1", "data": {"status": "OK"}}
    return resp


@pytest.mark.parametrize(
    "api, route, emergence, days, soil",
    [
        ("legacy", "/zarc", "date_emergence", "nb_days_sowing_emergence", "soil_type"),
        ("v1", "/v1/launch", "emergenceDate", "numberDaysBetweenSowingEmergence", "soilType"),
    ],
)
def test_zarc_route_and_params_follow_generation(zarc, api, route, emergence, days, soil):
    zarc.zarc_api = api
    entity = {"id": "f1", "geometry": GEOM, "emergence_date": "2025-10-01", "soil_type": 2, "cycle": 3}
    with patch(ZARC_POST, return_value=_zarc_ok()) as post:
        zarc.get_zarc_api(entity)

    url = post.call_args.args[0]
    assert urlparse(url).path == urlparse(zarc.zarc_url).path + route
    q = _query(url)
    assert q[emergence] == "2025-10-01"
    assert q[days] == "20"
    assert q[soil] == "2"
    assert q["cycle"] == "3"
    assert q["crop"] == "SOYBEANS"


def test_zarc_soil_and_cycle_are_query_not_body(zarc):
    """The body only takes id + geometry; soil_type/cycle in the body were silently ignored."""
    entity = {"id": "f1", "geometry": GEOM, "emergence_date": "2025-10-01", "soil_type": 2, "cycle": 3}
    with patch(ZARC_POST, return_value=_zarc_ok()) as post:
        zarc.get_zarc_api(entity)
    assert set(post.call_args.kwargs["json"]) == {"id", "geometry"}


def test_zarc_optional_params_omitted_when_unset(zarc):
    with patch(ZARC_POST, return_value=_zarc_ok()) as post:
        zarc.get_zarc_api({"id": "f1", "geometry": GEOM, "emergence_date": "2025-10-01"})
    q = _query(post.call_args.args[0])
    assert "soil_type" not in q and "cycle" not in q


def test_zarc_env_picks_generation(tmp_path):
    for env in ("prod", "preprod"):
        ex = ZARCExtractor("t", time.time() + 3600, {"env": env, "output_result_dir": str(tmp_path)})
        assert ex.zarc_api == processor_api_versions["zarc"][env]
