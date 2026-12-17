"""
- `eda_data_management_url`: url to get business entity like fields
- `layer_service_url`: geosys layers API urls to extract field borders from a given location, based on field layer produced by Geosys.
- `location_based_border_url`: the AutomaticBoundary endpoint (`/field-borders/v1/AutomaticBoundary`) used by `LocationBasedBorderExtractor` to derive a polygon from a point WKT.
- `crop_id_url`: url to fetch crop information for a given geometry
- `change_index_url`: url for change index calculations between NDVI images
- `hotspot_url`: Hotspots processor (scouting points on vegetation / SaMZ / elevation maps), used by `HotspotExtractor`
- `weatherflow_urls`: WeatherFlow weather API through the EarthDaily API gateway (EDS token), used by
  `WeatherFlowExtractor`; `weatherflow_direct_urls`: its direct hosts (X-API-Key fallback)
"""

agro_urls = {
    "eda_data_management_url": {
        "preprod": "https://api-pp.geosys-na.net/master-data-management/v6",
        "prod": "https://api.geosys-na.net/master-data-management/v6",
    },
    "location_based_border_url": {
        "preprod": "https://api-pp.geosys-na.net/field-borders/v1/AutomaticBoundary",
        "prod": "https://api.geosys-na.net/field-borders/v1/AutomaticBoundary",
    },
    "crop_id_url": {
        "preprod": "https://api-pp.geosys-na.net/cropmasks/v1/cropmasks/crops",
        "prod": "https://api.geosys-na.net/cropmasks/v1/cropmasks/crops",
    },
    "identity_urls": {
        "preprod": "https://identity.preprod.geosys-na.com/v2.1/connect/token",
        "prod": "https://identity.geosys-na.com/v2.1/connect/token",
    },
    "vts_urls": {
        "preprod": "https://api-pp.geosys-na.net/vegetation-time-series/v1",
        "prod": "https://api.geosys-na.net/vegetation-time-series/v1",
    },
    "vts_urls_values": {
        "preprod": "https://api-pp.geosys-na.net/vegetation-time-series/v1/season-fields/values",
        "prod": "https://api.geosys-na.net/vegetation-time-series/v1/season-fields/values",
    },
    "map_products_url": {
        "preprod": "https://api-pp.geosys-na.net/field-level-maps/v5",
        "prod": "https://api.geosys-na.net/field-level-maps/v5",
    },
    "base_url": {"preprod": "https://api-pp.geosys-na.net", "prod": "https://api.geosys-na.net"},
    "change_index_url": {
        "preprod": "https://change-index.aws-dev.geosys.com",
        "prod": "https://change-index.aws.geosys.com",
    },
    # Hotspots processor (HotspotExtractor): scouting points on a vegetation, SaMZ
    # or elevation map. Auth0 token on prod (2026-12-15); preprod still answers 403 to
    # Auth0, so preprod runs set auth_provider="geosys".
    "hotspot_url": {
        "preprod": "https://hotspots.aws-dev.geosys.com",
        "prod": "https://hotspots.aws.geosys.com",
    },
    "inseason_monitoring_url": {
        "preprod": "https://inseason-monitoring.aws-dev.geosys.com/v1",
        "prod": "https://inseason-monitoring.aws.geosys.com/v1",
    },
    "emergence_url": {
        "preprod": "https://emergence-detection.aws-dev.geosys.com",
        "prod": "https://emergence-detection.aws.geosys.com",
    },
    "weather_url": {
        "preprod": "https://api-pp.geosys-na.net/Weather/v1",
        "prod": "https://api.geosys-na.net/Weather/v1",
    },
    "harvest_url": {
        "preprod": "https://harvest-detection.aws-dev.geosys.com",
        "prod": "https://harvest-detection.aws.geosys.com",
    },
    "historical_score_url": {
        "preprod": "https://historical-potential-risk-score.aws-dev.geosys.com",
        "prod": "https://historical-potential-risk-score.aws.geosys.com",
    },
    "inseason_score_url": {
        "preprod": "https://inseason-potential-score.aws-dev.geosys.com",
        "prod": "https://inseason-potential-score.aws.geosys.com",
    },
    "layer_service_url": {
        "preprod": "https://api-pp.geosys-na.net/layers/v1",
        "prod": "https://api.geosys-na.net/layers/v1",
    },
    "cover_crop_processor_url": {
        "preprod": "https://api-pp.geosys.com/processors/cover-crop/v1",
        "prod": "https://api.geosys.com/processors/cover-crop/v1",
    },
    "tillage_processor_url": {
        "preprod": "https://api-pp.geosys.com/processors/tillage/v1/prod/detection",
        "prod": "https://api.geosys.com/processors/tillage/v1/prod/detection",
    },
    "regional_url": {
        "preprod": "https://api-pp.geosys-na.net/Agriquest/Geosys.AgriQuest.CropMonitoring.WebApi/v0",
        "prod": "https://api.geosys-na.net/Agriquest/Geosys.AgriQuest.CropMonitoring.WebApi/v0",
    },
    "zarc_url": {
        "preprod": "https://zarc.aws-dev.geosys.com",
        "prod": "https://zarc.aws.geosys.com",
    },
    "environmental_compliance_url": {
        "preprod": "https://api-pp.geosys-na.net/reporting/environmentalcompliance/v1",
        "prod": "https://api.geosys-na.net/reporting/environmentalcompliance/v1",
    },
    # Baresoil moved off its Lambda function URL (one URL for both envs, 401 since
    # 2026-11) to per-env hosts; same API (v1.0.2, POST /launch) on both.
    "baresoil_processor_url": {
        "preprod": "https://baresoil.aws-dev.geosys.com/v1",
        "prod": "https://baresoil.aws.geosys.com/v1",
    },
    # CropRisk processor (v1.2.x), used by DiseaseExtractor. Replaces the per-env Lambda
    # function URLs (same API) since the 2026-12-07 deployment, which also made it accept
    # the Auth0 token on prod.
    "crop_risk_url": {
        "preprod": "https://crop-risk.aws-dev.geosys.com/v1",
        "prod": "https://crop-risk.aws.geosys.com/v1",
    },
    "medium_resolution_time_series_radar_urls": {
        "preprod": "https://api-pp.geosys-na.net/field-level-maps/v5/time-serie-radar",
        "prod": "https://api.geosys-na.net/field-level-maps/v5/time-serie-radar",
    },
    "planted_urls": {
        "preprod": "https://planted-area.aws-dev.geosys.com",
        "prod": "https://planted-area.aws.geosys.com",
    },
    # Greenness moved off its Lambda function URL (one URL for both envs) to per-env
    # hosts. The route and params differ by version: see processor_api_versions.
    "greenness_urls": {
        "preprod": "https://greenness-detection-processor.aws-dev.geosys.com",
        "prod": "https://greenness-detection-processor.aws.geosys.com",
    },
    # LRTS moved to EarthDaily Data Store. Both hosts authenticate with the EDS
    # token exchange (core/identity_eds.py), NOT the Geosys bearer — the old
    # preprod host lrts-api.aws-dev.geosys.com answers
    # 401 "Invalid or missing API key" to a Geosys token and is superseded.
    #
    # Verified 2026-08-06 with the same EDS token against both:
    #   BLEEDING -> 200, 90 NDVI observations
    #   prod     -> 403 Forbidden (account not subscribed to /lrts on prod yet)
    # So preprod is the working environment today; keep prod pointed at the real
    # host so it starts working the moment the entitlement lands.
    "lrts_urls": {
        "preprod": "https://bleeding-api.test-internal.earthdaily.com/lrts",
        "prod": "https://api.earthdaily.com/lrts",
    },
    "analytics_url": {
        "preprod": "https://api-pp.geosys-na.net/analytics",
        "prod": "https://api.geosys-na.net/analytics",
    },
    "standing_crop_url": {
        "preprod": "https://standing-crop.aws-dev.geosys.com/v1",
        "prod": "https://standing-crop.aws-dev.geosys.com/v1",
    },
    # WeatherFlow: the new weather service (extractors/weatherflow_functions.py). Default
    # route: the EarthDaily API gateway with the EDS (Auth0) token, like LRTS above. The
    # direct hosts take only an X-API-Key header (the fallback); the gateway refuses the key
    # and the direct hosts refuse any token (measured on prod and preprod, 2026-12-17).
    "weatherflow_urls": {
        "preprod": "https://bleeding-api.test-internal.earthdaily.com/weatherflow",
        "prod": "https://api.earthdaily.com/weatherflow",
    },
    # The /prod and /dev path IS part of the direct base URL (the OpenAPI documents' `servers`).
    "weatherflow_direct_urls": {
        "preprod": "https://weatherflow.aws-dev.geosys.com/dev",
        "prod": "https://weatherflow.aws.geosys.com/prod",
    },
    "history_url": {
        "preprod": "https://api-pp.geosys-na.net/accounts/history/v1",
        "prod": "https://api.geosys-na.net/accounts/history/v1",
    },
}

# Which API generation each environment serves, for processors whose request format
# changed between releases. "legacy" = the pre-v1 route and parameter names, "v1" =
# the /v1/launch route with camelCase parameters. Promotion to prod = flip "prod" to
# "v1" here (and release), nothing else.
#
#   harvest    legacy 1.1.0: POST /launch (from v1.2.1 answers 307 -> /v1/launch), crop SECOND CORN
#              v1  v1.2.1:  POST /v1/launch, crop 2ND_CORN (SECOND CORN -> 422)
#   greenness  legacy 0.1.0: POST /greenness-detection, snake_case params
#              v1  v1.2.1:  POST /v1/launch, camelCase params (no compatibility route)
#   zarc       legacy 1.1.0: POST /zarc, date_emergence / nb_days_sowing_emergence / soil_type
#              v1  v1.2.0:  POST /v1/launch, emergenceDate / numberDaysBetweenSowingEmergence / soilType
#
# Verified live 2026-12-01 (src/scripts/processor_release_check/release_requests.py).
# Prod promoted: verified live 2026-12-07 (release_requests.py --after-promotion, 18/18).
processor_api_versions = {
    "harvest": {"preprod": "v1", "prod": "v1"},
    "greenness": {"preprod": "v1", "prod": "v1"},
    "zarc": {"preprod": "v1", "prod": "v1"},
}

# Whether the Auth0 token (the EDS API-token exchange) is LINKED to a Geosys user on
# each environment, i.e. carries the `geo6_sub` claim the Geosys gateway resolves.
# Unlinked, the gateway answers 403 "Error in token handler API : 'geo6_sub'", so every
# extractor that can also use the Geosys token stays on it there (see core/auth.py).
# Extractors whose API only takes the Auth0 token (LRTS) ignore this flag.
#
#   prod     linked since 2026-11-24 (exchanged token carries geo6_sub; gateway 200)
#   preprod  NOT linked: the BLEEDING-issued token has no geo6_sub (MDM preprod 403), 2026-12-02
#
# When preprod gets linked, flip it here, nothing else.
auth0_linked_envs = {
    "prod": True,
    "preprod": False,
}
