# processor_hotspot_functions.py - Hotspot Functions

#  Standard Library
import hashlib
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import wraps
from io import BytesIO
from typing import Literal
from zipfile import ZipFile

import pandas as pd

#  Third-Party Libraries
import requests
from tqdm.auto import tqdm

# Internal Project Utilities
from earthdaily.agriculture.config.urls import agro_urls
from earthdaily.agriculture.core.api_utils import (
    export_results,
    filter_entities,
    normalize_with_metadata,
    retry_with_backoff_no_retry_on_400,
)
from earthdaily.agriculture.core.base_extractor import BaseExtractor, cache_single_entity, requires_token
from earthdaily.agriculture.core.choices import MergeMode
from earthdaily.agriculture.core.geometry import validate_wkt
from earthdaily.agriculture.core.results import BulkResult

# Allowed values: one list each, read by the validator (BaseExtractor._check_choice)
# and by generate_ai_context. Declared here, never repeated in a docstring.
HotspotMapType = Literal["vegetation", "zoning", "elevation"]
HotspotVegetationIndex = Literal["NDVI", "EVI", "CVI", "CVIN", "GNDVI", "NDMI", "NDWI", "S2REP"]
HotspotType = Literal["Polygon", "Zone"]
HotspotPosition = Literal["PointOnSurface", "Maximum", "Minimum", "Average", "Median"]
HotspotOutputFormat = Literal["api", "shp.zip", "kml", "gml"]
HotspotOutputLayout = Literal["long", "wide"]

#: Per-hotspot columns, in this order, in both layouts.
HOTSPOT_FIELDS = ("segment_id", "position", "value", "hotspot_geometry")

#: map_type -> API route. The file formats call the same route + "/samples".
HOTSPOT_ROUTES = {
    "vegetation": "/hotspots-processor/vegetation",
    "zoning": "/hotspots-processor/management-zones",
    "elevation": "/hotspots-processor/topology-map",
}

#: The SaMZ route caps ZonesCount and the image list at 20 (OpenAPI, 2026-12-11).
ZONING_MAX = 20


def require_hotspot_params(func):
    """Decorator to ensure hotspot parameters are set before running a method."""

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        if not hasattr(self, "hotspot_params") or self.hotspot_params is None:
            error_msg = "❌ No hotspot parameters found. Call setup_hotspot_parameters() first."
            self.logger.error(error_msg)
            raise RuntimeError(error_msg)
        return func(self, *args, **kwargs)

    return wrapper


def normalize_image_ids(image_id) -> list[str]:
    """Turn an entity's ``image_id`` into a list of ids.

    Accepts one id, a list / tuple, or a comma-separated string (the form a list takes
    once written to CSV). Never splits on ``|``: it is part of every image id
    (``sentinel-2-c1-l2a|S2B_...``).
    """
    if image_id is None:
        return []
    if isinstance(image_id, (list, tuple)):
        values = list(image_id)
    elif hasattr(image_id, "tolist") and not isinstance(image_id, str):  # numpy array
        values = list(image_id.tolist())
    else:
        try:
            if pd.isna(image_id):
                return []
        except (TypeError, ValueError):
            pass
        values = str(image_id).split(",")
    return [str(v).strip() for v in values if v is not None and str(v).strip()]


def _safe_name(text: str) -> str:
    """``text`` with the characters a file name cannot hold replaced by ``_``."""
    for char in '<>:"|?*/\\':
        text = text.replace(char, "_")
    return text


_IMAGE_DATE = re.compile(r"(?<!\d)(\d{8})(?!\d)")


def image_acquisition_date(image_id: str) -> str | None:
    """The acquisition date (``YYYYMMDD``) in an image id, or None.

    Reads the first valid 8-digit date of the scene name, the part after ``|``:
    ``S2B_T15TVG_20250927T170813_L2A`` -> ``20250927``,
    ``LC09_L2SP_026031_20250920_20250922_02_T1`` -> ``20250920`` (acquisition, then processing).
    """
    scene = str(image_id).rsplit("|", 1)[-1]
    for candidate in _IMAGE_DATE.findall(scene):
        try:
            parsed = datetime.strptime(candidate, "%Y%m%d")
        except ValueError:
            continue
        if 1972 <= parsed.year <= 2100:
            return candidate
    return None


def image_date_label(image_ids) -> str | None:
    """File-name label of an entity's images, or None when there is none (elevation).

    One image gives its date (``20250927``). Several give the first and last dates and the
    count (``20250901-20250927_3img``, or ``20250927_2img`` on one day). When a date cannot
    be read from an id, a short hash of the ids stands in (``img1a2b3c4d``), so two image
    lists never share a name by accident.
    """
    ids = normalize_image_ids(image_ids)
    if not ids:
        return None
    parsed = [image_acquisition_date(i) for i in ids]
    dates = [d for d in parsed if d is not None]
    if len(dates) < len(parsed):
        digest = hashlib.md5(",".join(ids).encode(), usedforsecurity=False).hexdigest()[:8]
        return f"img{digest}"
    if len(ids) == 1:
        return dates[0]
    first, last = min(dates), max(dates)
    span = first if first == last else f"{first}-{last}"
    return f"{span}_{len(ids)}img"


class HotspotExtractor(BaseExtractor):
    """
    Extracts hotspots (scouting points) from vegetation, management-zone or elevation maps.

    Calls the Hotspots processor: it splits the field into zones of a map and returns
    one representative point per zone (or per zone part), with the map value there.
    Used for guided scouting: the points show where to walk to check a field.
    Three map types: a vegetation index map of one or more images, a SaMZ management
    zone map built from 1 to 20 images, or the elevation map (no image needed).
    The ``image_id`` values come from CoverageExtractor, like FLMExtractor.

    Documentation: https://hotspots.aws.geosys.com/docs
    Notebook: https://github.com/earthdaily/Examples-and-showcases/blob/main/agriculture/EDAgriculture_Hotspot.ipynb
    OpenAPI: https://hotspots.aws.geosys.com/openapi.json
    Operation: POST /hotspots-processor/vegetation
    Operation: POST /hotspots-processor/management-zones
    Operation: POST /hotspots-processor/topology-map

    Args (setup_hotspot_parameters):
        map_type (HotspotMapType): Map the hotspots are computed on. Default: 'vegetation'
        vegetation_index (HotspotVegetationIndex): Index of the vegetation map; vegetation only. Default: 'NDVI'
        hotspot_type (HotspotType): 'Polygon' gives points per zone part, 'Zone' one point per zone. Default: 'Polygon'
        positions (list[HotspotPosition]): Where in each zone the point sits; ignored by zoning,
            which always returns PointOnSurface. Default: ['Median']
        zones_count (int): Number of zones the map is split into (1 to 20 for zoning; the API
            sets the limit for the other maps). Default: 5
        output_epsg (int): EPSG of the returned points, a positive integer. Default: 4326
        output_format (HotspotOutputFormat): 'api' returns the points as rows; 'shp.zip', 'kml'
            and 'gml' save one file per entity (the /samples routes), named after the entity,
            map, image date(s) and zone count. Default: 'api'
        output_layout (HotspotOutputLayout): Shape of the 'api' result: 'long' gives one row per
            hotspot, 'wide' one row per entity with numbered hotspot_{i}_* columns, handy as the
            input of a next workflow step. Default: 'long'
        output_path (str): Directory for files. Default for file formats: <results dir>/maps,
            which follows EDAGRO_OUTPUT_PREFIX.
        partial_frequency (int): How often to save partial results. Default: 50
        use_cache (bool): Reuse cached API responses and cache new results to avoid
            re-fetching. A hit needs the same parameters, id, geometry and image list.
            None keeps the cache off for hotspots. Default: None

    Entity fields (via column_mapping):
        id, geometry (required);
        image_id (required except for elevation: one id or a list of ids from CoverageExtractor)

    Output columns:
        Varies by output_format and output_layout.
        api, long: entity_id, map_type, vegetation_index, hotspot_type, image_id, segment_id, position,
            value, hotspot_geometry
        api, wide: entity_id, map_type, vegetation_index, hotspot_type, image_id, hotspot_count,
            hotspot_{i}_segment_id, hotspot_{i}_position, hotspot_{i}_value, hotspot_{i}_geometry
        file: entity_id, map_type, status, output_format, file_count, total_size_bytes, zip_size_bytes,
            saved_files

    Constraints:
        - zones_count must be 1 to 20 for map_type='zoning'.
        - map_type='zoning' takes at most 20 image ids per entity.
    """

    #: Auth0 token accepted on prod (measured 2026-12-15). Preprod answers a plain 403 to
    #: the Auth0 token, which does not trigger the Geosys fallback: on preprod, set
    #: auth_provider="geosys" (or EDAGRO_AUTH_PROVIDER=geosys) until it is enabled there.
    AUTH0_SUPPORTED = True

    #: The hotspots depend on the field and its images, not only on the id: with the
    #: cache on, a new geometry or image list for a known id is fetched again.
    CACHE_INPUT_FIELDS = ("geometry", "image_id")

    def __init__(self, bearer_token, token_expiration, config, workflow_ref=None):
        super().__init__(bearer_token, token_expiration, config, workflow_ref)

        self.hotspot_params = None
        self.hotspot_url = agro_urls["hotspot_url"][self.env]

        self.logger.debug(f"Hotspot URL configured: {self.hotspot_url}")
        self.logger.info(f"📍 HotspotExtractor ready for {self.env} environment")

    # -------------------------------------------------------------------------
    # SETUP
    # -------------------------------------------------------------------------

    def setup_hotspot_parameters(
        self,
        map_type: HotspotMapType = "vegetation",
        vegetation_index: HotspotVegetationIndex = "NDVI",
        hotspot_type: HotspotType = "Polygon",
        positions: list[HotspotPosition] | tuple = ("Median",),
        zones_count=5,
        output_epsg=4326,
        output_format: HotspotOutputFormat = "api",
        output_layout: HotspotOutputLayout = "long",
        output_path=None,
        partial_frequency=50,
        column_mapping=None,
        output_mapping=None,
        exclude_columns=None,
        output_columns=None,
        use_cache=None,
    ):
        """
        Configure parameters for hotspot extraction.

        Args:
            map_type (HotspotMapType): Map the hotspots are computed on. Default: 'vegetation'
            vegetation_index (HotspotVegetationIndex): Index of the vegetation map; vegetation only. Default: 'NDVI'
            hotspot_type (HotspotType): 'Polygon' gives points per zone part, 'Zone' one point per zone. Default: 'Polygon'
            positions (list[HotspotPosition]): Where in each zone the point sits. A single string is
                accepted. Ignored by zoning. Default: ['Median']
            zones_count (int): Number of zones the map is split into (1 to 20 for zoning; the API
                sets the limit for the other maps). Default: 5
            output_epsg (int): EPSG of the returned points, a positive integer. Default: 4326
            output_format (HotspotOutputFormat): 'api' (rows) or a file format saved per entity. Default: 'api'
            output_layout (HotspotOutputLayout): 'long' (one row per hotspot) or 'wide' (one row per
                entity, hotspots numbered 1..n by zone then position). Used with output_format='api'. Default: 'long'
            output_path (str): Directory for files. Default for file formats: <results dir>/maps.
            partial_frequency (int): How often to save partial results. Default: 50
            column_mapping (dict): Column name overrides.
            output_mapping (dict): Output column renames.
            exclude_columns (list): Columns to exclude from output.
            output_columns (list): Whitelist of output columns.
            use_cache (bool): Whether to use caching. A hit needs the same parameters, id,
                geometry and image list. Default: None (off for hotspots).
        """
        log = self.get_contextualized_logger("SETUP")
        log.info("Configuring hotspot parameters...")

        map_type = self._check_choice("map_type", map_type, HotspotMapType)
        vegetation_index = self._check_choice("vegetation_index", vegetation_index, HotspotVegetationIndex)
        hotspot_type = self._check_choice("hotspot_type", hotspot_type, HotspotType)
        output_format = self._check_choice("output_format", output_format, HotspotOutputFormat)
        output_layout = self._check_choice("output_layout", output_layout, HotspotOutputLayout)

        if isinstance(positions, str):
            positions = [positions]
        elif positions is None:
            positions = ["Median"]
        positions = list(self._check_choices("positions", list(positions), HotspotPosition))
        if not positions:
            error_msg = "Invalid positions: give at least one position."
            log.error(error_msg)
            raise ValueError(error_msg)

        if isinstance(zones_count, bool) or not isinstance(zones_count, int) or zones_count < 1:
            error_msg = f"Invalid zones_count={zones_count}. Must be an integer >= 1."
            log.error(error_msg)
            raise ValueError(error_msg)
        if map_type == "zoning" and zones_count > ZONING_MAX:
            error_msg = f"Invalid zones_count={zones_count}. map_type='zoning' takes 1 to {ZONING_MAX} zones."
            log.error(error_msg)
            raise ValueError(error_msg)
        if isinstance(output_epsg, bool) or not isinstance(output_epsg, int) or output_epsg < 1:
            error_msg = f"Invalid output_epsg={output_epsg!r}. Must be a positive integer EPSG code, such as 4326."
            log.error(error_msg)
            raise ValueError(error_msg)

        if map_type == "zoning" and positions != ["Median"]:
            log.warning("map_type='zoning' ignores positions: the API always returns PointOnSurface.")
        if map_type != "vegetation" and vegetation_index != "NDVI":
            log.warning(f"map_type='{map_type}' ignores vegetation_index='{vegetation_index}'.")

        if output_format != "api" and output_layout != "long":
            log.warning(f"output_layout='{output_layout}' only applies to output_format='api'; files are not reshaped.")

        if output_format != "api":
            # Defaults to <results dir>/maps (follows EDAGRO_OUTPUT_PREFIX).
            output_path = self.resolve_map_output_path(output_path, log)

        if column_mapping:
            self.set_column_mapping(column_mapping)

        self.apply_cache_setting(use_cache)

        self.hotspot_params = {
            "map_type": map_type,
            "vegetation_index": vegetation_index,
            "hotspot_type": hotspot_type,
            "positions": positions,
            "zones_count": zones_count,
            "output_epsg": output_epsg,
            "output_format": output_format,
            "output_layout": output_layout,
            "output_path": output_path,
            "partial_frequency": partial_frequency,
        }

        # Cache off by default, like Zoning. When on, the cache file follows these params
        # (zones_count, map_type, ...), a hit needs the same id, geometry and image list
        # (CACHE_INPUT_FIELDS), and _update_cache dedups on the keys below, which must tell
        # every output row apart: 'long' has one row per hotspot, and hotspot_type='Polygon'
        # gives several points for one zone and position, hence the geometry. 'wide' and
        # files: one row per entity.
        if use_cache is None:
            self.use_cache = False
        id_col = self.get_mapped_column("id")
        if output_format == "api" and output_layout == "long":
            self.cache_key_columns = [id_col, "image_id", "segment_id", "position", "hotspot_geometry"]
        else:
            self.cache_key_columns = [id_col]

        self.configure_output(
            output_mapping=output_mapping, exclude_columns=exclude_columns, output_columns=output_columns
        )

        log.success("✅ Hotspot parameters configured successfully")
        log.debug(f"Parameters: {self.hotspot_params}")

        print("📍 Hotspot parameters configured:")
        for k, v in self.hotspot_params.items():
            print(f"   {k}: {v}")

    def _cache_input_value(self, field, value):
        """Image ids hash alike in every form an entity can carry them (list, CSV text)."""
        if field == "image_id":
            return ",".join(normalize_image_ids(value))
        return super()._cache_input_value(field, value)

    # -------------------------------------------------------------------------
    # REQUEST BUILDING
    # -------------------------------------------------------------------------

    def _hotspot_image_ids(self, entity_data, params, entity_id):
        """The entity's image ids, validated for the map type ([] for elevation)."""
        if params["map_type"] == "elevation":
            return []
        image_ids = normalize_image_ids(self.get_entity_value(entity_data, "image_id"))
        if not image_ids:
            raise ValueError(
                f"❌ entity_data for {entity_id} must include an 'image_id' field for map_type='{params['map_type']}'."
            )
        if params["map_type"] == "zoning" and len(image_ids) > ZONING_MAX:
            raise ValueError(
                f"❌ map_type='zoning' takes at most {ZONING_MAX} image ids; entity {entity_id} has {len(image_ids)}."
            )
        for img_id in image_ids:
            parts = img_id.split("|")
            if len(parts) < 2 or not all(part.strip() for part in parts):
                raise ValueError(f"❌ Invalid image_id format for entity {entity_id}: {img_id}")
        return image_ids

    def build_hotspot_request(self, entity_data, params=None):
        """Build ``(url, query, payload)`` for one entity, without calling the API.

        Args:
            entity_data (dict|Series): Entity with 'id', 'geometry' and, except for
                elevation, 'image_id'.
            params (dict, optional): Override of ``self.hotspot_params``.

        Returns:
            tuple[str, list[tuple[str, str]], dict]: URL, query parameters (a list, so
            ``Position`` can repeat) and JSON body.
        """
        params = params or self.hotspot_params
        entity_id = self.get_entity_value(entity_data, "id", "unknown")

        if not self.has_entity_field(entity_data, "geometry"):
            raise ValueError(f"❌ entity_data for {entity_id} must include a 'geometry' field in WKT format.")
        geometry = validate_wkt(self.get_entity_value(entity_data, "geometry"))
        image_ids = self._hotspot_image_ids(entity_data, params, entity_id)

        map_type = params["map_type"]
        url = f"{self.hotspot_url}{HOTSPOT_ROUTES[map_type]}"
        if params["output_format"] != "api":
            url += "/samples"

        query: list[tuple[str, str]] = []
        if map_type == "vegetation":
            query.append(("MapType", params["vegetation_index"]))
        query.append(("Type", params["hotspot_type"]))
        if map_type != "zoning":
            query.extend(("Position", p) for p in params["positions"])
        query.append(("ZonesCount", str(params["zones_count"])))
        query.append(("$epsg-out", str(params["output_epsg"])))
        if params["output_format"] != "api":
            query.append(("extension", params["output_format"]))

        payload = {"geometry": geometry}
        if image_ids:
            payload["image_id"] = image_ids
        return url, query, payload

    # -------------------------------------------------------------------------
    # API CALL
    # -------------------------------------------------------------------------

    @requires_token
    @require_hotspot_params
    def get_hotspot_api(self, entity_data, params=None):
        """
        Call the Hotspots API for a single entity.

        Args:
            entity_data (dict|Series): Entity with 'id', 'geometry' and, except for
                elevation, 'image_id' (one id, a list, or a comma-separated string).
            params (dict, optional): Override of ``self.hotspot_params``.

        Returns:
            dict (output_format='api') or requests.Response (file formats).
        """
        params = params or self.hotspot_params
        entity_id = self.get_entity_value(entity_data, "id", "unknown")
        log = self.get_contextualized_logger("API")

        url, query, payload = self.build_hotspot_request(entity_data, params)

        log.info(f"Requesting {params['map_type']} hotspots for entity {entity_id}")
        log.debug(f"API URL: {url} query={query}")
        log.debug(f"Payload: {payload}")
        try:
            response = requests.post(
                url,
                params=query,
                headers={"Authorization": f"Bearer {self.bearer_token}", "Accept": "*/*"},
                json=payload,
                timeout=180,
            )
            response.raise_for_status()
            log.success(f"✅ Hotspots retrieved for entity {entity_id}")
            if params["output_format"] != "api":
                log.debug(f"API response: binary content ({len(response.content)} bytes)")
                return response
            json_response = response.json()
            log.debug(f"API response: {json_response}")
            return json_response

        except requests.exceptions.Timeout as e:
            log.error(f"⏱️ Timeout requesting hotspots for entity {entity_id}: {e}")
            raise
        except requests.exceptions.HTTPError as e:
            assert e.response is not None  # raise_for_status sets e.response
            log.error(f"❌ HTTP error for entity {entity_id}: {e.response.status_code} - {e.response.text}")
            raise

    # -------------------------------------------------------------------------
    # FORMAT: API
    # -------------------------------------------------------------------------

    @require_hotspot_params
    def format_hotspot_json(self, response_json, params=None):
        """
        Turn the API's JSON into one row per hotspot.

        Args:
            response_json (dict): ``{"Metadata": {...}, "OutputData": {"Hotspots": [...]}}``.
            params (dict, optional): Override of ``self.hotspot_params``.

        Returns:
            pd.DataFrame: segment_id, position, value, hotspot_geometry plus the request's
            map_type, vegetation_index, hotspot_type and image_id. Empty when the API
            returned no hotspot.
        """
        params = params or self.hotspot_params
        if not isinstance(response_json, dict):
            return pd.DataFrame()
        hotspots = (response_json.get("OutputData") or {}).get("Hotspots") or []
        if not hotspots:
            return pd.DataFrame()

        metadata = response_json.get("Metadata") or {}
        image_ids = metadata.get("image_id") or []
        df = pd.DataFrame(
            {
                "segment_id": [h.get("segmentId") for h in hotspots],
                "position": [h.get("position") for h in hotspots],
                "value": pd.to_numeric([h.get("value") for h in hotspots], errors="coerce"),
                "hotspot_geometry": [h.get("geometry") for h in hotspots],
            }
        )
        df.insert(0, "map_type", params["map_type"])
        df.insert(1, "vegetation_index", params["vegetation_index"] if params["map_type"] == "vegetation" else None)
        df.insert(2, "hotspot_type", params["hotspot_type"])
        df.insert(3, "image_id", ",".join(map(str, image_ids)) if image_ids else None)
        return df

    @staticmethod
    def widen_hotspots(long_df):
        """
        Reshape one entity's hotspots (long, one row per hotspot) into one row.

        The hotspots are numbered 1..n by zone (``segment_id``), then position in the order
        the API returned them, so ``hotspot_1_*`` is always in the lowest zone. Numbers rather
        than zone names because ``hotspot_type='Polygon'`` gives several points for one zone
        and position. The request columns (map_type, vegetation_index, hotspot_type, image_id)
        stay single columns.

        Args:
            long_df (pd.DataFrame): Output of ``format_hotspot_json`` for ONE entity.

        Returns:
            pd.DataFrame: One row: the request columns, ``hotspot_count``, then
            ``hotspot_{i}_segment_id``, ``hotspot_{i}_position``, ``hotspot_{i}_value`` and
            ``hotspot_{i}_geometry`` for each hotspot.
        """
        if long_df is None or long_df.empty:
            return pd.DataFrame()
        ordered = long_df.sort_values("segment_id", kind="stable").reset_index(drop=True)
        row = {c: ordered[c].iloc[0] for c in long_df.columns if c not in HOTSPOT_FIELDS}
        row["hotspot_count"] = len(ordered)
        for i, hotspot in enumerate(ordered.itertuples(index=False), start=1):
            for field in HOTSPOT_FIELDS:
                name = "geometry" if field == "hotspot_geometry" else field
                row[f"hotspot_{i}_{name}"] = getattr(hotspot, field)
        return pd.DataFrame([row])

    # -------------------------------------------------------------------------
    # FORMAT: FILE
    # -------------------------------------------------------------------------

    def _hotspot_file_stem(self, entity_data, params):
        """``{name}_{id}_{map}_{images}_{zones}zones_hotspots``, safe for a file name."""
        entity_id = self.get_entity_value(entity_data, "id")
        entity_name = self.get_entity_value(entity_data, "name")
        map_label = params["vegetation_index"] if params["map_type"] == "vegetation" else params["map_type"]
        parts = [entity_name, entity_id, map_label] if entity_name else [entity_id, map_label]
        if params["map_type"] != "elevation":
            images = image_date_label(self.get_entity_value(entity_data, "image_id"))
            if images:
                parts.append(images)
        parts.append(f"{params['zones_count']}zones")
        parts.append("hotspots")
        return _safe_name("_".join(str(p) for p in parts))

    @require_hotspot_params
    def format_hotspot_file(self, entity_data, response, output_path=None, params=None):
        """
        Save a /samples response (shp.zip, kml or gml) for one entity.

        Files are named ``{name}_{id}_{map}_{images}_{zones}zones_hotspots.{ext}``, where
        ``{images}`` is the image date, or the date range and count of several images
        (see :func:`image_date_label`; absent for elevation), so runs with another image or
        zone count never overwrite each other. A shp.zip is unpacked: each member (.shp,
        .shx, .dbf, .prj, ...) is saved under that name; when several members share an
        extension (several layers), each also keeps its own name as a suffix. kml and gml
        are saved as they are.

        Args:
            entity_data (dict|Series): Entity with 'id' (and optionally 'name'), plus
                'image_id' for the file name.
            response (requests.Response): Raw response of get_hotspot_api.
            output_path (str, optional): Directory; defaults to the setup's output_path.
            params (dict, optional): Override of ``self.hotspot_params``.

        Returns:
            dict: status, output_format, saved_files, file_count, total_size_bytes (bytes
            written, extracted for a shp.zip), zip_size_bytes (the archive, shp.zip only)
            (or status='error' and error_message).
        """
        params = params or self.hotspot_params
        entity_id = self.get_entity_value(entity_data, "id")
        output_format = params["output_format"]
        log = self.get_contextualized_logger("FILE_SAVE")

        try:
            save_path = output_path or params.get("output_path") or self.output_path
            if not save_path:
                raise ValueError("No output path specified for file saving")

            filename = self._hotspot_file_stem(entity_data, params)

            saved_files = []
            zip_size_bytes = None
            if output_format == "shp.zip":
                zip_size_bytes = len(response.content)
                total_size_bytes = 0
                with ZipFile(BytesIO(response.content)) as zip_file:
                    members = [m for m in zip_file.namelist() if not m.endswith("/") and os.path.splitext(m)[1]]
                    ext_counts: dict[str, int] = {}
                    for member in members:
                        ext = os.path.splitext(member)[1].lower()
                        ext_counts[ext] = ext_counts.get(ext, 0) + 1
                    for member in members:
                        stem, ext = os.path.splitext(os.path.basename(member))
                        # Several layers share .shp/.dbf/...: keep each layer's own name too.
                        name = (
                            f"{filename}_{_safe_name(stem)}{ext}" if ext_counts[ext.lower()] > 1 else f"{filename}{ext}"
                        )
                        content = zip_file.read(member)
                        total_size_bytes += len(content)
                        saved_files.append(self.save_map_file(save_path, name, content))
                if not saved_files:
                    raise ValueError("No files found in the shapefile ZIP archive")
            elif output_format in ("kml", "gml"):
                total_size_bytes = len(response.content)
                saved_files.append(self.save_map_file(save_path, f"{filename}.{output_format}", response.content))
            else:
                raise ValueError(f"output_format='{output_format}' does not write a file")

            log.success(f"✅ Saved {len(saved_files)} file(s) for entity {entity_id} ({total_size_bytes} bytes)")
            return {
                "status": "downloaded",
                "output_format": output_format,
                "saved_files": saved_files,
                "file_count": len(saved_files),
                "total_size_bytes": total_size_bytes,
                "zip_size_bytes": zip_size_bytes,
            }
        except Exception as e:
            log.error(f"❌ Failed to save hotspot file for entity {entity_id}: {e}")
            return {"status": "error", "output_format": output_format, "error_message": f"Failed to save file: {e}"}

    # -------------------------------------------------------------------------
    # PROCESS SINGLE ENTITY
    # -------------------------------------------------------------------------

    @requires_token
    @require_hotspot_params
    @cache_single_entity("hotspot_params")
    def process_single_entity_hotspot(self, row, params=None):
        """
        Process hotspot extraction for a single entity, with retry.

        Args:
            row (dict|Series): Entity with id, geometry and (except elevation) image_id.
            params (dict, optional): Override parameters.

        Returns:
            dict: {"data": DataFrame or None, "error": dict or None}
        """
        if params is None:
            params = self.hotspot_params

        entity_id = self.get_entity_value(row, "id", "unknown")
        log = self.get_contextualized_logger("SINGLE_ENTITY")

        # Validate inputs up front: a bad row is reported, never sent.
        try:
            self.build_hotspot_request(row, params)
        except Exception as e:
            log.error(f"Invalid input for entity {entity_id}: {e}")
            return {"data": None, "error": {"message": str(e), "entity_id": entity_id}}

        try:
            raw_response = retry_with_backoff_no_retry_on_400(
                lambda: self.get_hotspot_api(row, params), max_retries=5, base_delay=1.0, max_delay=60.0
            )

            if params["output_format"] == "api":
                hotspot_df = self.format_hotspot_json(raw_response, params)
                if hotspot_df.empty:
                    return {"data": None, "error": {"message": "No hotspots returned", "entity_id": entity_id}}
                if params.get("output_layout", "long") == "wide":
                    hotspot_df = self.widen_hotspots(hotspot_df)
            else:
                file_result = self.format_hotspot_file(row, raw_response, params=params)
                if file_result.get("status") == "error":
                    return {
                        "data": None,
                        "error": {"message": file_result.get("error_message"), "entity_id": entity_id},
                    }
                hotspot_df = pd.DataFrame(
                    [
                        {
                            "map_type": params["map_type"],
                            "status": file_result["status"],
                            "output_format": file_result["output_format"],
                            "file_count": file_result["file_count"],
                            "total_size_bytes": file_result["total_size_bytes"],
                            "zip_size_bytes": file_result["zip_size_bytes"],
                            "saved_files": str(file_result["saved_files"]),
                        }
                    ]
                )

            hotspot_df.insert(0, "entity_id", entity_id)
            hotspot_df = normalize_with_metadata(row, hotspot_df)
            log.success(f"✅ Hotspots processed for entity {entity_id} ({len(hotspot_df)} row(s))")
            return {"data": hotspot_df, "error": None}

        except Exception as e:
            log.error(f"❌ Failed for entity {entity_id}: {e}")
            return {"data": None, "error": {"message": str(e), "entity_id": entity_id}}

    # -------------------------------------------------------------------------
    # BULK PROCESSING
    # -------------------------------------------------------------------------

    def process_hotspot_bulk_extraction_parallel(
        self,
        entity_list,
        params=None,
        max_workers=5,
        output_path=None,
        partial_frequency=50,
        fail_safe=False,
        filter_column=None,
        filter_value=None,
        filter_type="exclude",
        merge_existing: MergeMode | None = None,
        skip_export=False,
        prefix="hotspot",
        generate_report=False,
        report_options=None,
        use_cache=None,
        rate_limit=None,
    ) -> BulkResult:
        """
        Bulk hotspot extraction using threads + progress bar.

        Args:
            entity_list (pd.DataFrame): Entities with 'id', 'geometry' and (except elevation) 'image_id'.
            params (dict, optional): Hotspot parameters override.
            max_workers (int, optional): Number of threads to use.
            output_path (str, optional): Directory to save final CSV results.
            partial_frequency (int, optional): How often to save partial results.
            fail_safe (bool, optional): If True, per-entity failures are captured to
                ``failed_ids`` instead of aborting the run. Error tolerance only -- it does
                NOT change which entities are processed. To reprocess just the IDs a
                previous run recorded, set ``retry_failed_only`` (see BaseExtractor).
            filter_column (str, optional): Column name to filter entities by.
            filter_value (any, optional): Value to filter in the filter_column.
            filter_type (str, optional): 'exclude' to skip rows with filter_value, 'include' to process only rows with filter_value. Defaults to 'exclude'.
            merge_existing (str, optional): Merge strategy - 'auto', 'preserve', or 'mark'. If None, uses instance default.
            skip_export (bool, optional): If True, skip final export. Default: False.
            prefix (str, optional): Prefix for output filenames and failed IDs files. Default: "hotspot".
            generate_report (bool, optional): Generate HTML report. Default: False.
            report_options (dict, optional): Report configuration options.
            use_cache (bool, optional): Enable/disable caching for this call.
            rate_limit (float, optional): Requests per second for this run, shared by all
                ``max_workers`` threads. None (default) falls back to ``self.rate_limit``, then
                ``DEFAULT_RATE_LIMIT``; unset means no limit.

        Returns:
            dict: Contains results DataFrame, errors list, and summary statistics.
        """
        self._bulk_rate_limit = rate_limit  # read by _paced()
        kwargs = dict(
            entity_list=entity_list,
            max_workers=max_workers,
            output_path=output_path,
            partial_frequency=partial_frequency,
            fail_safe=fail_safe,
            filter_column=filter_column,
            filter_value=filter_value,
            filter_type=filter_type,
            merge_existing=merge_existing,
            skip_export=skip_export,
            prefix=prefix,
            generate_report=generate_report,
            report_options=report_options,
        )
        if use_cache is not None and use_cache:
            return self._bulk_with_cache(
                bulk_method=self._process_hotspot_bulk_extraction_parallel_inner,
                params=self.hotspot_params,
                params_kw=params,
                **kwargs,
            )
        return self._process_hotspot_bulk_extraction_parallel_inner(params_kw=params, **kwargs)

    @requires_token
    @require_hotspot_params
    def _process_hotspot_bulk_extraction_parallel_inner(
        self,
        entity_list,
        params_kw=None,
        max_workers=5,
        output_path=None,
        partial_frequency=50,
        fail_safe=False,
        filter_column=None,
        filter_value=None,
        filter_type="exclude",
        merge_existing: MergeMode | None = None,
        skip_export=False,
        prefix="hotspot",
        generate_report=False,
        report_options=None,
    ):
        """Inner bulk processing of entity hotspots using threads + progress bar."""
        params = params_kw or self.hotspot_params
        log = self.get_contextualized_logger("BULK_EXTRACTION")
        log.info("=" * 60)
        log.info(f"Starting bulk hotspot extraction: {prefix}")
        log.info("=" * 60)
        log.info(f"Total input entities: {len(entity_list)}")
        log.info(f"Max workers: {max_workers}")

        if merge_existing is None:
            merge_existing = self.merge_existing
        merge_existing = self._check_choice("merge_existing", merge_existing, MergeMode)

        filtered_entity_list, skipped_entities, skip_count = filter_entities(
            entity_list, filter_column, filter_value, filter_type
        )
        if skip_count > 0:
            log.info(f"Filtered out {skip_count} entities by {filter_column}={filter_value} ({filter_type})")

        # Resume mode is explicit (self.retry_failed_only) and never implied
        # by fail_safe -- see BaseExtractor._resolve_retry_entity_list.
        filtered_entity_list = self._resolve_retry_entity_list(
            filtered_entity_list, prefix, fail_safe=fail_safe, log=log
        )

        all_rows = []
        global_errors = []
        successful_calculations = 0
        total_calculations = 0
        buffer_rows = []
        buffer_errors = []
        failed_ids = []

        print(f"📍 Processing {prefix.upper()} for {len(filtered_entity_list)} entities in parallel...")
        if skip_count > 0:
            print(f"   ({skip_count} entities skipped by filter)")
        start_time = time.time()

        # One limiter per run, shared by every worker (a no-op without a rate limit).
        paced = self._paced(self.process_single_entity_hotspot)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_id = {
                executor.submit(paced, row, params): self.get_entity_value(row, "id")
                for _, row in filtered_entity_list.iterrows()
            }

            with tqdm(total=len(future_to_id), desc=f"📍 Processing {prefix.upper()}", unit="entity") as pbar:
                for future in as_completed(future_to_id):
                    total_calculations += 1
                    entity_id = future_to_id[future]

                    try:
                        result = future.result()
                        df = result.get("data")
                        error = result.get("error")

                        if df is not None and not df.empty:
                            successful_calculations += 1
                            all_rows.append(df)
                            buffer_rows.append(df)
                        else:
                            failed_ids.append(entity_id)

                        if error:
                            error_record = {"entity_id": entity_id, **error}
                            global_errors.append(error_record)
                            buffer_errors.append(error_record)
                            if entity_id not in failed_ids:
                                failed_ids.append(entity_id)
                            log.warning(f"Entity {entity_id}: Error - {error.get('message', 'Unknown error')}")

                    except Exception as e:
                        error_record = {"entity_id": entity_id, "error_message": str(e), "error_code": "THREAD_ERROR"}
                        global_errors.append(error_record)
                        buffer_errors.append(error_record)
                        failed_ids.append(entity_id)
                        log.error(f"Thread error for entity {entity_id}: {e}", exc_info=True)

                    if self.partial_path and partial_frequency > 0 and total_calculations % partial_frequency == 0:
                        partial_df = pd.concat(buffer_rows, ignore_index=True) if buffer_rows else pd.DataFrame()
                        export_results(
                            results_df=partial_df,
                            errors=buffer_errors,
                            output_path=self.partial_path,
                            prefix=prefix,
                            partial=True,
                            verbose=False,
                        )
                        log.info(f"💾 Partial results saved: {len(buffer_rows)} rows")
                        buffer_rows.clear()
                        buffer_errors.clear()

                    pbar.update(1)

        elapsed_time = time.time() - start_time
        log.success(f"⏱️ Total processing time: {elapsed_time:.2f} seconds")
        log.success(f"✅ Successful calculations: {successful_calculations}/{total_calculations}")
        print(f"\n⏱️ Total processing time: {elapsed_time:.2f} seconds")
        print(f"✅ Successful calculations: {successful_calculations}/{total_calculations}")

        results_df = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
        results_df = self._merge_with_skipped_entities(
            new_results_df=results_df, skipped_entities_df=skipped_entities, merge_mode=merge_existing, verbose=True
        )

        results_df, finalization_status = self._finalize_extraction(
            results_df=results_df,
            global_errors=global_errors,
            failed_ids=failed_ids,
            output_path=output_path,
            prefix=prefix,
            skip_export=skip_export,
            verbose=True,
            generate_report=generate_report,
            report_options=report_options,
            extraction_stats={
                "total_entities": len(entity_list),
                "total_calculations": total_calculations,
                "successful": successful_calculations,
                "failed": total_calculations - successful_calculations,
                "elapsed_seconds": elapsed_time,
                "parameters": getattr(self, "hotspot_params", {}),
                "entity_df": entity_list,
            },
        )
        log.info(f"Finalization status: {finalization_status}")
        log.success("🎉 Bulk hotspot extraction completed!")

        return {
            "results_df": results_df,
            "global_errors": global_errors,
            "total_entities": len(entity_list),
            "total_calculations": total_calculations,
            "successful_calculations": successful_calculations,
            "failed_calculations": total_calculations - successful_calculations,
            "failed_ids": failed_ids,
        }
