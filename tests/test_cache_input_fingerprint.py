"""
``BaseExtractor.CACHE_INPUT_FIELDS``: the entity cache can match on the input, not only the id.

By default a cache hit needs the same id. An extractor whose result depends on other entity
fields (Hotspot: geometry and image ids) lists them in ``CACHE_INPUT_FIELDS``; a hit then
needs the same id AND the same hash of those fields, so a new geometry for a known id is
fetched again instead of served stale.
"""

import time

import pandas as pd
import pytest

from earthdaily.agriculture.core.base_extractor import BaseExtractor

pytestmark = pytest.mark.public

SETUP = {"index": "NDVI"}
SQUARE = "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"
SQUARE_OTHER_START = "POLYGON ((1 0, 1 1, 0 1, 0 0, 1 0))"
BIGGER = "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))"


class _Recorder(BaseExtractor):
    """Minimal extractor whose bulk method records the entities it fetched."""

    def __init__(self, cache_dir):
        super().__init__("fake-token", time.time() + 3600, {"env": "prod", "cache_dir": str(cache_dir)})
        self.use_cache = True
        self.cache_key_columns = ["id"]
        self.fetched: list = []

    def _bulk(self, entity_list, params_kw=None):
        self.fetched.extend(entity_list["id"])
        return {
            "results_df": pd.DataFrame({"id": entity_list["id"], "area": entity_list["geometry"].str.len()}),
            "global_errors": [],
            "failed_ids": [],
        }

    def run(self, entities):
        return self._bulk_with_cache(entity_list=entities, bulk_method=self._bulk, params=SETUP)


class _Fingerprinted(_Recorder):
    CACHE_INPUT_FIELDS = ("geometry",)


def _entities(geometry):
    return pd.DataFrame({"id": ["a", "b"], "geometry": [geometry, SQUARE]})


def test_default_matches_on_id_only(tmp_path):
    """Without CACHE_INPUT_FIELDS nothing changes: a new geometry for a known id is a hit."""
    ex = _Recorder(tmp_path)
    ex.run(_entities(SQUARE))
    ex.run(_entities(BIGGER))
    assert ex.fetched == ["a", "b"]
    assert ex._cache_input_hash({"id": "a", "geometry": SQUARE}) is None


def test_fingerprint_refetches_only_the_changed_entity(tmp_path):
    ex = _Fingerprinted(tmp_path)
    ex.run(_entities(SQUARE))
    second = ex.run(_entities(BIGGER))
    assert ex.fetched == ["a", "b", "a"]  # b unchanged: served from the cache
    assert second["cache_hit"] == 1
    assert len(second["results_df"]) == 2  # the stale row of 'a' is not served
    assert "_input_hash" not in second["results_df"].columns


def test_fingerprint_ignores_how_the_geometry_is_written(tmp_path):
    ex = _Fingerprinted(tmp_path)
    ex.run(_entities(SQUARE))
    ex.run(_entities(SQUARE_OTHER_START))
    assert ex.fetched == ["a", "b"]


def test_cache_written_before_the_fingerprint_is_a_miss(tmp_path):
    ex = _Fingerprinted(tmp_path)
    ex._update_cache(pd.DataFrame({"id": ["a", "b"], "area": [1, 1]}), SETUP)  # rows without _input_hash
    ex.run(_entities(SQUARE))
    assert ex.fetched == ["a", "b"]


def test_same_id_two_inputs_are_both_kept(tmp_path):
    ex = _Fingerprinted(tmp_path)
    ex.run(_entities(SQUARE))
    ex.run(_entities(BIGGER))
    ex.run(_entities(SQUARE))  # back to the first geometry: still cached
    assert ex.fetched == ["a", "b", "a"]
