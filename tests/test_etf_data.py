from copy import deepcopy
from datetime import datetime, timezone
import json
import subprocess
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from core import etf_data as etf
from test_multifactor import prices


def snapshot(code="512480", start="2020-01-01", end="2020-06-01"):
    frame = prices(100, 1)["000000"].reset_index().rename(columns={"index": "date"})
    frame["date"] = frame.date.dt.strftime("%Y-%m-%d")
    records = frame.to_dict("records")
    return {
        "schema_version": 1, "asset_type": "ETF", "code": code, "symbol": etf.ETF_UNIVERSE[code]["symbol"],
        "adjust": "qfq", "source": etf.SOURCES[1], "volume_unit": "fund_units",
        "requested_start": start, "requested_end": end,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "provider_warnings": [], "akshare_version": "test",
        "fingerprint": etf._checksum(records), "observations": records,
    }


def saved(tmp_path, data=None):
    data = data or snapshot()
    etf._save(tmp_path / f"{data['code']}_qfq.json", data)
    return data


def test_download_cache_then_offline_without_network_or_stock_cache(tmp_path):
    data = snapshot()
    with patch.object(etf, "_fetch_online", return_value=data) as fetch:
        frame, info = etf.load_etf_history("512480", "2020-01-01", "2020-06-01", cache_dir=tmp_path)
        assert info["cache_status"] == "network"
        assert fetch.call_count == 1
    path = tmp_path / "512480_qfq.json"
    before = path.read_bytes()
    with patch.object(etf, "_fetch_online") as fetch:
        offline, info = etf.load_etf_history("512480", "2020-01-01", "2020-06-01",
                                          cache_dir=tmp_path, offline=True)
        fetch.assert_not_called()
    pd.testing.assert_frame_equal(frame, offline)
    assert info["cache_status"] == "offline_snapshot"
    assert path.read_bytes() == before
    assert any("last observed" in warning for warning in info["warnings"])


def test_refresh_error_preserves_original_timestamp_and_bytes(tmp_path):
    data = saved(tmp_path)
    path = tmp_path / "512480_qfq.json"
    before = path.read_bytes()
    with patch.object(etf, "_fetch_online", side_effect=subprocess.TimeoutExpired("ETF", 10)):
        _, info = etf.load_etf_history("512480", "2020-01-01", "2020-06-01",
                                     refresh=True, cache_dir=tmp_path)
    assert info["cache_status"] == "fallback_cache"
    assert info["retrieved_at"] == data["retrieved_at"]
    assert path.read_bytes() == before


def test_incomplete_refresh_never_splices_adjustment_scales(tmp_path):
    data = saved(tmp_path)
    fresh = deepcopy(data)
    fresh["observations"] = fresh["observations"][5:]
    fresh["fingerprint"] = etf._checksum(fresh["observations"])
    with patch.object(etf, "_fetch_online", return_value=fresh):
        frame, info = etf.load_etf_history("512480", "2020-01-01", "2020-06-01",
                                         cache_dir=tmp_path, refresh=True)
    assert info["cache_status"] == "fallback_cache"
    assert len(frame) == len(data["observations"])
    assert "omits saved dates" in str(info["warnings"])


def test_requested_end_is_not_mistaken_for_actual_fresh_coverage(tmp_path):
    data = saved(tmp_path)
    assert data["observations"][-1]["date"] < data["requested_end"]
    with patch.object(etf, "_fetch_online", return_value=data) as fetch:
        _, info = etf.load_etf_history("512480", "2020-01-01", "2020-06-01", cache_dir=tmp_path)
        assert fetch.call_count == 1
        assert info["cache_status"] == "network"


def test_actual_coverage_and_fresh_time_reuse_the_cache(tmp_path):
    data = saved(tmp_path)
    with patch.object(etf, "_fetch_online") as fetch:
        _, info = etf.load_etf_history(
            "512480", "2020-01-01", data["observations"][-1]["date"], cache_dir=tmp_path,
        )
        fetch.assert_not_called()
        assert info["cache_status"] == "fresh_cache"


def test_identity_evidence_survives_snapshot_validation():
    data = snapshot("159611")
    data["source"] = etf.SOURCES[2]
    data["adjustment_evidence"] = {
        "source": "Sina/qfq.js", "symbol": "sz159611",
        "factors": {"total": 1, "data": [{"d": "1900-01-01", "f": "1", "s": "1", "u": "0"}]},
    }
    frame, _ = etf._validate_snapshot(data, "159611")
    assert len(frame) == len(data["observations"])


@pytest.mark.parametrize("key,value", [
    ("asset_type", "stock"), ("code", "000001"), ("symbol", "sz512480"),
    ("source", "unverified"), ("adjust", ""), ("volume_unit", "lots"),
    ("fingerprint", "corrupted"), ("retrieved_at", "2020-01-01"),
])
def test_wrong_identity_adjustment_or_checksum_rejected(key, value):
    data = snapshot()
    data[key] = value
    with pytest.raises(ValueError):
        etf._validate_snapshot(data, "512480")


def test_corrupt_offline_cache_does_not_trigger_a_fetch(tmp_path):
    saved(tmp_path, {**snapshot(), "fingerprint": "wrong"})
    with patch.object(etf, "_fetch_online") as fetch:
        with pytest.raises(ValueError, match="no valid offline"):
            etf.load_etf_history("512480", "2020-01-01", "2020-06-01", cache_dir=tmp_path, offline=True)
        fetch.assert_not_called()


def test_fetch_failure_never_silently_drops_an_etf_from_pool(tmp_path):
    with patch.object(etf, "_fetch_online", side_effect=OSError("offline")):
        with pytest.raises(RuntimeError, match="ETF download failed"):
            etf.load_etf_pool(cache_dir=tmp_path)


def test_registry_and_loader_reject_unknown_instruments(tmp_path):
    assert len({item["sector"] for item in etf.ETF_UNIVERSE.values()}) == len(etf.ETF_UNIVERSE)
    with pytest.raises(ValueError, match="known"):
        etf.load_etf_pool(["000300"], cache_dir=tmp_path)
    with pytest.raises(ValueError, match="known"):
        etf.load_etf_pool([], cache_dir=tmp_path)


def test_tencent_year_chunks_filter_outside_bars_and_use_explicit_qfq():
    response = Mock()
    response.json.return_value = {"code": 0, "data": {"sh512480": {"qfqday": [
        ["2020-12-31", "1", "1", "1.1", ".9", "10"],
        ["2021-01-04", "1", "1", "1.1", ".9", "20"],
    ]}}}
    with patch("requests.get", return_value=response) as fetch:
        frame, evidence = etf._fetch_tencent("sh512480", "2020-12-31", "2021-01-04")
    assert fetch.call_count == 2
    assert frame.date.tolist() == ["2020-12-31", "2021-01-04"]
    assert frame.volume.tolist() == [1000, 2000]
    assert evidence is None


def test_unadjusted_day_requires_independent_identity_evidence():
    response = Mock()
    response.json.return_value = {"code": 0, "data": {"sz159611": {"day": [
        ["2023-01-04", "1", "1", "1.1", ".9", "10"],
    ]}}}
    with patch("requests.get", return_value=response), patch.object(
        etf, "_identity_adjustment_evidence", side_effect=ValueError("Not identity"),
    ):
        with pytest.raises(ValueError, match="Not identity"):
            etf._fetch_tencent("sz159611", "2023-01-01", "2023-01-10")


def test_only_explicit_identity_factors_are_accepted():
    evidence = {"total": 1, "data": [{"d": "1900-01-01", "f": "1", "s": "1", "u": "0"}]}
    etf._validate_identity_factors(evidence)
    for key, value in [("s", "2"), ("f", "nan"), ("u", "0.1"), ("d", "2020-01-01")]:
        changed = deepcopy(evidence)
        changed["data"][0][key] = value
        with pytest.raises(ValueError):
            etf._validate_identity_factors(changed)
    data = snapshot()
    data["source"] = etf.SOURCES[2]
    with pytest.raises(ValueError, match="evidence"):
        etf._validate_snapshot(data, "512480")


def test_parser_uses_json_not_eval_and_checks_symbol():
    response = Mock()
    evidence = {"total": 1, "data": [{"d": "1900-01-01", "f": "1", "s": "1", "u": "0"}]}
    response.text = "var sz159611qfq=" + json.dumps(evidence) + "\n/* source comment */"
    with patch("requests.get", return_value=response):
        assert etf._identity_adjustment_evidence("sz159611")["factors"] == evidence
        with pytest.raises(ValueError, match="identity"):
            etf._identity_adjustment_evidence("sh512480")


def test_malformed_snapshot_and_out_of_request_dates_are_rejected():
    with pytest.raises(ValueError):
        etf._validate_snapshot([], "512480")
    data = snapshot()
    data["requested_start"] = "2020-03-01"
    with pytest.raises(ValueError, match="checksum or date range"):
        etf._validate_snapshot(data, "512480")
