"""Industry heat scoring and AkShare data adapters."""

from __future__ import annotations

from contextlib import redirect_stdout
import inspect
import sys

import numpy as np
import pandas as pd

from . import data_loader


INDUSTRY_OPTIONAL = (
    "net_inflow",
    "expected_growth",
    "earnings_revision",
    "revenue_growth",
    "profit_growth",
    "pe_ttm",
    "pb",
    "turnover",
    "volatility",
    "top5_concentration",
)
MEMBER_OPTIONAL = ("is_limit_up", "is_new_high")


def _require_columns(frame, columns, name):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} 缺少字段: {sorted(missing)}")


def _prepare_frame(frame, name, required):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{name} 必须是 pandas DataFrame")
    _require_columns(frame, required, name)
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"], errors="coerce").dt.normalize()
    if result["date"].isna().any():
        raise ValueError(f"{name}.date 存在无效日期")
    return result.drop_duplicates()


def _rank_by_date(frame, columns):
    for column in columns:
        if column not in frame:
            continue
        frame[f"{column}_rank"] = frame.groupby(
            "date", observed=True
        )[column].rank(pct=True, method="average")
    return frame


def _row_weighted_mean(frame, weights):
    numerator = pd.Series(0.0, index=frame.index)
    denominator = pd.Series(0.0, index=frame.index)
    for column, weight in weights.items():
        if column not in frame:
            continue
        valid = frame[column].notna()
        numerator = numerator.add(frame[column].fillna(0) * weight, fill_value=0)
        denominator = denominator.add(valid.astype(float) * weight, fill_value=0)
    return numerator.div(denominator.replace(0, np.nan))


def _classify_stage(row):
    trend_values = [
        row.get("ret20"),
        row.get("ret60"),
        row.get("excess20"),
        row.get("excess60"),
    ]
    trend_values = [value for value in trend_values if pd.notna(value)]
    threshold = max(2, len(trend_values) - 1)
    positive = (
        len(trend_values) >= 2
        and sum(value > 0 for value in trend_values) >= threshold
    )
    negative = (
        len(trend_values) >= 2
        and sum(value < 0 for value in trend_values) >= threshold
    )

    breadth20 = row.get("breadth20")
    breadth60 = row.get("breadth60")
    amount_ratio = row.get("amount_ratio")
    crowding = row.get("crowding_score")
    diffusion = any(
        pd.notna(value) and value >= threshold_value
        for value, threshold_value in (
            (row.get("limit_up_ratio"), 0.02),
            (row.get("new_high_ratio"), 0.10),
        )
    )

    if negative and pd.notna(breadth20) and breadth20 < 0.40:
        return "退潮期"
    if (
        pd.notna(crowding)
        and crowding >= 0.80
        and pd.notna(breadth20)
        and pd.notna(breadth60)
        and breadth20 < breadth60
    ):
        return "过热期"
    if (
        positive
        and pd.notna(amount_ratio)
        and amount_ratio >= 1.10
        and pd.notna(breadth20)
        and breadth20 < 0.50
    ):
        return "启动期"
    if positive and diffusion and pd.notna(breadth20) and breadth20 >= 0.50:
        return "扩散期"
    if (
        positive
        and pd.notna(breadth20)
        and breadth20 >= 0.60
        and pd.notna(amount_ratio)
        and amount_ratio >= 1.00
    ):
        return "主升期"
    return "观察期"


def add_industry_heat_score(industry_daily, member_daily, benchmark):
    """Calculate daily industry heat scores from already aligned data.

    Required columns:
        industry_daily: date, industry, close, amount
        member_daily: date, industry, code, close, amount
        benchmark: date, close

    Optional columns are accepted on the industry/member frames. Missing
    optional factors are ignored and the remaining weights are renormalized.
    """
    industry_daily = _prepare_frame(
        industry_daily, "industry_daily", ["date", "industry", "close", "amount"]
    )
    member_daily = _prepare_frame(
        member_daily, "member_daily",
        ["date", "industry", "code", "close", "amount"],
    )
    benchmark = _prepare_frame(benchmark, "benchmark", ["date", "close"])

    for column in INDUSTRY_OPTIONAL:
        if column not in industry_daily:
            industry_daily[column] = np.nan
    for column in MEMBER_OPTIONAL:
        if column not in member_daily:
            member_daily[column] = np.nan

    for column in ["close", "amount", *INDUSTRY_OPTIONAL]:
        industry_daily[column] = pd.to_numeric(
            industry_daily[column], errors="coerce"
        )
    for column in ["close", "amount", *MEMBER_OPTIONAL]:
        member_daily[column] = pd.to_numeric(member_daily[column], errors="coerce")
    benchmark["close"] = pd.to_numeric(benchmark["close"], errors="coerce")

    industry_daily = industry_daily.dropna(subset=["close", "amount"])
    member_daily = member_daily.dropna(subset=["close"])
    benchmark = benchmark.dropna(subset=["close"])

    industry_daily = industry_daily.drop_duplicates(
        ["date", "industry"], keep="last"
    ).sort_values(["industry", "date"])
    member_daily = member_daily.drop_duplicates(
        ["date", "industry", "code"], keep="last"
    ).sort_values(["industry", "code", "date"])
    benchmark = benchmark.drop_duplicates("date", keep="last").sort_values("date")

    industry_group = industry_daily.groupby("industry", observed=True)
    industry_daily["ret20"] = industry_group["close"].pct_change(20)
    industry_daily["ret60"] = industry_group["close"].pct_change(60)
    industry_daily["amount_ma20"] = industry_group["amount"].transform(
        lambda series: series.rolling(20, min_periods=10).mean()
    )
    industry_daily["amount_ratio"] = industry_daily["amount"] / industry_daily[
        "amount_ma20"
    ].replace(0, np.nan)
    industry_daily["flow_ratio"] = industry_daily["net_inflow"] / industry_daily[
        "amount"
    ].replace(0, np.nan)

    benchmark = benchmark.rename(columns={"close": "benchmark_close"})
    benchmark["benchmark_ret20"] = benchmark["benchmark_close"].pct_change(20)
    benchmark["benchmark_ret60"] = benchmark["benchmark_close"].pct_change(60)
    industry_daily = industry_daily.merge(
        benchmark[["date", "benchmark_ret20", "benchmark_ret60"]],
        on="date",
        how="left",
    )
    industry_daily["excess20"] = (
        industry_daily["ret20"] - industry_daily["benchmark_ret20"]
    )
    industry_daily["excess60"] = (
        industry_daily["ret60"] - industry_daily["benchmark_ret60"]
    )

    member_group = member_daily.groupby(["industry", "code"], observed=True)["close"]
    member_daily["ma20"] = member_group.transform(
        lambda series: series.rolling(20, min_periods=20).mean()
    )
    member_daily["ma60"] = member_group.transform(
        lambda series: series.rolling(60, min_periods=60).mean()
    )
    member_daily["ret5"] = member_group.transform(
        lambda series: series.pct_change(5, fill_method=None)
    )
    if member_daily["is_new_high"].isna().all():
        rolling_high = member_group.transform(
            lambda series: series.rolling(60, min_periods=20).max()
        )
        member_daily["is_new_high"] = member_daily["close"] >= rolling_high

    member_daily["above_ma20"] = member_daily["close"] > member_daily["ma20"]
    member_daily["above_ma60"] = member_daily["close"] > member_daily["ma60"]
    member_stats = member_daily.groupby(
        ["date", "industry"], observed=True
    ).agg(
        breadth20=("above_ma20", "mean"),
        breadth60=("above_ma60", "mean"),
        limit_up_ratio=("is_limit_up", "mean"),
        new_high_ratio=("is_new_high", "mean"),
        median_ret5=("ret5", "median"),
    ).reset_index()
    result = industry_daily.merge(
        member_stats, on=["date", "industry"], how="left"
    )

    rank_columns = [
        "ret20", "ret60", "excess20", "excess60", "amount_ratio",
        "breadth20", "breadth60", "flow_ratio", "limit_up_ratio",
        "new_high_ratio", "median_ret5", "expected_growth",
        "earnings_revision", "revenue_growth", "profit_growth", "pe_ttm",
        "pb", "turnover", "volatility", "top5_concentration",
    ]
    for column in rank_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result.loc[result["pe_ttm"] <= 0, "pe_ttm"] = np.nan
    result.loc[result["pb"] <= 0, "pb"] = np.nan
    result = _rank_by_date(result, rank_columns)

    result["trend_score"] = _row_weighted_mean(result, {
        "ret20_rank": 0.25, "ret60_rank": 0.25,
        "excess20_rank": 0.25, "excess60_rank": 0.25,
    })
    result["breadth_score"] = _row_weighted_mean(result, {
        "breadth20_rank": 0.50, "breadth60_rank": 0.50,
    })
    result["flow_score"] = _row_weighted_mean(result, {
        "amount_ratio_rank": 0.50, "flow_ratio_rank": 0.50,
    })
    result["diffusion_score"] = _row_weighted_mean(result, {
        "limit_up_ratio_rank": 0.40, "new_high_ratio_rank": 0.40,
        "median_ret5_rank": 0.20,
    })
    result["fundamental_score"] = _row_weighted_mean(result, {
        "expected_growth_rank": 0.30, "earnings_revision_rank": 0.40,
        "revenue_growth_rank": 0.15, "profit_growth_rank": 0.15,
    })
    result["crowding_score"] = _row_weighted_mean(result, {
        "pe_ttm_rank": 0.30, "pb_rank": 0.15, "turnover_rank": 0.25,
        "volatility_rank": 0.15, "top5_concentration_rank": 0.15,
    })

    result["heat_score"] = _row_weighted_mean(result, {
        "trend_score": 0.25, "breadth_score": 0.20, "flow_score": 0.20,
        "diffusion_score": 0.15, "fundamental_score": 0.10,
    })
    result["heat_score"] = (
        result["heat_score"] - result["crowding_score"].fillna(0) * 0.10
    ).clip(lower=0, upper=1)
    result["stage"] = result.apply(_classify_stage, axis=1)

    result = result.sort_values(["industry", "date"]).reset_index(drop=True)
    result["signal_date"] = result.groupby(
        "industry", observed=True
    )["date"].shift(-1)
    return result.sort_values(
        ["date", "heat_score"], ascending=[True, False]
    ).reset_index(drop=True)


def _call_akshare(function, **kwargs):
    """Call endpoints that may print request diagnostics to stdout."""
    with redirect_stdout(sys.stderr):
        if "timeout" in inspect.signature(function).parameters:
            kwargs["timeout"] = 15
        return function(**kwargs)


def _rename_first(frame, target, candidates):
    for column in candidates:
        if column in frame.columns:
            frame = frame.rename(columns={column: target})
            break
    return frame


def normalize_industry_catalog(frame):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("industry_catalog 必须是 pandas DataFrame")
    frame = frame.copy()
    frame = _rename_first(
        frame,
        "industry",
        [
            "industry",
            "name",
            "board_name",
            "industry_name",
            "\u677f\u5757\u540d\u79f0",
            "\u884c\u4e1a\u540d\u79f0",
            "\u540d\u79f0",
        ],
    )
    frame = _rename_first(
        frame,
        "symbol",
        [
            "symbol",
            "code",
            "board_code",
            "industry_code",
            "\u677f\u5757\u4ee3\u7801",
            "\u4ee3\u7801",
        ],
    )
    _require_columns(frame, ["industry"], "industry_catalog")
    if "symbol" not in frame:
        frame["symbol"] = frame["industry"]
    result = frame[["symbol", "industry"]].copy()
    result["symbol"] = result["symbol"].astype(str).str.strip()
    result["industry"] = result["industry"].astype(str).str.strip()
    return result[
        result["industry"].ne("") & result["symbol"].ne("")
    ].drop_duplicates("industry").sort_values("industry").reset_index(drop=True)


def normalize_industry_history(frame, industry):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("industry_history 必须是 pandas DataFrame")
    frame = frame.copy()
    frame = _rename_first(frame, "date", ["date", "\u65e5\u671f"])
    frame = _rename_first(
        frame, "close", ["close", "\u6536\u76d8", "\u6536\u76d8\u4ef7"]
    )
    frame = _rename_first(frame, "amount", ["amount", "\u6210\u4ea4\u989d"])
    frame = _rename_first(frame, "volume", ["volume", "\u6210\u4ea4\u91cf"])
    _require_columns(frame, ["date", "close"], "industry_history")
    if "amount" not in frame:
        if "volume" not in frame:
            raise ValueError("industry_history 缺少成交额或成交量")
        frame["amount"] = pd.to_numeric(frame["volume"], errors="coerce") * pd.to_numeric(
            frame["close"], errors="coerce"
        )
    result = frame[["date", "close", "amount"]].copy()
    result["industry"] = industry
    result["date"] = pd.to_datetime(result["date"], errors="raise").dt.normalize()
    result[["close", "amount"]] = result[["close", "amount"]].apply(
        pd.to_numeric, errors="coerce"
    )
    result = result.dropna(subset=["date", "close", "amount"])
    return result.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def normalize_industry_members(frame, industry):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("industry_members 必须是 pandas DataFrame")
    frame = frame.copy()
    frame = _rename_first(frame, "code", ["code", "symbol", "\u4ee3\u7801"])
    frame = _rename_first(frame, "name", ["name", "\u540d\u79f0"])
    _require_columns(frame, ["code"], "industry_members")
    result = frame[["code"] + (["name"] if "name" in frame else [])].copy()
    result["code"] = result["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    result = result.dropna(subset=["code"]).drop_duplicates("code")
    result["industry"] = industry
    return result.reset_index(drop=True)


def fetch_industry_catalog():
    import akshare as ak

    errors = []
    for name in ("stock_board_industry_name_em", "stock_board_industry_name_ths"):
        function = getattr(ak, name, None)
        if function is None:
            continue
        try:
            catalog = normalize_industry_catalog(_call_akshare(function))
            # THS uses 881xxx codes, while the downstream EM endpoints accept
            # EM board codes or industry names. Keep the name for this fallback.
            if name.endswith("_ths"):
                catalog["symbol"] = catalog["industry"]
            return catalog
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError("行业目录获取失败: " + "; ".join(errors))


def _fetch_industry_members(symbol, industry):
    import akshare as ak

    try:
        frame = _call_akshare(ak.stock_board_industry_cons_em, symbol=symbol)
    except Exception:
        if symbol == industry:
            raise
        frame = _call_akshare(ak.stock_board_industry_cons_em, symbol=industry)
    return normalize_industry_members(frame, industry)


def _fetch_industry_history(symbol, industry, start, end):
    import akshare as ak

    try:
        frame = _call_akshare(
            ak.stock_board_industry_hist_em,
            symbol=symbol,
            start_date=pd.Timestamp(start).strftime("%Y%m%d"),
            end_date=pd.Timestamp(end).strftime("%Y%m%d"),
            period="\u65e5k",
            adjust="",
        )
    except Exception:
        ths_history = getattr(ak, "stock_board_industry_index_ths", None)
        if ths_history is None:
            raise
        frame = _call_akshare(
            ths_history,
            symbol=industry,
            start_date=pd.Timestamp(start).strftime("%Y%m%d"),
            end_date=pd.Timestamp(end).strftime("%Y%m%d"),
        )
    return normalize_industry_history(frame, industry)


def load_industry_heat_data(
    industries,
    start,
    end,
    *,
    max_members=20,
    benchmark_symbol="sh000300",
):
    """Fetch selected industries and a bounded sample of their constituents."""
    if not industries:
        raise ValueError("至少选择一个行业")
    if max_members < 2:
        raise ValueError("max_members 至少为 2")

    industry_frames, member_frames, warnings = [], [], []
    for item in industries:
        symbol = item["symbol"] if isinstance(item, dict) else item[0]
        name = item["industry"] if isinstance(item, dict) else item[1]
        try:
            industry_frames.append(_fetch_industry_history(symbol, name, start, end))
            members = _fetch_industry_members(symbol, name).head(int(max_members))
        except Exception as exc:
            warnings.append(f"{name}: 行业数据获取失败: {exc}")
            continue

        for member in members.itertuples():
            try:
                history = data_loader.get_kline(
                    member.code, "A",
                    start=pd.Timestamp(start).strftime("%Y%m%d"),
                    end=pd.Timestamp(end).strftime("%Y%m%d"),
                    adjust="qfq",
                )
                history = history[["date", "close", "volume"]].copy()
                history["amount"] = history["close"] * history["volume"]
                history = history.drop(columns=["volume"])
                history["industry"] = name
                history["code"] = member.code
                member_frames.append(history)
            except Exception as exc:
                warnings.append(f"{name}/{member.code}: 成分股数据失败: {exc}")

    if not industry_frames or not member_frames:
        raise RuntimeError("没有获取到足够的行业或成分股历史数据")

    benchmark = data_loader.get_index_kline(
        symbol=benchmark_symbol,
        start=pd.Timestamp(start).strftime("%Y%m%d"),
        end=pd.Timestamp(end).strftime("%Y%m%d"),
    )[["date", "close"]]
    return (
        pd.concat(industry_frames, ignore_index=True),
        pd.concat(member_frames, ignore_index=True),
        benchmark,
        warnings,
    )
