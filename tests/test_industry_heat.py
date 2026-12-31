import pandas as pd

from core.industry_heat import add_industry_heat_score


def sample_frames(days=90):
    dates = pd.bdate_range("2026-01-02", periods=days)
    industry_rows = []
    member_rows = []
    for industry, slope in [("行业A", 1.0), ("行业B", 0.3)]:
        for i, current_date in enumerate(dates):
            industry_rows.append({
                "date": current_date,
                "industry": industry,
                "close": 100 + i * slope,
                "amount": 1000 + i,
                "net_inflow": 10,
                "expected_growth": 0.15 if industry == "行业A" else 0.05,
                "earnings_revision": 0.08 if industry == "行业A" else -0.02,
                "revenue_growth": 0.10,
                "profit_growth": 0.12,
                "pe_ttm": 20 if industry == "行业A" else 12,
                "pb": 2.5,
                "turnover": 0.04,
                "volatility": 0.20,
                "top5_concentration": 0.40,
            })
        for member_no in range(3):
            for i, current_date in enumerate(dates):
                member_rows.append({
                    "date": current_date,
                    "industry": industry,
                    "code": f"{industry}{member_no}",
                    "close": 100 + i * slope + member_no,
                    "amount": 100,
                    "is_limit_up": int(industry == "行业A" and i % 20 == 0),
                    "is_new_high": int(industry == "行业A" and i >= 60),
                })

    industry = pd.DataFrame(industry_rows)
    members = pd.DataFrame(member_rows)
    benchmark = pd.DataFrame({"date": dates, "close": range(100, 100 + days)})
    return industry, members, benchmark


def test_heat_score_contains_enhanced_factors_and_next_signal_date():
    industry, members, benchmark = sample_frames()
    result = add_industry_heat_score(industry, members, benchmark)

    assert {
        "trend_score", "breadth_score", "flow_score", "diffusion_score",
        "fundamental_score", "crowding_score", "heat_score", "stage",
        "signal_date",
    }.issubset(result.columns)
    assert result["heat_score"].notna().any()
    assert result["stage"].notna().all()
    assert result["signal_date"].notna().sum() == len(result) - 2


def test_missing_optional_fields_still_produces_a_score():
    industry, members, benchmark = sample_frames()
    industry = industry[["date", "industry", "close", "amount"]]
    members = members[["date", "industry", "code", "close", "amount"]]

    result = add_industry_heat_score(industry, members, benchmark)

    assert result["heat_score"].notna().any()
    assert result["fundamental_score"].isna().all()
    assert result["crowding_score"].isna().all()


def test_input_frames_are_not_mutated():
    industry, members, benchmark = sample_frames()
    originals = [frame.copy(deep=True) for frame in (industry, members, benchmark)]

    add_industry_heat_score(industry, members, benchmark)

    for actual, original in zip((industry, members, benchmark), originals):
        pd.testing.assert_frame_equal(actual, original)
