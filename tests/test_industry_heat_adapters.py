import pandas as pd

from core.industry_heat import normalize_industry_catalog, normalize_industry_history


def test_normalize_industry_catalog_accepts_ths_name_and_code_columns():
    result = normalize_industry_catalog(
        pd.DataFrame({"name": ["银行"], "code": ["881155"]})
    )

    assert result.to_dict("records") == [
        {"symbol": "881155", "industry": "银行"}
    ]


def test_normalize_industry_history_accepts_chinese_akshare_columns():
    result = normalize_industry_history(
        pd.DataFrame(
            {
                "日期": ["2026-01-02"],
                "收盘": ["123.4"],
                "成交额": ["4567"],
            }
        ),
        "银行",
    )

    assert result.iloc[0]["industry"] == "银行"
    assert result.iloc[0]["close"] == 123.4
    assert result.iloc[0]["amount"] == 4567
