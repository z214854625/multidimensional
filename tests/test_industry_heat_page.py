from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


PAGE = Path(__file__).resolve().parents[1] / "views" / "industry_heat.py"


def test_page_waits_for_catalog_button_before_scanning():
    with patch("core.industry_heat.fetch_industry_catalog") as fetch_catalog:
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()

    assert not page.exception
    assert any("加载行业目录" in item.label for item in page.button)
    fetch_catalog.assert_not_called()
