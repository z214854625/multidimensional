"""Streamlit 入口"""
import streamlit as st

st.set_page_config(page_title="股票量化分析", page_icon="📈", layout="wide")

# 强制主容器可滚动 + 滚动条可见（部分 Streamlit 版本会被 overflow:hidden 挡住）
st.markdown(
    """
    <style>
    /* 主内容区强制可滚动 */
    section[data-testid="stMain"], section.main {
        overflow-y: auto !important;
        height: auto !important;
        max-height: 100vh !important;
    }
    /* 顶部 header 不遮挡内容，留出底部 padding 防止任务栏遮挡 */
    .stApp {
        padding-bottom: 80px !important;
    }
    /* 滚动条样式（可见 + 顺手） */
    ::-webkit-scrollbar {
        width: 12px;
        height: 12px;
    }
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
    }
    ::-webkit-scrollbar-thumb {
        background: #888;
        border-radius: 6px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #555;
    }
    /* Firefox */
    * {
        scrollbar-width: thin;
        scrollbar-color: #888 #f1f1f1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

dashboard = st.Page("views/dashboard.py", title="自选股", icon="📊", default=True)
detail = st.Page("views/detail.py", title="个股详情", icon="🔍")
backtest = st.Page("views/backtest.py", title="策略回测", icon="⚙️")
trend = st.Page("views/trend.py", title="技术信号汇总", icon="📈", url_path="trend")
multifactor = st.Page(
    "views/multifactor.py", title="多因子组合验证",
    icon=":material/analytics:", url_path="multifactor",
)
etf_rotation = st.Page(
    "views/etf_rotation.py", title="低相关赛道ETF轮动",
    icon=":material/account_tree:", url_path="etf-rotation",
)
industry_heat = st.Page(
    "views/industry_heat.py", title="行业热度追踪",
    icon=":material/monitoring:", url_path="industry-heat",
)
valuation = st.Page(
    "views/valuation.py", title="估值筛选",
    icon=":material/price_check:", url_path="valuation",
)

nav = st.navigation({
    "概览": [dashboard],
    "研究": [detail, valuation, trend, industry_heat, multifactor, etf_rotation],
    "工具": [backtest],
})
nav.run()
