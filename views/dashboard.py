"""自选股概览页"""
import os
import sys
from datetime import datetime

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import data_loader, watchlist

st.title("📊 自选股概览")

with st.expander("➕ 添加自选股", expanded=True):
    col_m, col_q, col_s, col_r = st.columns([1, 3, 1, 1])
    market = col_m.selectbox("市场", ["A", "HK", "US"], key="wl_market")
    query = col_q.text_input("搜索（代码/名称/拼音/首字母）", key="wl_query")
    search_clicked = col_s.button("🔍 搜索", key="wl_search_btn", type="primary")
    refresh_clicked = col_r.button("刷新报价", icon=":material/refresh:", key="wl_refresh_btn")
    if st.button("更新股票目录", icon=":material/sync:", key="wl_directory_refresh"):
        with st.spinner("拉取中（约 1-2 分钟）..."):
            try:
                data_loader.fetch_spot(market)
                st.success("刷新完成。")
                st.rerun()
            except Exception as e:
                st.error(f"刷新失败: {e}")

    # 显示行情最后更新时间
    last_ts = data_loader.get_spot_last_refresh(market)
    if last_ts:
        last_dt = datetime.fromtimestamp(last_ts).strftime("%Y-%m-%d %H:%M:%S")
        st.caption(f"ℹ️ {market} 市场股票列表最后更新：{last_dt}")
    else:
        st.caption(f"ℹ️ {market} 市场股票列表未缓存（首次搜索会拉取，约 1-2 分钟）")

    if (search_clicked or refresh_clicked) and query:
        with st.spinner("搜索中（使用缓存）..."):
            try:
                results = data_loader.search_stocks(query, market, limit=20)
            except Exception as e:
                st.error(f"搜索失败: {e}")
                results = None
        if results is not None and not results.empty:
            progress = st.progress(0, text="获取单股报价...")
            results = data_loader.refresh_realtime_quotes(
                results, market, progress=progress, force_refresh=refresh_clicked,
            )
            progress.empty()
        st.session_state["wl_results"] = (market, query, results)
    elif (search_clicked or refresh_clicked) and not query:
        st.warning("请输入搜索内容。")

    saved = st.session_state.get("wl_results")
    if saved and saved[:2] == (market, query) and saved[2] is not None:
        results = saved[2]
        if results.empty:
            st.warning("未找到匹配股票。")
        else:
            disp = results[[
                "code", "name", "latest_price", "change_pct", "quote_time", "source", "quote_status",
            ]].rename(columns={
                "code": "代码", "name": "名称", "latest_price": "报价", "change_pct": "涨跌幅(%)",
                "quote_time": "报价时间", "source": "来源", "quote_status": "报价状态",
            })
            st.dataframe(disp, width="stretch", hide_index=True)
            if results["cache_status"].isin(["fallback_cache", "unavailable"]).any():
                st.warning("部分报价刷新失败，旧缓存不代表当前价格。")
            options = [f"{r['code']}|{r['name']}" for _, r in results.iterrows()]
            sel = st.selectbox("选择股票加入自选", options=options, key="wl_sel")
            if st.button("➕ 加入自选", key="wl_add"):
                code, name = sel.split("|", 1)
                watchlist.add(code, market, name)
                st.success(f"已加入 {code} {name}")
                st.rerun()

st.subheader("我的自选股")
refresh_watchlist = st.button("刷新自选报价", icon=":material/refresh:", key="wl_quote_refresh")
wl = watchlist.list_all()
if not wl:
    st.info("暂无自选股，使用上方搜索并添加。")
else:
    rows = []
    for it in wl:
        try:
            quote = data_loader.get_realtime_quote_fresh(
                it["code"], it["market"], force_refresh=refresh_watchlist,
            )
        except Exception as exc:
            quote = {"cache_status": "unavailable", "warning": str(exc)}
        rows.append({
            "市场": it["market"], "代码": it["code"], "名称": it.get("name", ""),
            "报价": quote.get("latest_price"),
            "涨跌幅(%)": quote.get("change_pct"),
            "报价时间": quote.get("quote_time") or "未知",
            "来源": quote.get("source") or "无",
            "报价状态": data_loader.quote_status(quote),
        })
    st.dataframe(rows, width="stretch", hide_index=True)

    with st.expander("➖ 删除自选股"):
        if wl:
            options = [
                f"{it['market']}|{it['code']} {it.get('name','')}" for it in wl
            ]
            del_sel = st.selectbox("选择要删除的股票", options=options, key="wl_del_sel")
            if st.button("删除", key="wl_del_btn"):
                market_del, rest = del_sel.split("|", 1)
                code_del = rest.split()[0]
                watchlist.remove(code_del, market_del)
                st.success(f"已删除 {code_del}")
                st.rerun()

st.caption("⚠️ 行情数据有延迟，仅供研究使用，不构成投资建议。")
