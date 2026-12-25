import streamlit as st
import pandas as pd
import numpy as np
import akshare as ak
from datetime import datetime
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="A股ETF分钟行情测试", page_icon="📈", layout="wide")
st.title("A股 + ETF 免费分钟行情测试")
st.caption("仅用于数据接入测试和模拟研究；不连接证券账户，不构成投资建议。")

N_STOCK, N_ETF, B_STOCK, B_ETF = 100, 20, 10, 2

@st.cache_data(ttl=600, show_spinner=False)
def universes():
    s = ak.stock_zh_a_spot_em()
    e = ak.fund_etf_spot_em()
    s["成交额"] = pd.to_numeric(s["成交额"], errors="coerce")
    e["成交额"] = pd.to_numeric(e["成交额"], errors="coerce")
    s = s[~s["名称"].astype(str).str.contains("ST|退", na=False)]
    s = s.sort_values("成交额", ascending=False).head(N_STOCK)
    e = e.sort_values("成交额", ascending=False).head(N_ETF)
    return ([(str(r["代码"]).zfill(6), str(r["名称"])) for _, r in s.iterrows()],
            [(str(r["代码"]).zfill(6), str(r["名称"])) for _, r in e.iterrows()])

def clean(df, code, name, kind):
    if df is None or df.empty:
        return pd.DataFrame()
    x = df.rename(columns={"时间":"时间","开盘":"开盘","最高":"最高","最低":"最低",
                           "收盘":"收盘","成交量":"成交量","成交额":"成交额"}).copy()
    x["时间"] = pd.to_datetime(x["时间"], errors="coerce")
    for c in ["开盘","最高","最低","收盘","成交量","成交额"]:
        x[c] = pd.to_numeric(x[c], errors="coerce") if c in x else np.nan
    x = x.dropna(subset=["时间","收盘"]).sort_values("时间")
    if x.empty:
        return x
    x["代码"], x["名称"], x["类别"] = code, name, kind
    x["MA5"] = x["收盘"].rolling(5, min_periods=2).mean()
    x["MA10"] = x["收盘"].rolling(10, min_periods=3).mean()
    x["观察信号"] = np.where((x["收盘"] > x["MA5"]) & (x["MA5"] > x["MA10"]),
                           "观察买入候选", np.where(x["收盘"] < x["MA5"], "观察卖出", "观望"))
    return x[["时间","代码","名称","类别","开盘","最高","最低","收盘","成交量","成交额","MA5","MA10","观察信号"]]

@st.cache_data(ttl=45, show_spinner=False)
def stock_min(code):
    prefix = "sh" if code.startswith("6") else "sz"
    return ak.stock_zh_a_hist_min_em(symbol=prefix+code, period="1", adjust="")

@st.cache_data(ttl=45, show_spinner=False)
def etf_min(code):
    return ak.fund_etf_hist_min_em(symbol=code, period="1", adjust="")

if "bars" not in st.session_state:
    st.session_state.bars = {}
if "errors" not in st.session_state:
    st.session_state.errors = []

with st.sidebar:
    st.header("扫描设置")
    st.write("目标池：100只A股 + 20只ETF")
    st.write("每轮：10只A股 + 2只ETF")
    auto = st.checkbox("页面打开时每60秒刷新", value=False)
    go = st.button("立即获取当前批次", type="primary")
    st.caption("建议先手动测试。公开数据源可能限流，失败后请等待，不要连续点击。")

if auto:
    st_autorefresh(interval=60_000, key="refresh")

try:
    stocks, etfs = universes()
    batches = max((len(stocks)+B_STOCK-1)//B_STOCK, (len(etfs)+B_ETF-1)//B_ETF, 1)
    slot = int(datetime.now().timestamp()//60) % batches
    sb = stocks[slot*B_STOCK:(slot+1)*B_STOCK]
    eb = etfs[slot*B_ETF:(slot+1)*B_ETF]
    a,b,c = st.columns(3)
    a.metric("A股观察池", f"{len(stocks)}/100")
    b.metric("ETF观察池", f"{len(etfs)}/20")
    c.metric("轮询批次", f"{slot+1}/{batches}")
    st.caption("当前批次：" + "、".join(x[0] for x in sb+eb))
    if go or auto:
        errors, tasks = [], [("A股",x) for x in sb] + [("ETF",x) for x in eb]
        bar = st.progress(0)
        for i, (kind, (code,name)) in enumerate(tasks):
            try:
                raw = stock_min(code) if kind == "A股" else etf_min(code)
                result = clean(raw, code, name, kind)
                if not result.empty:
                    st.session_state.bars[code] = result.tail(30)
                else:
                    errors.append(f"{kind} {code}：暂无分钟数据")
            except Exception as ex:
                errors.append(f"{kind} {code}：{str(ex)[:120]}")
            bar.progress((i+1)/len(tasks))
        st.session_state.errors = errors
        st.session_state.last = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if "last" in st.session_state:
        st.caption("最近获取时间：" + st.session_state.last)
    if st.session_state.bars:
        data = pd.concat(st.session_state.bars.values(), ignore_index=True)
        latest = data.sort_values("时间").groupby("代码", as_index=False).tail(1)
        st.subheader("已获取标的最新分钟数据")
        st.dataframe(latest.sort_values("成交额", ascending=False), use_container_width=True, hide_index=True)
        st.subheader("最近分钟记录")
        st.dataframe(data.sort_values("时间", ascending=False).head(100), use_container_width=True, hide_index=True)
        st.download_button("下载分钟数据CSV", data.to_csv(index=False).encode("utf-8-sig"),
                           "minute_data.csv", "text/csv")
    else:
        st.info("还没有分钟数据。点击左侧“立即获取当前批次”开始。")
    if st.session_state.errors:
        with st.expander("本轮错误提示", expanded=True):
            for msg in st.session_state.errors:
                st.write("• " + msg)
except Exception as ex:
    st.error("免费行情读取失败：" + str(ex))
    st.info("可能是公开数据源限流、网络访问受限或接口变化。请稍后重试。")

st.warning("每轮只请求10只股票和2只ETF，约10轮覆盖目标池；不是120只每分钟全部更新。"
           "免费公开行情不保证实时性、完整性和连续可用。均线信号仅用于观察，不能识别真实主力资金。")
