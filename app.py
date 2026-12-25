import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="A股 + ETF 量化模拟交易", page_icon="📈", layout="wide")
st.title("📈 A股 + ETF 智能量化模拟交易系统")
st.caption("第一阶段 MVP｜自动选股 · 自动信号 · 自动模拟买卖｜仅模拟，不连接真实证券账户")

REQUIRED = ["date", "symbol", "name", "asset_type", "open", "high", "low", "close", "volume", "amount"]

def prepare_data(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("缺少字段：" + ", ".join(missing))
    x = df.copy()
    x["date"] = pd.to_datetime(x["date"])
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x.dropna(subset=["date", "symbol", "close", "open", "volume", "amount"])
    x = x.sort_values(["symbol", "date"]).reset_index(drop=True)
    return x

def add_indicators(df):
    frames = []
    for symbol, g in df.groupby("symbol", sort=False):
        g = g.copy()
        g["ma5"] = g["close"].rolling(5).mean()
        g["ma20"] = g["close"].rolling(20).mean()
        g["ret5"] = g["close"].pct_change(5)
        g["vol_ma5"] = g["volume"].rolling(5).mean()
        g["vol_ratio"] = g["volume"] / g["vol_ma5"].replace(0, np.nan)
        # 仅为公开 OHLCV 数据构造的资金活跃度代理，不是真实机构/主力资金流
        g["money_proxy"] = np.sign(g["close"].diff()) * g["amount"]
        g["money_proxy_5"] = g["money_proxy"].rolling(5).sum()
        g["money_proxy_prev5"] = g["money_proxy"].shift(5).rolling(5).sum()
        g["score"] = (
            (g["close"] > g["ma5"]).astype(int) * 20
            + (g["ma5"] > g["ma20"]).astype(int) * 25
            + (g["ret5"] > 0.02).astype(int) * 20
            + (g["vol_ratio"] > 1.3).astype(int) * 15
            + (g["money_proxy_5"] > 0).astype(int) * 10
            + (g["money_proxy_5"] > g["money_proxy_prev5"]).astype(int) * 10
        )
        g["buy_signal"] = (g["score"] >= 70) & (g["close"] > g["ma20"])
        g["sell_signal"] = (g["close"] < g["ma5"]) | (g["score"] < 35)
        frames.append(g)
    return pd.concat(frames).sort_values(["date", "symbol"]).reset_index(drop=True)

def run_backtest(data, initial_cash=100000, max_positions=5, max_weight=0.10,
                 risk_budget=0.005, daily_loss_limit=0.02, fee_rate=0.0003,
                 slippage=0.001):
    cash = float(initial_cash)
    positions = {}
    trades = []
    daily_rows = []
    peak = initial_cash
    paused = False
    dates = sorted(data["date"].unique())

    # 信号在当日收盘后计算，下一交易日开盘模拟成交，避免使用未来数据
    by_date = {d: g.set_index("symbol") for d, g in data.groupby("date")}
    for i, day in enumerate(dates):
        today = by_date[day]
        # 次日开盘执行前一日信号
        if i > 0 and not paused:
            prev = by_date[dates[i-1]]
            # 先处理卖出
            for sym in list(positions):
                if sym in prev.index and bool(prev.loc[sym, "sell_signal"]) and sym in today.index:
                    row = today.loc[sym]
                    p = positions.pop(sym)
                    px = float(row["open"]) * (1 - slippage)
                    qty = p["qty"]
                    gross = qty * px
                    fee = gross * fee_rate
                    cash += gross - fee
                    trades.append([day, sym, p["name"], "卖出", qty, px, fee, "前一交易日卖出信号"])
            # 再处理买入
            candidates = prev[prev["buy_signal"]].sort_values("score", ascending=False)
            for sym, sig in candidates.iterrows():
                if len(positions) >= max_positions or sym in positions or sym not in today.index:
                    continue
                row = today.loc[sym]
                px = float(row["open"]) * (1 + slippage)
                if not np.isfinite(px) or px <= 0:
                    continue
                equity = cash + sum(v["qty"] * (float(today.loc[s, "open"]) if s in today.index else v["last"]) for s, v in positions.items())
                # 单笔风险预算用于仓位上限估算；暂以 5% 风险止损距离作为初始模型
                risk_cash = equity * risk_budget
                qty_by_risk = int(risk_cash / max(px * 0.05, 0.01))
                qty_by_weight = int(equity * max_weight / px)
                qty = min(qty_by_risk, qty_by_weight, int(cash / (px * (1 + fee_rate))))
                # A股按100股整数手；ETF先采用100份整数单位的保守统一模拟规则
                qty = (qty // 100) * 100
                if qty <= 0:
                    continue
                cost = qty * px
                fee = cost * fee_rate
                cash -= cost + fee
                positions[sym] = {"qty": qty, "entry": px, "name": str(sig["name"]), "last": px}
                trades.append([day, sym, str(sig["name"]), "买入", qty, px, fee, "前一交易日买入信号"])
        # 收盘估值
        market_value = 0.0
        for sym, p in positions.items():
            if sym in today.index:
                p["last"] = float(today.loc[sym, "close"])
            market_value += p["qty"] * p["last"]
        equity = cash + market_value
        peak = max(peak, equity)
        drawdown = equity / peak - 1 if peak else 0
        daily_rows.append([day, cash, market_value, equity, equity / initial_cash - 1, drawdown, len(positions)])
        day_return = (daily_rows[-1][3] / daily_rows[-2][3] - 1) if len(daily_rows) > 1 else 0
        if day_return <= -daily_loss_limit:
            paused = True

    # 最后一天按收盘价估值，不强制平仓
    curve = pd.DataFrame(daily_rows, columns=["日期", "现金", "持仓市值", "总资产", "累计收益率", "回撤", "持仓数"])
    ledger = pd.DataFrame(trades, columns=["日期", "代码", "名称", "方向", "数量", "模拟成交价", "费用", "原因"])
    return curve, ledger, positions, cash

with st.sidebar:
    st.header("模拟账户设置")
    initial_cash = st.number_input("初始模拟资金（元）", min_value=10000, value=100000, step=10000)
    max_positions = st.slider("最多持仓数量", 1, 10, 5)
    max_weight = st.slider("单只标的最大仓位", 0.02, 0.30, 0.10, 0.01)
    risk_budget = st.slider("单笔风险预算（占权益）", 0.001, 0.02, 0.005, 0.001)
    daily_loss_limit = st.slider("单日亏损暂停阈值", 0.005, 0.05, 0.02, 0.005)
    fee_rate = st.number_input("模拟费率（单边，简化参数）", min_value=0.0, value=0.0003, format="%.4f")
    slippage = st.number_input("模拟滑点", min_value=0.0, value=0.001, format="%.4f")

st.subheader("1. 导入行情数据")
st.write("上传 CSV。第一版使用日线数据；建议至少包含 60 个交易日。")
uploaded = st.file_uploader("选择行情 CSV", type=["csv"])
st.caption("字段：date,symbol,name,asset_type,open,high,low,close,volume,amount。金额 amount 建议使用人民币元。")

if uploaded:
    try:
        raw = pd.read_csv(uploaded)
        data = add_indicators(prepare_data(raw))
        st.success(f"已载入 {data['symbol'].nunique()} 个标的，{data['date'].nunique()} 个交易日。")
        latest_day = data["date"].max()
        latest = data[data["date"] == latest_day].sort_values("score", ascending=False)
        st.subheader(f"2. 最新选股扫描（数据日期：{latest_day:%Y-%m-%d}）")
        view = latest[["symbol", "name", "asset_type", "close", "score", "vol_ratio", "ret5", "buy_signal", "sell_signal"]].copy()
        view.columns = ["代码", "名称", "类别", "收盘价", "评分", "量比", "5日涨跌幅", "买入候选", "卖出信号"]
        view["5日涨跌幅"] = (view["5日涨跌幅"] * 100).round(2).astype(str) + "%"
        st.dataframe(view.head(30), use_container_width=True, hide_index=True)
        st.caption("资金活跃度是 OHLCV 代理指标，不等同于交易所披露的机构资金流或真实主力持仓。")

        st.subheader("3. 自动模拟回测")
        if st.button("运行模拟交易", type="primary"):
            curve, ledger, positions, cash = run_backtest(
                data, initial_cash, max_positions, max_weight, risk_budget,
                daily_loss_limit, fee_rate, slippage
            )
            final_equity = float(curve.iloc[-1]["总资产"])
            total_ret = final_equity / initial_cash - 1
            max_dd = float(curve["回撤"].min())
            c1, c2, c3 = st.columns(3)
            c1.metric("期末模拟资产", f"¥{final_equity:,.2f}")
            c2.metric("累计收益率", f"{total_ret:.2%}")
            c3.metric("最大回撤", f"{max_dd:.2%}")
            st.line_chart(curve.set_index("日期")[["总资产"]])
            st.subheader("每日账户曲线")
            st.dataframe(curve.tail(30), use_container_width=True, hide_index=True)
            st.subheader("模拟成交记录")
            st.dataframe(ledger, use_container_width=True, hide_index=True)
            st.subheader("期末持仓")
            if positions:
                pview = pd.DataFrame([{"代码": k, "名称": v["name"], "数量": v["qty"], "成本价": v["entry"], "最新估值价": v["last"]} for k,v in positions.items()])
                st.dataframe(pview, use_container_width=True, hide_index=True)
            else:
                st.info("回测结束时没有持仓。")
            st.download_button("下载成交记录 CSV", ledger.to_csv(index=False).encode("utf-8-sig"), "paper_trades.csv", "text/csv")
    except Exception as e:
        st.error(f"数据处理失败：{e}")
else:
    st.info("请先上传行情 CSV。尚未连接实时行情，因此当前不会显示实时选股或真实资金流向。")
    st.subheader("示例 CSV 格式")
    sample = pd.DataFrame([
        ["2026-01-05","600000","浦发银行","股票",10.0,10.2,9.9,10.1,1200000,12000000],
        ["2026-01-06","600000","浦发银行","股票",10.1,10.3,10.0,10.2,1500000,15300000],
    ], columns=REQUIRED)
    st.dataframe(sample, use_container_width=True, hide_index=True)
