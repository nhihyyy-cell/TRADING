from __future__ import annotations

import io
import itertools
import os
from dataclasses import asdict, dataclass, replace
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.optimize import brentq, minimize
from sklearn.covariance import LedoitWolf

try:
    from google import genai
except ImportError:
    genai = None


# ---------------------------------------------------------------------------
# Page config & minimal styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HOSE RSI + MACD Portfolio Optimizer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .hero-box {
            background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 60%, #0ea5e9 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.2rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
        }
        .hero-box h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.8rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-box p {
            margin: 0;
            font-size: 0.96rem;
            color: #e0f2fe;
        }
        .badge-ok {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            background: #dcfce7;
            color: #166534;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .badge-warn {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            background: #fef3c7;
            color: #92400e;
            font-size: 0.8rem;
            font-weight: 600;
        }
        div[data-testid="stMetric"] {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }
        @media (prefers-color-scheme: dark) {
            div[data-testid="stMetric"] {
                background: #1e293b;
                border-color: #334155;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Strategy configuration & core engine (aligned with the reference notebook)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    rsi_min: float = 50.0
    rsi_max: float = 80.0
    weight_rsi: float = 0.5
    top_n: int = 5
    max_weight: float = 0.25
    lookback: int = 126


DEFAULT_GRID = {
    "rsi_period": [10, 14],
    "macd_tuple": [(12, 26, 9), (8, 21, 5)],
    "weight_rsi": [0.3, 0.5, 0.7],
    "max_weight": [0.20, 0.30],
    "lookback": [63, 126],
}

DEFAULT_CSV_CANDIDATES = [
    "HOSE_2020_2023.csv",
    "data/HOSE_2020_2023.csv",
]

GEMINI_SYSTEM_INSTRUCTION = """Bạn là chuyên gia phân tích định lượng (Quantitative Portfolio Analyst) am hiểu thị trường chứng khoán Việt Nam (HOSE) và quản trị rủi ro danh mục.

Nhiệm vụ của bạn:
- Giải thích và phân tích kết quả backtest chiến lược "RSI + MACD → Top N → Minimum Variance (Ledoit-Wolf)" một cách chính xác, súc tích, dễ hiểu bằng tiếng Việt.
- Chỉ dựa trên các số liệu, tham số và nhật ký được cung cấp trong ngữ cảnh; TUYỆT ĐỐI không tự bịa số liệu, không khẳng định chắc chắn về tương lai.
- Nêu rõ sự khác biệt giữa tối ưu vòng ngoài (Grid Search theo Sharpe trên Training) và tối ưu vòng trong (phân bổ Minimum Variance hàng tháng).
- Luôn chủ động cảnh báo rủi ro thực tế: overfitting, survivorship bias (nếu không có lịch sử thành viên), chi phí giao dịch, thanh khoản (volume = 0), lô giao dịch, trần/sàn, thuế và chu kỳ thanh toán T+2.5.
- Luôn nhắc đây là kết quả mô phỏng nghiên cứu, không phải khuyến nghị đầu tư tài chính.
"""


def find_local_csv() -> Optional[str]:
    for path in DEFAULT_CSV_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


@st.cache_data(show_spinner=False)
def make_demo_data() -> pd.DataFrame:
    """Synthetic dataset identical to the notebook's make_demo() function."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2017-01-02", "2023-12-29")
    tickers = [f"DEMO{i:02d}" for i in range(1, 16)]
    market = rng.normal(0.00025, 0.009, len(dates))
    frames = []
    for j, ticker in enumerate(tickers):
        phase = np.sin(np.arange(len(dates)) / 65 + j) * 0.0012
        r = market + phase + rng.normal(0.0002, 0.009 + j * 0.0004, len(dates))
        close = (15 + j) * np.exp(np.cumsum(r))
        op = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, len(dates)))
        frames.append(
            pd.DataFrame({"date": dates, "ticker": ticker, "Open": op, "Close": close})
        )
    return pd.concat(frames, ignore_index=True)


def prepare_data(
    raw: pd.DataFrame, date_format: Optional[str] = "%m/%d/%Y", adjusted: bool = True
) -> pd.DataFrame:
    df = raw.copy()
    df.columns = df.columns.str.strip().str.lower()
    op, cl = ("adj_open", "adj_close") if adjusted else ("open", "close")
    required = ["date", "ticker", op, cl]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc trong CSV: {sorted(missing)}")
    if "volume" in df.columns:
        required.append("volume")

    df = df[required].rename(columns={op: "Open", cl: "Close", "volume": "Volume"})
    if "Volume" in df.columns:
        df["Volume"] = pd.to_numeric(df["Volume"], errors="raise")
        if (~np.isfinite(df["Volume"]) | (df["Volume"] < 0)).any():
            raise ValueError("Khối lượng (volume) có giá trị thiếu hoặc âm.")

    if date_format:
        df["date"] = pd.to_datetime(df["date"], format=date_format, errors="raise")
    else:
        df["date"] = pd.to_datetime(df["date"], errors="raise")

    if df["date"].isna().any() or df["ticker"].isna().any():
        raise ValueError("Dữ liệu chứa giá trị thiếu ở cột date hoặc ticker.")

    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    if df["ticker"].eq("").any():
        raise ValueError("Phát hiện mã cổ phiếu (ticker) rỗng.")

    for col in ["Open", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if (~np.isfinite(df[col]) | (df[col] <= 0)).any():
            raise ValueError(f"Giá {col} có giá trị thiếu, <= 0 hoặc không hợp lệ.")

    if df.duplicated(["date", "ticker"]).any():
        dup_count = int(df.duplicated(["date", "ticker"]).sum())
        raise ValueError(
            f"Phát hiện {dup_count} dòng trùng cặp (date, ticker). Vui lòng kiểm tra file nguồn."
        )

    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_csv_bytes(
    file_bytes: bytes, date_format: Optional[str], adjusted: bool
) -> pd.DataFrame:
    raw = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig", low_memory=False)
    return prepare_data(raw, date_format=date_format, adjusted=adjusted)


@st.cache_data(show_spinner=False)
def load_local_csv(
    path: str, date_format: Optional[str], adjusted: bool
) -> pd.DataFrame:
    raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    return prepare_data(raw, date_format=date_format, adjusted=adjusted)


@st.cache_data(show_spinner=False)
def load_membership_bytes(file_bytes: bytes) -> Dict[pd.Timestamp, set]:
    raw_members = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")
    raw_members.columns = raw_members.columns.str.strip().str.lower()
    if not {"date", "ticker"}.issubset(raw_members.columns):
        raise ValueError("File lịch sử thành viên cần có 2 cột: date, ticker.")
    raw_members["date"] = pd.to_datetime(raw_members["date"], errors="raise")
    raw_members["ticker"] = raw_members["ticker"].astype(str).str.strip().str.upper()
    return {day: set(g["ticker"]) for day, g in raw_members.groupby("date")}


def compute_indicators(price_panel: pd.DataFrame, cfg: Config) -> Dict[str, pd.DataFrame]:
    if not (
        0 < cfg.macd_fast < cfg.macd_slow
        and cfg.rsi_period > 0
        and cfg.macd_signal > 0
    ):
        raise ValueError("Chu kỳ chỉ báo RSI/MACD không hợp lệ.")
    delta = price_panel.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_up = gains.ewm(
        alpha=1 / cfg.rsi_period, adjust=False, min_periods=cfg.rsi_period
    ).mean()
    avg_down = losses.ewm(
        alpha=1 / cfg.rsi_period, adjust=False, min_periods=cfg.rsi_period
    ).mean()
    rsi = 100 - 100 / (1 + avg_up / avg_down)
    rsi = rsi.mask((avg_up == 0) & (avg_down == 0), 50)

    fast = price_panel.ewm(
        span=cfg.macd_fast, adjust=False, min_periods=cfg.macd_fast
    ).mean()
    slow = price_panel.ewm(
        span=cfg.macd_slow, adjust=False, min_periods=cfg.macd_slow
    ).mean()
    macd = fast - slow
    signal = macd.ewm(
        span=cfg.macd_signal, adjust=False, min_periods=cfg.macd_signal
    ).mean()
    hist = macd - signal
    return {
        "rsi": rsi,
        "macd": macd,
        "signal": signal,
        "hist": hist,
        "hist_norm": hist / price_panel,
    }


def make_allowed_fn(all_tickers: pd.Index, membership: Optional[Dict[pd.Timestamp, set]]):
    ticker_set = set(all_tickers)
    if membership is None:
        return lambda _day: ticker_set
    sorted_days = sorted(membership.keys())

    def allowed_at(day: pd.Timestamp) -> set:
        known = [d for d in sorted_days if d <= day]
        return membership[known[-1]] if known else set()

    return allowed_at


def select_stocks(
    day: pd.Timestamp,
    cfg: Config,
    ind: Dict[str, pd.DataFrame],
    closes: pd.DataFrame,
    returns: pd.DataFrame,
    allowed_at,
) -> pd.DataFrame:
    if cfg.top_n < 1 or not (0 <= cfg.weight_rsi <= 1):
        raise ValueError("Top N phải >= 1 và trọng số RSI phải thuộc [0, 1].")
    frame = pd.DataFrame({k: v.loc[day] for k, v in ind.items()})
    frame["close"] = closes.loc[day]
    past = returns.loc[:day].tail(cfg.lookback)
    enough = (
        past.notna().all()
        if len(past) == cfg.lookback
        else pd.Series(False, index=closes.columns)
    )
    frame = frame.loc[frame.index.isin(allowed_at(day))]
    frame = frame.loc[
        frame["rsi"].between(cfg.rsi_min, cfg.rsi_max)
        & frame["hist"].gt(0)
        & frame["close"].notna()
        & enough.reindex(frame.index, fill_value=False)
    ].copy()
    frame["rank_rsi"] = frame["rsi"].rank(pct=True)
    frame["rank_macd"] = frame["hist_norm"].rank(pct=True)
    frame["score"] = (
        cfg.weight_rsi * frame["rank_rsi"] + (1 - cfg.weight_rsi) * frame["rank_macd"]
    )
    frame = frame.rename_axis("ticker").reset_index()
    return frame.sort_values(["score", "ticker"], ascending=[False, True]).head(cfg.top_n)


def optimize_weights(
    day: pd.Timestamp,
    selected: pd.DataFrame,
    cfg: Config,
    returns: pd.DataFrame,
    method: str = "min_variance",
) -> pd.Series:
    names = selected["ticker"].tolist()
    if not 0 < cfg.max_weight <= 1:
        raise ValueError("max_weight phải thuộc (0, 1].")
    if not names:
        return pd.Series(dtype=float)

    n = len(names)
    invested = min(1.0, n * cfg.max_weight)
    initial = np.full(n, invested / n)

    if method == "equal" or n == 1:
        return pd.Series(initial, index=names)
    if method != "min_variance":
        raise ValueError(f"Phương pháp phân bổ không được hỗ trợ: {method}")

    r = returns.loc[:day, names].tail(cfg.lookback)
    if len(r) != cfg.lookback or r.isna().any().any():
        raise ValueError("Thiếu dữ liệu lợi suất để ước lượng ma trận hiệp phương sai.")

    cov = LedoitWolf().fit(r.to_numpy()).covariance_
    scale = max(float(np.trace(cov) / n), 1e-12)
    cov = cov / scale

    if np.isclose(invested, n * cfg.max_weight):
        return pd.Series(initial, index=names)

    sol = minimize(
        lambda w: w @ cov @ w,
        initial,
        jac=lambda w: 2 * cov @ w,
        method="SLSQP",
        bounds=[(0, cfg.max_weight)] * n,
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - invested, "jac": lambda w: np.ones(n)}
        ],
        options={"ftol": 1e-11, "maxiter": 500},
    )
    if not sol.success or not np.isfinite(sol.x).all():
        raise RuntimeError(f"Tối ưu hóa thất bại tại {day.date()}: {sol.message}")

    w = sol.x
    if (
        abs(w.sum() - invested) > 1e-7
        or (w < -1e-8).any()
        or (w > cfg.max_weight + 1e-7).any()
    ):
        raise RuntimeError("Nghiệm tỷ trọng vi phạm ràng buộc.")
    return pd.Series(w, index=names)


def portfolio_backtest(
    cfg: Config,
    start: pd.Timestamp,
    end: pd.Timestamp,
    closes: pd.DataFrame,
    opens: pd.DataFrame,
    volumes: Optional[pd.DataFrame],
    returns: pd.DataFrame,
    schedule: Dict[pd.Timestamp, pd.Timestamp],
    allowed_at,
    indicator_cache: Dict[tuple, Dict[str, pd.DataFrame]],
    initial_cash: float,
    cost_rate: float,
    method: str = "min_variance",
    keep_details: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 <= cost_rate < 1:
        raise ValueError("COST_RATE phải thuộc [0, 1).")

    ind_key = (cfg.rsi_period, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    if ind_key not in indicator_cache:
        indicator_cache[ind_key] = compute_indicators(closes, cfg)
    ind = indicator_cache[ind_key]

    dates = closes.index
    cash = float(initial_cash)
    holdings = pd.Series(dtype=float)
    daily: List[dict] = []
    rebals: List[dict] = []
    trades: List[dict] = []

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    period = dates[(dates >= start_ts) & (dates <= end_ts)]
    if not len(period):
        raise ValueError("Kỳ đánh giá rỗng.")

    for day in period:
        day_cost = 0.0
        blocked = (
            day in schedule
            and volumes is not None
            and len(holdings) > 0
            and bool(volumes.loc[day].reindex(holdings.index).fillna(0).le(0).any())
        )
        if day in schedule and not blocked:
            signal_day = schedule[day]
            selected = select_stocks(signal_day, cfg, ind, closes, returns, allowed_at)
            weights = optimize_weights(signal_day, selected, cfg, returns, method=method)
            op = opens.loc[day]
            if op.reindex(holdings.index).isna().any():
                raise ValueError(
                    f"Thiếu giá Open của mã đang nắm giữ vào ngày {day.date()}; kiểm tra dữ liệu."
                )
            unavailable = op.reindex(weights.index).isna()
            if volumes is not None:
                unavailable |= volumes.loc[day].reindex(weights.index).fillna(0).le(0)
            missing_buy = weights.index[unavailable]
            if len(missing_buy):
                weights.loc[missing_buy] = 0.0

            all_names = holdings.index.union(weights.index)
            old_value = holdings.reindex(all_names, fill_value=0) * op.reindex(
                all_names
            ).fillna(0)
            w = weights.reindex(all_names, fill_value=0)
            before = cash + old_value.sum()
            if before <= 0:
                raise RuntimeError("Equity không dương trong quá trình backtest.")

            def balance(net: float) -> float:
                return net + cost_rate * (net * w - old_value).abs().sum() - before

            net = brentq(balance, 0, before) if cost_rate else before
            target = net * w
            trade_values = target - old_value
            day_cost = cost_rate * trade_values.abs().sum()
            cash = before - day_cost - target.sum()
            if cash < -1e-5:
                raise RuntimeError("Tiền mặt âm sau khi khớp lệnh.")
            cash = max(float(cash), 0.0)
            active = target[target > 1e-9]
            holdings = active / op.reindex(active.index)

            if keep_details:
                scores = (
                    selected.set_index("ticker")["score"]
                    if not selected.empty
                    else pd.Series(dtype=float)
                )
                for ticker in all_names:
                    rebals.append(
                        {
                            "signal_date": signal_day,
                            "execution_date": day,
                            "ticker": ticker,
                            "score": scores.get(ticker, np.nan),
                            "prior_weight": float(old_value[ticker] / before),
                            "target_weight": float(w[ticker]),
                            "method": method,
                            "cash_weight": float(cash / net),
                            "unfilled_buy": bool(ticker in missing_buy),
                        }
                    )
                    if abs(trade_values[ticker]) > 1e-9:
                        trades.append(
                            {
                                "date": day,
                                "signal_date": signal_day,
                                "ticker": ticker,
                                "side": "BUY" if trade_values[ticker] > 0 else "SELL",
                                "value": float(abs(trade_values[ticker])),
                                "open_price": float(op[ticker]),
                                "quantity": float(abs(trade_values[ticker]) / op[ticker]),
                                "cost": float(abs(trade_values[ticker]) * cost_rate),
                                "method": method,
                            }
                        )
                if not len(all_names):
                    rebals.append(
                        {
                            "signal_date": signal_day,
                            "execution_date": day,
                            "ticker": "CASH",
                            "score": np.nan,
                            "prior_weight": 0.0,
                            "target_weight": 1.0,
                            "cash_weight": 1.0,
                            "method": method,
                            "unfilled_buy": False,
                        }
                    )
            turnover = float(trade_values.abs().sum() / before)
        else:
            turnover = 0.0
            if blocked and keep_details:
                rebals.append(
                    {
                        "signal_date": schedule[day],
                        "execution_date": day,
                        "ticker": "BLOCKED",
                        "score": np.nan,
                        "prior_weight": np.nan,
                        "target_weight": np.nan,
                        "cash_weight": np.nan,
                        "method": method,
                        "unfilled_buy": False,
                        "reason": "Held stock volume = 0; rebalance skipped",
                    }
                )

        marks = closes.loc[day].reindex(holdings.index)
        if marks.isna().any():
            raise ValueError(
                f"Thiếu giá Close của mã đang nắm giữ vào ngày {day.date()}; kiểm tra dữ liệu."
            )
        equity = cash + (holdings * marks).sum()
        daily.append(
            {
                "date": day,
                "equity": float(equity),
                "cash": float(cash),
                "cost": float(day_cost),
                "turnover": turnover,
                "holdings": int(len(holdings)),
                "blocked_rebalance": bool(blocked),
            }
        )

    curve = pd.DataFrame(daily).set_index("date")
    curve["return"] = curve.equity.pct_change()
    curve.iloc[0, curve.columns.get_loc("return")] = curve.equity.iloc[0] / initial_cash - 1
    peak = curve.equity.cummax().clip(lower=initial_cash)
    curve["drawdown"] = curve.equity / peak - 1
    return curve, pd.DataFrame(rebals), pd.DataFrame(trades)


def compute_metrics(curve: pd.DataFrame, initial_cash: float, risk_free_annual: float) -> dict:
    r = curve["return"]
    excess = r - ((1 + risk_free_annual) ** (1 / 252) - 1)
    sigma = r.std(ddof=1)
    sharpe = float(np.sqrt(252) * excess.mean() / sigma) if sigma > 0 else np.nan
    total = float(curve.equity.iloc[-1] / initial_cash - 1)
    return {
        "Return": total,
        "CAGR": float((1 + total) ** (252 / len(curve)) - 1),
        "Volatility": float(sigma * np.sqrt(252)),
        "Sharpe": sharpe,
        "MaxDrawdown": float(curve.drawdown.min()),
        "TotalCost": float(curve.cost.sum()),
        "TotalTurnover": float(curve.turnover.sum()),
        "AvgHoldings": float(curve.holdings.mean()),
        "InvestedDays": int(curve.holdings.gt(0).sum()),
        "BlockedRebalances": int(curve.blocked_rebalance.sum()),
    }


def generate_configs(base_cfg: Config, run_grid_search: bool, grid: dict) -> List[Config]:
    configs = [base_cfg]
    if run_grid_search:
        keys = list(grid)
        for values in itertools.product(*(grid[k] for k in keys)):
            params = dict(zip(keys, values))
            fast, slow, signal = params.pop("macd_tuple")
            candidate = replace(
                base_cfg, macd_fast=fast, macd_slow=slow, macd_signal=signal, **params
            )
            if candidate != base_cfg:
                configs.append(candidate)
    return configs


def build_excel_bytes(results: dict) -> bytes:
    cfg_row = pd.DataFrame(
        [
            {
                **asdict(results["best_cfg"]),
                "demo": results["demo_mode"],
                "initial_cash": results["initial_cash"],
                "cost_rate": results["cost_rate"],
                "risk_free": results["risk_free_annual"],
                "train_start": results["train_start"],
                "train_end": results["train_end"],
                "test_start": results["test_start"],
                "test_end": results["test_end"],
                "membership_history": results["has_membership"],
            }
        ]
    )
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        results["summary"].to_excel(writer, sheet_name="Summary")
        cfg_row.to_excel(writer, sheet_name="Config", index=False)
        results["grid_results"].replace([np.inf, -np.inf], np.nan).to_excel(
            writer, sheet_name="Training_Grid", index=False
        )
        results["train_curve"].to_excel(writer, sheet_name="Train_Equity")
        results["test_curve"].to_excel(writer, sheet_name="Test_Equity")
        results["equal_curve"].to_excel(writer, sheet_name="Equal_Equity")
        results["test_rebals"].to_excel(writer, sheet_name="Test_Weights", index=False)
        results["test_trades"].to_excel(writer, sheet_name="Test_Trades", index=False)
        results["train_rebals"].to_excel(writer, sheet_name="Train_Weights", index=False)
        results["train_trades"].to_excel(writer, sheet_name="Train_Trades", index=False)
        results["equal_rebals"].to_excel(writer, sheet_name="Equal_Weights", index=False)
        results["equal_trades"].to_excel(writer, sheet_name="Equal_Trades", index=False)
    buffer.seek(0)
    return buffer.getvalue()


def run_integrity_checks(results: dict, volumes: Optional[pd.DataFrame]) -> List[Tuple[str, bool, str]]:
    checks: List[Tuple[str, bool, str]] = []
    test_curve = results["test_curve"]
    test_rebals = results["test_rebals"]
    test_start = results["test_start"]
    best_cfg = results["best_cfg"]

    checks.append(
        (
            "Không rò rỉ dữ liệu thời gian (Test start)",
            bool(test_curve.index.min() >= test_start),
            f"Min date = {test_curve.index.min().date()} ≥ {test_start.date()}",
        )
    )
    checks.append(
        (
            "Không âm tiền mặt (Cash ≥ 0)",
            bool((test_curve.cash >= -1e-6).all()),
            f"Min cash = {test_curve.cash.min():,.2f}",
        )
    )
    checks.append(
        (
            f"Số mã nắm giữ tối đa ≤ {best_cfg.top_n}",
            bool((test_curve.holdings <= best_cfg.top_n).all()),
            f"Max holdings = {int(test_curve.holdings.max())}",
        )
    )

    if not test_rebals.empty:
        checks.append(
            (
                "Tín hiệu trước ngày khớp (signal_date < execution_date)",
                bool((test_rebals.signal_date < test_rebals.execution_date).all()),
                f"Đã kiểm tra {len(test_rebals)} dòng tái cân bằng",
            )
        )
        noncash = test_rebals[~test_rebals.ticker.isin(["CASH", "BLOCKED"])]
        if not noncash.empty:
            ok_cap = bool((noncash.target_weight <= best_cfg.max_weight + 1e-6).all())
            checks.append(
                (
                    f"Không vượt trần tỷ trọng (≤ {best_cfg.max_weight:.0%})",
                    ok_cap,
                    f"Max target weight = {noncash.target_weight.max():.2%}",
                )
            )
            sum_diffs = [
                abs(group.target_weight.sum() + group.cash_weight.iloc[0] - 1.0)
                for _, group in noncash.groupby("execution_date")
            ]
            max_diff = max(sum_diffs) if sum_diffs else 0.0
            checks.append(
                (
                    "Tổng tỷ trọng cổ phiếu + tiền mặt = 100%",
                    bool(max_diff < 1e-6),
                    f"Sai số tối đa = {max_diff:.2e}",
                )
            )
        else:
            checks.append(("Ràng buộc tỷ trọng", True, "Không có vị thế cổ phiếu trong kỳ Test"))

    if volumes is not None:
        all_ok = True
        total_trades = 0
        for log_name in ["train_trades", "test_trades", "equal_trades"]:
            logs = results[log_name]
            total_trades += len(logs)
            if not logs.empty:
                ok_vol = all(
                    volumes.at[row.date, row.ticker] > 0 for row in logs.itertuples()
                )
                all_ok = all_ok and ok_vol
        checks.append(
            (
                "Không khớp lệnh vào phiên volume = 0",
                all_ok,
                f"Đã xác minh {total_trades} dòng giao dịch (Train + Test + Equal Weight)",
            )
        )
    else:
        checks.append(
            (
                "Kiểm tra volume = 0",
                True,
                "Dữ liệu không có cột volume (đã bỏ qua kiểm tra thanh khoản)",
            )
        )
    return checks


def format_summary_display(summary: pd.DataFrame) -> pd.DataFrame:
    df = summary.copy()
    pct_cols = ["Return", "CAGR", "Volatility", "MaxDrawdown"]
    for c in pct_cols:
        df[c] = df[c].map(lambda x: f"{x * 100:,.2f}%" if pd.notna(x) else "N/A")
    df["Sharpe"] = df["Sharpe"].map(lambda x: f"{x:,.4f}" if pd.notna(x) else "N/A")
    df["TotalCost"] = df["TotalCost"].map(lambda x: f"{x:,.2f}")
    df["TotalTurnover"] = df["TotalTurnover"].map(lambda x: f"{x * 100:,.1f}%")
    df["AvgHoldings"] = df["AvgHoldings"].map(lambda x: f"{x:,.2f}")
    df["InvestedDays"] = df["InvestedDays"].map(lambda x: f"{int(x):,}")
    df["BlockedRebalances"] = df["BlockedRebalances"].map(lambda x: f"{int(x):,}")
    return df


def _df_to_markdown(df: pd.DataFrame, index: bool = True) -> str:
    """Format a DataFrame as a Markdown table without requiring the tabulate package."""
    work = df.reset_index() if index else df.copy()
    headers = [str(c) for c in work.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in work.itertuples(index=False, name=None):
        cells = []
        for val in row:
            if pd.isna(val):
                cells.append("N/A")
            elif isinstance(val, (float, np.floating)):
                cells.append(f"{val:.4f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_portfolio_context_text(results: dict) -> str:
    cfg = results["best_cfg"]
    summary = results["summary"]
    lines = [
        "### Thông tin dữ liệu & thiết lập backtest",
        f"- Nguồn dữ liệu: {'DEMO (giả định)' if results['demo_mode'] else results['data_label']}",
        f"- Quy mô: {results['n_tickers']} mã × {results['n_dates']} phiên ({results['date_min']} → {results['date_max']})",
        f"- Có lịch sử thành viên (point-in-time): {'Có' if results['has_membership'] else 'Không (có thể có survivorship bias)'}",
        f"- Phiên volume = 0: {results['zero_vol_count'] if results['zero_vol_count'] is not None else 'Không có cột volume'}",
        f"- Vốn ban đầu: {results['initial_cash']:,.0f} | Phí mỗi chiều: {results['cost_rate']*100:.3f}% | Lãi suất phi rủi ro năm: {results['risk_free_annual']*100:.2f}%",
        f"- Giai đoạn Training: {results['train_start'].date()} → {results['train_end'].date()}",
        f"- Giai đoạn Test (ngoài mẫu): {results['test_start'].date()} → {results['test_end'].date()}",
        f"- Số cấu hình đã thử (Grid Search): {len(results['grid_results'])}",
        "",
        "### Cấu hình tốt nhất khóa trước Test (theo Training Sharpe)",
        f"- RSI period: {cfg.rsi_period} | RSI range: [{cfg.rsi_min}, {cfg.rsi_max}]",
        f"- MACD (fast/slow/signal): {cfg.macd_fast}/{cfg.macd_slow}/{cfg.macd_signal}",
        f"- Trọng số điểm: RSI {cfg.weight_rsi*100:.0f}% / MACD {(1-cfg.weight_rsi)*100:.0f}%",
        f"- Top N: {cfg.top_n} | Giới hạn tỷ trọng tối đa (max_weight): {cfg.max_weight*100:.0f}% | Lookback covariance: {cfg.lookback} phiên",
        "",
        "### Bảng chỉ tiêu hiệu suất",
        _df_to_markdown(summary, index=True),
        "",
    ]

    test_rebals = results["test_rebals"]
    if not test_rebals.empty:
        completed = test_rebals[test_rebals.ticker.ne("BLOCKED")]
        if not completed.empty:
            last_day = completed.execution_date.max()
            latest = completed[completed.execution_date.eq(last_day)].copy()
            lines.append(f"### Danh mục tái cân bằng gần nhất (ngày khớp {last_day.date()})")
            cols = [c for c in ["ticker", "score", "prior_weight", "target_weight", "cash_weight", "unfilled_buy"] if c in latest.columns]
            lines.append(_df_to_markdown(latest[cols], index=False))

    grid_top = results["grid_results"].head(5)
    grid_cols = [
        "rsi_period", "macd_fast", "macd_slow", "macd_signal",
        "weight_rsi", "max_weight", "lookback", "Return", "Volatility", "Sharpe", "MaxDrawdown"
    ]
    lines.append("")
    lines.append("### Top 5 cấu hình trên Training")
    lines.append(_df_to_markdown(grid_top[grid_cols], index=False))
    return "\n".join(lines)


def get_gemini_api_key(sidebar_key: str) -> str:
    if sidebar_key.strip():
        return sidebar_key.strip()
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def stream_gemini_interaction(
    api_key: str,
    model: str,
    prompt: str,
    previous_interaction_id: Optional[str] = None,
    max_output_tokens: int = 2048,
) -> Tuple[Generator[str, None, None], Dict[str, Optional[str]]]:
    """Stream text tokens via the current google-genai Interactions API."""
    client = genai.Client(api_key=api_key)
    meta: Dict[str, Optional[str]] = {"interaction_id": previous_interaction_id}

    kwargs = {
        "model": model,
        "input": prompt,
        "system_instruction": GEMINI_SYSTEM_INSTRUCTION,
        "generation_config": {"max_output_tokens": max_output_tokens},
        "stream": True,
    }
    if previous_interaction_id:
        kwargs["previous_interaction_id"] = previous_interaction_id

    stream = client.interactions.create(**kwargs)

    def token_gen() -> Generator[str, None, None]:
        for event in stream:
            etype = getattr(event, "event_type", None)
            if etype == "interaction.created":
                inter = getattr(event, "interaction", None)
                if inter is not None and getattr(inter, "id", None):
                    meta["interaction_id"] = inter.id
            elif etype == "step.delta":
                delta = getattr(event, "delta", None)
                if delta is not None and getattr(delta, "type", None) == "text":
                    text = getattr(delta, "text", "")
                    if text:
                        yield text
            elif etype == "interaction.completed":
                inter = getattr(event, "interaction", None)
                if inter is not None and getattr(inter, "id", None):
                    meta["interaction_id"] = inter.id

    return token_gen(), meta


def monthly_returns_table(curve: pd.DataFrame) -> pd.DataFrame:
    m_ret = (1 + curve["return"]).resample("ME").prod() - 1
    df = pd.DataFrame({"Year": m_ret.index.year, "Month": m_ret.index.month, "Return": m_ret.values})
    pivot = df.pivot(index="Year", columns="Month", values="Return") * 100
    pivot.columns = [f"T{m}" for m in pivot.columns]
    return pivot


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>📈 HOSE RSI + MACD → Top 5 → Minimum Variance</h1>
        <p>Ứng dụng tối ưu hóa danh mục cổ phiếu (tái cân bằng hàng tháng, hiệp phương sai Ledoit–Wolf, backtest ngoài mẫu & trợ lý AI Gemini)</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
local_csv_path = find_local_csv()

with st.sidebar:
    st.header("⚙️ Nguồn dữ liệu")
    source_options = ["Tải lên file CSV", "Dữ liệu giả định (DEMO)"]
    if local_csv_path:
        source_options.insert(0, f"Dùng file sẵn có ({local_csv_path})")

    data_source = st.radio("Chọn nguồn giá cổ phiếu", options=source_options, index=0)

    uploaded_csv = None
    if data_source == "Tải lên file CSV":
        uploaded_csv = st.file_uploader(
            "Tải file CSV (VD: HOSE_2020_2023.csv)",
            type=["csv"],
            help="Cần các cột: date, ticker và adj_open/adj_close (hoặc open/close); volume là tùy chọn.",
        )

    date_format_label = st.selectbox(
        "Định dạng ngày",
        options=["%m/%d/%Y (HOSE CSV)", "%Y-%m-%d", "%d/%m/%Y", "Tự động nhận diện"],
        index=0,
    )
    date_format_map = {
        "%m/%d/%Y (HOSE CSV)": "%m/%d/%Y",
        "%Y-%m-%d": "%Y-%m-%d",
        "%d/%m/%Y": "%d/%m/%Y",
        "Tự động nhận diện": None,
    }
    date_format = date_format_map[date_format_label]

    use_adjusted = st.checkbox(
        "Dùng giá điều chỉnh (adj_open / adj_close)",
        value=True,
        help="Tự động bỏ qua khi chạy chế độ DEMO.",
    )
    membership_file = st.file_uploader(
        "Lịch sử thành viên Universe (tùy chọn)",
        type=["csv"],
        help="CSV gồm 2 cột: date, ticker để giảm survivorship bias.",
    )

    st.divider()
    st.header("💰 Tham số Backtest")
    initial_cash = st.number_input(
        "Vốn ban đầu (cùng đơn vị giá)",
        min_value=1_000.0,
        value=1_000_000.0,
        step=100_000.0,
        format="%.0f",
    )
    cost_rate_pct = st.number_input(
        "Phí giao dịch mỗi chiều (%)",
        min_value=0.0,
        max_value=5.0,
        value=0.15,
        step=0.05,
        format="%.3f",
    )
    cost_rate = cost_rate_pct / 100.0
    risk_free_pct = st.number_input(
        "Lãi suất phi rủi ro năm (%)",
        min_value=0.0,
        max_value=20.0,
        value=0.0,
        step=0.5,
        format="%.2f",
    )
    risk_free_annual = risk_free_pct / 100.0
    train_ratio = st.slider("Tỷ lệ Training", min_value=0.50, max_value=0.85, value=0.70, step=0.05)

    st.divider()
    st.header("🧠 Cấu hình cơ sở & Grid Search")
    run_grid_search = st.checkbox("Chạy Grid Search trên Training", value=True)
    with st.expander("Tham số cơ sở (BASE)", expanded=not run_grid_search):
        base_rsi_period = st.number_input("RSI period", min_value=2, max_value=50, value=14)
        base_macd_fast = st.number_input("MACD fast", min_value=2, max_value=40, value=12)
        base_macd_slow = st.number_input("MACD slow", min_value=3, max_value=100, value=26)
        base_macd_signal = st.number_input("MACD signal", min_value=2, max_value=30, value=9)
        base_rsi_min = st.slider("RSI tối thiểu", min_value=0, max_value=70, value=50)
        base_rsi_max = st.slider("RSI tối đa", min_value=30, max_value=100, value=80)
        base_weight_rsi = st.slider("Trọng số điểm RSI", min_value=0.0, max_value=1.0, value=0.5, step=0.1)
        base_max_weight = st.slider("Trần tỷ trọng mỗi mã", min_value=0.10, max_value=1.00, value=0.25, step=0.05)
        base_lookback = st.selectbox("Lookback covariance (phiên)", options=[63, 126, 189, 252], index=1)

    with st.expander("Không gian Grid Search", expanded=False):
        g_rsi_periods = st.multiselect("RSI periods", options=[7, 10, 14, 21], default=[10, 14])
        g_macd_options = ["(12, 26, 9)", "(8, 21, 5)", "(5, 13, 4)"]
        g_macd_selected = st.multiselect("MACD tuples", options=g_macd_options, default=["(12, 26, 9)", "(8, 21, 5)"])
        g_weight_rsi = st.multiselect("Trọng số RSI", options=[0.2, 0.3, 0.5, 0.7, 0.8], default=[0.3, 0.5, 0.7])
        g_max_weight = st.multiselect("Max weight", options=[0.20, 0.25, 0.30, 0.40], default=[0.20, 0.30])
        g_lookback = st.multiselect("Lookback", options=[63, 126, 189], default=[63, 126])

    st.divider()
    st.header("🤖 Cài đặt Gemini API")
    sidebar_api_key = st.text_input(
        "Gemini API Key (tùy chọn)",
        type="password",
        help="Hoặc thiết lập biến môi trường / Streamlit Secrets `GEMINI_API_KEY`.",
    )
    gemini_model = st.selectbox(
        "Model Gemini",
        options=["gemini-4-hydrogen", "gemini-3.5-flash-lite"],
        index=0,
        help="gemini-4-hydrogen cân bằng giữa tốc độ và chất lượng phân tích; gemini-3.5-flash-lite nhanh và tiết kiệm nhất.",
    )

    run_btn = st.button("🚀 Chạy tối ưu & Backtest", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Load & validate data
# ---------------------------------------------------------------------------
demo_mode = data_source == "Dữ liệu giả định (DEMO)"
data_label = "DEMO"
data: Optional[pd.DataFrame] = None
load_error: Optional[str] = None

try:
    if demo_mode:
        data = make_demo_data()
    elif local_csv_path and data_source == f"Dùng file sẵn có ({local_csv_path})":
        data = load_local_csv(local_csv_path, date_format=date_format, adjusted=use_adjusted)
        data_label = local_csv_path
    elif uploaded_csv is not None:
        data = load_csv_bytes(uploaded_csv.getvalue(), date_format=date_format, adjusted=use_adjusted)
        data_label = uploaded_csv.name
except Exception as exc:
    load_error = str(exc)

if load_error:
    st.error(f"❌ Không thể đọc file dữ liệu: {load_error}")
    st.info("Gợi ý: Kiểm tra lại **Định dạng ngày** (VD `%m/%d/%Y` cho `HOSE_2020_2023.csv`) và tùy chọn **giá điều chỉnh**.")
    st.stop()

if data is None:
    st.info(
        "👈 Vui lòng **tải lên file `HOSE_2020_2023.csv`** ở thanh bên trái, hoặc chuyển sang **Dữ liệu giả định (DEMO)** để trải nghiệm ngay."
    )
    with st.expander("📋 Định dạng dữ liệu CSV yêu cầu", expanded=True):
        st.markdown(
            """
            - **Cột bắt buộc**: `date`, `ticker`, `adj_open`, `adj_close` (hoặc `open`, `close` nếu bỏ chọn giá điều chỉnh).
            - **Cột tùy chọn khuyến nghị**: `volume` (nếu có, app sẽ áp dụng quy tắc bảo thủ **không khớp lệnh vào phiên `volume = 0`**).
            - Các cột thừa cuối dòng (như `,,,,,` trong `HOSE_2020_2023.csv`) được tự động bỏ qua.
            - Phiên bản tham chiếu HOSE 2020–2023: **100 mã × 1.000 phiên**, `383` dòng `volume = 0`.
            """
        )
    st.stop()

membership = None
if membership_file is not None:
    try:
        membership = load_membership_bytes(membership_file.getvalue())
    except Exception as exc:
        st.error(f"❌ Lỗi đọc file lịch sử thành viên: {exc}")
        st.stop()

closes = data.pivot(index="date", columns="ticker", values="Close").sort_index()
opens = data.pivot(index="date", columns="ticker", values="Open").reindex_like(closes)
volumes = (
    data.pivot(index="date", columns="ticker", values="Volume").reindex_like(closes)
    if "Volume" in data.columns
    else None
)
dates = closes.index
returns = closes.pct_change(fill_method=None)
zero_vol_count = int(volumes.eq(0).sum().sum()) if volumes is not None else None

# Data status ribbon
col_d1, col_d2, col_d3, col_d4 = st.columns(4)
col_d1.metric("Số mã cổ phiếu", f"{closes.shape[1]:,}")
col_d2.metric("Số phiên giao dịch", f"{len(dates):,}")
col_d3.metric("Khoảng thời gian", f"{dates.min().strftime('%d/%m/%Y')} → {dates.max().strftime('%d/%m/%Y')}")
col_d4.metric(
    "Phiên volume = 0",
    f"{zero_vol_count:,}" if zero_vol_count is not None else "Không có cột volume",
)

if demo_mode:
    st.warning("⚠️ Đang sử dụng **DỮ LIỆU GIẢ ĐỊNH (DEMO)** để kiểm thử kỹ thuật — không phải dữ liệu thị trường thực tế.")
if membership is None:
    st.caption(
        "ℹ️ Lưu ý: Chưa cung cấp lịch sử thành viên Universe (point-in-time). "
        "Kết quả backtest sử dụng toàn bộ mã có trong CSV nên có thể chịu **survivorship bias**."
    )


# ---------------------------------------------------------------------------
# Run backtest / Grid Search when triggered or first time with valid data
# ---------------------------------------------------------------------------
data_fingerprint = (
    data_label,
    demo_mode,
    len(data),
    str(dates.min().date()),
    str(dates.max().date()),
    use_adjusted,
    membership is not None,
)

if run_btn:
    if base_macd_fast >= base_macd_slow:
        st.error("❌ MACD fast phải nhỏ hơn MACD slow.")
        st.stop()
    if base_rsi_min >= base_rsi_max:
        st.error("❌ RSI tối thiểu phải nhỏ hơn RSI tối đa.")
        st.stop()

    macd_tuple_lookup = {
        "(12, 26, 9)": (12, 26, 9),
        "(8, 21, 5)": (8, 21, 5),
        "(5, 13, 4)": (5, 13, 4),
    }

    if run_grid_search:
        if not all([g_rsi_periods, g_macd_selected, g_weight_rsi, g_max_weight, g_lookback]):
            st.error("❌ Mỗi nhóm tham số Grid Search cần chọn ít nhất 1 giá trị.")
            st.stop()
        grid = {
            "rsi_period": g_rsi_periods,
            "macd_tuple": [macd_tuple_lookup[x] for x in g_macd_selected],
            "weight_rsi": g_weight_rsi,
            "max_weight": g_max_weight,
            "lookback": g_lookback,
        }
    else:
        grid = {"lookback": [int(base_lookback)]}

    base_cfg = Config(
        rsi_period=int(base_rsi_period),
        macd_fast=int(base_macd_fast),
        macd_slow=int(base_macd_slow),
        macd_signal=int(base_macd_signal),
        rsi_min=float(base_rsi_min),
        rsi_max=float(base_rsi_max),
        weight_rsi=float(base_weight_rsi),
        top_n=5,
        max_weight=float(base_max_weight),
        lookback=int(base_lookback),
    )

    try:
        warmup = max(252, base_cfg.lookback + 1, max(grid["lookback"]) + 1)
        if len(dates) < warmup + 126:
            raise ValueError(
                f"Dữ liệu quá ngắn ({len(dates)} phiên). Cần tối thiểu {warmup + 126} phiên để warm-up và kiểm định."
            )
        evaluation_dates = dates[warmup:]
        months = evaluation_dates.to_period("M").unique()
        split = int(len(months) * train_ratio)
        if not 2 <= split <= len(months) - 2:
            raise ValueError("Không đủ tháng để chia tập Training / Test theo tỷ lệ đã chọn.")

        train_start = evaluation_dates[0]
        train_end = evaluation_dates[evaluation_dates.to_period("M") == months[split - 1]][-1]
        test_start = evaluation_dates[evaluation_dates.to_period("M") == months[split]][0]
        test_end = evaluation_dates[-1]

        month_end = dates.to_series().groupby(dates.to_period("M")).last()
        schedule = {
            dates[dates.get_loc(t) + 1]: t
            for t in month_end
            if dates.get_loc(t) + 1 < len(dates)
        }
        allowed_at = make_allowed_fn(closes.columns, membership)
        indicator_cache: Dict[tuple, Dict[str, pd.DataFrame]] = {}

        configs = generate_configs(base_cfg, run_grid_search=run_grid_search, grid=grid)
        search_rows: List[dict] = []
        best_cfg: Optional[Config] = None
        best_score = -np.inf

        progress_bar = st.progress(0.0, text=f"Đang đánh giá 0/{len(configs)} cấu hình trên tập Training...")
        for i, cfg in enumerate(configs, 1):
            curve, _, _ = portfolio_backtest(
                cfg=cfg,
                start=train_start,
                end=train_end,
                closes=closes,
                opens=opens,
                volumes=volumes,
                returns=returns,
                schedule=schedule,
                allowed_at=allowed_at,
                indicator_cache=indicator_cache,
                initial_cash=initial_cash,
                cost_rate=cost_rate,
                method="min_variance",
                keep_details=False,
            )
            m = compute_metrics(curve, initial_cash, risk_free_annual)
            score = m["Sharpe"] if m["InvestedDays"] > 0 and np.isfinite(m["Sharpe"]) else -np.inf
            search_rows.append({**asdict(cfg), **m, "objective": score})
            if score > best_score:
                best_cfg, best_score = cfg, score
            progress_bar.progress(
                i / len(configs),
                text=f"Training {i}/{len(configs)} | Best Sharpe = {best_score:.4f}"
                if np.isfinite(best_score)
                else f"Training {i}/{len(configs)}",
            )
        progress_bar.empty()

        if best_cfg is None:
            raise RuntimeError("Không có cấu hình nào đạt Sharpe hữu hạn trên tập Training.")

        grid_results = pd.DataFrame(search_rows).sort_values("objective", ascending=False).reset_index(drop=True)

        with st.spinner("Đang chạy backtest chi tiết (Train, Test Min Variance & Test Equal Weight)..."):
            train_curve, train_rebals, train_trades = portfolio_backtest(
                best_cfg, train_start, train_end, closes, opens, volumes, returns,
                schedule, allowed_at, indicator_cache, initial_cash, cost_rate, "min_variance", True
            )
            test_curve, test_rebals, test_trades = portfolio_backtest(
                best_cfg, test_start, test_end, closes, opens, volumes, returns,
                schedule, allowed_at, indicator_cache, initial_cash, cost_rate, "min_variance", True
            )
            equal_curve, equal_rebals, equal_trades = portfolio_backtest(
                best_cfg, test_start, test_end, closes, opens, volumes, returns,
                schedule, allowed_at, indicator_cache, initial_cash, cost_rate, "equal", True
            )

            summary = pd.DataFrame(
                {
                    "Training Min Variance": compute_metrics(train_curve, initial_cash, risk_free_annual),
                    "Test Min Variance": compute_metrics(test_curve, initial_cash, risk_free_annual),
                    "Test Equal Weight": compute_metrics(equal_curve, initial_cash, risk_free_annual),
                }
            ).T

        best_ind = compute_indicators(closes, best_cfg)

        st.session_state["results"] = {
            "fingerprint": data_fingerprint,
            "data_label": data_label,
            "demo_mode": demo_mode,
            "has_membership": membership is not None,
            "n_tickers": int(closes.shape[1]),
            "n_dates": int(len(dates)),
            "date_min": str(dates.min().date()),
            "date_max": str(dates.max().date()),
            "zero_vol_count": zero_vol_count,
            "initial_cash": float(initial_cash),
            "cost_rate": float(cost_rate),
            "risk_free_annual": float(risk_free_annual),
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
            "best_cfg": best_cfg,
            "grid_results": grid_results,
            "summary": summary,
            "train_curve": train_curve,
            "train_rebals": train_rebals,
            "train_trades": train_trades,
            "test_curve": test_curve,
            "test_rebals": test_rebals,
            "test_trades": test_trades,
            "equal_curve": equal_curve,
            "equal_rebals": equal_rebals,
            "equal_trades": equal_trades,
            "best_ind": best_ind,
        }
        # Reset Gemini conversation state when a new backtest completes
        st.session_state["gemini_report"] = None
        st.session_state["gemini_chat"] = []
        st.session_state["gemini_prev_id"] = None
        st.session_state["gemini_seeded"] = False
        st.success("✅ Hoàn tất tối ưu hóa và backtest!")
    except Exception as exc:
        st.error(f"❌ Lỗi khi chạy backtest: {exc}")
        st.stop()


results = st.session_state.get("results")
if results is None:
    st.info(
        "✨ Dữ liệu đã sẵn sàng! Kiểm tra các thông số ở thanh bên trái và nhấn **🚀 Chạy tối ưu & Backtest** để bắt đầu."
    )
    with st.expander("👀 Xem trước 10 dòng đầu của dữ liệu đã chuẩn hóa"):
        st.dataframe(data.head(10), use_container_width=True)
    st.stop()

if results["fingerprint"] != data_fingerprint:
    st.warning(
        "🔄 Bạn vừa thay đổi nguồn dữ liệu hoặc cài đặt đọc file. Hãy nhấn **🚀 Chạy tối ưu & Backtest** để cập nhật kết quả mới."
    )

best_cfg: Config = results["best_cfg"]
summary: pd.DataFrame = results["summary"]
test_curve: pd.DataFrame = results["test_curve"]
equal_curve: pd.DataFrame = results["equal_curve"]
train_curve: pd.DataFrame = results["train_curve"]
test_rebals: pd.DataFrame = results["test_rebals"]
test_trades: pd.DataFrame = results["test_trades"]
grid_results: pd.DataFrame = results["grid_results"]
label_prefix = "DEMO - " if results["demo_mode"] else ""


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_portfolio, tab_grid, tab_ticker, tab_audit, tab_ai = st.tabs(
    [
        "📊 Tổng quan & Kết quả",
        "💼 Danh mục & Tái cân bằng",
        "🔬 Tối ưu tham số (Grid Search)",
        "📉 Soi chỉ báo cổ phiếu",
        "✅ Kiểm thử & Xuất Excel",
        "🤖 Trợ lý AI Gemini",
    ]
)

# ================= TAB 1: OVERVIEW =================
with tab_overview:
    st.subheader(
        f"Cấu hình khóa trước Test ({results['test_start'].strftime('%d/%m/%Y')} → {results['test_end'].strftime('%d/%m/%Y')})"
    )
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("RSI Period", f"{best_cfg.rsi_period}")
    p2.metric("MACD", f"{best_cfg.macd_fast} / {best_cfg.macd_slow} / {best_cfg.macd_signal}")
    p3.metric("Trọng số RSI / MACD", f"{best_cfg.weight_rsi:.0%} / {1-best_cfg.weight_rsi:.0%}")
    p4.metric("Max Weight / Top N", f"{best_cfg.max_weight:.0%} / {best_cfg.top_n}")
    p5.metric("Lookback Cov", f"{best_cfg.lookback} phiên")

    mv_m = summary.loc["Test Min Variance"]
    eq_m = summary.loc["Test Equal Weight"]
    tr_m = summary.loc["Training Min Variance"]

    st.markdown("#### Hiệu suất ngoài mẫu (Out-of-sample Test)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Test Return (Min Var)",
        f"{mv_m['Return']*100:,.2f}%",
        delta=f"{(mv_m['Return'] - eq_m['Return'])*100:+.2f} đpt vs Equal",
    )
    k2.metric(
        "Test Sharpe (Min Var)",
        f"{mv_m['Sharpe']:.4f}" if pd.notna(mv_m["Sharpe"]) else "N/A",
        delta=f"{mv_m['Sharpe'] - eq_m['Sharpe']:+.4f} vs Equal"
        if pd.notna(mv_m["Sharpe"]) and pd.notna(eq_m["Sharpe"])
        else None,
    )
    k3.metric(
        "Max Drawdown (Min Var)",
        f"{mv_m['MaxDrawdown']*100:,.2f}%",
        delta=f"{(mv_m['MaxDrawdown'] - eq_m['MaxDrawdown'])*100:+.2f} đpt vs Equal",
    )
    k4.metric(
        "Training Sharpe (khóa)",
        f"{tr_m['Sharpe']:.4f}" if pd.notna(tr_m["Sharpe"]) else "N/A",
        delta=f"Train Ret: {tr_m['Return']*100:,.1f}%",
        delta_color="off",
    )

    # Interactive Equity Curve & Drawdown
    fig_eq = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.66, 0.34],
        subplot_titles=(
            f"{label_prefix}Đường cong vốn ngoài mẫu (Base = 100)",
            "Sụt giảm tối đa — Drawdown (%)",
        ),
    )
    fig_eq.add_trace(
        go.Scatter(
            x=test_curve.index,
            y=test_curve["equity"] / results["initial_cash"] * 100,
            name="Min Variance (Ledoit-Wolf)",
            line=dict(color="#2563eb", width=2.4),
            hovertemplate="%{x|%d/%m/%Y}<br>Equity: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig_eq.add_trace(
        go.Scatter(
            x=equal_curve.index,
            y=equal_curve["equity"] / results["initial_cash"] * 100,
            name="Equal Weight (Top 5)",
            line=dict(color="#f97316", width=2.0, dash="dash"),
            hovertemplate="%{x|%d/%m/%Y}<br>Equity: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig_eq.add_trace(
        go.Scatter(
            x=test_curve.index,
            y=test_curve["drawdown"] * 100,
            name="Drawdown Min Var",
            fill="tozeroy",
            line=dict(color="#2563eb", width=1.6),
            hovertemplate="%{x|%d/%m/%Y}<br>Drawdown: %{y:.2f}%<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig_eq.add_trace(
        go.Scatter(
            x=equal_curve.index,
            y=equal_curve["drawdown"] * 100,
            name="Drawdown Equal",
            line=dict(color="#f97316", width=1.4, dash="dash"),
            hovertemplate="%{x|%d/%m/%Y}<br>Drawdown: %{y:.2f}%<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig_eq.update_layout(height=580, hovermode="x unified", legend=dict(orientation="h", y=1.08, x=0))
    fig_eq.update_yaxes(title_text="Index (Base 100)", row=1, col=1)
    fig_eq.update_yaxes(title_text="%", row=2, col=1)
    st.plotly_chart(fig_eq, use_container_width=True)

    st.markdown("#### Bảng tổng hợp chỉ tiêu")
    st.dataframe(format_summary_display(summary), use_container_width=True)

    with st.expander("Xem thêm đường cong vốn giai đoạn Training & lợi suất theo tháng (Test)"):
        fig_tr = go.Figure()
        fig_tr.add_trace(
            go.Scatter(
                x=train_curve.index,
                y=train_curve["equity"] / results["initial_cash"] * 100,
                name="Training Min Variance",
                line=dict(color="#059669", width=2),
            )
        )
        fig_tr.update_layout(
            title=f"{label_prefix}Training Equity ({results['train_start'].date()} → {results['train_end'].date()})",
            yaxis_title="Index (Base 100)",
            height=340,
        )
        st.plotly_chart(fig_tr, use_container_width=True)

        m_table = monthly_returns_table(test_curve)
        st.markdown("**Lợi suất theo tháng — Test Min Variance (%)**")
        st.dataframe(m_table.round(2), use_container_width=True)


# ================= TAB 2: PORTFOLIO & REBALANCING =================
with tab_portfolio:
    st.subheader("Danh mục tái cân bằng gần nhất (Test Min Variance)")
    if not test_rebals.empty:
        completed = test_rebals[test_rebals.ticker.ne("BLOCKED")].copy()
        if not completed.empty:
            last_exec_date = completed.execution_date.max()
            latest = completed[completed.execution_date.eq(last_exec_date)].copy()
            st.caption(
                f"Ngày tín hiệu: **{latest['signal_date'].iloc[0].strftime('%d/%m/%Y')}** → "
                f"Ngày khớp lệnh (Open T+1): **{last_exec_date.strftime('%d/%m/%Y')}**"
            )

            bars_dict = {}
            for row in latest.itertuples():
                if row.ticker == "CASH":
                    bars_dict["CASH"] = float(row.target_weight)
                elif row.target_weight > 1e-6:
                    bars_dict[row.ticker] = float(row.target_weight)
            if "CASH" not in bars_dict:
                cash_w = float(latest["cash_weight"].iloc[0])
                if cash_w > 1e-6:
                    bars_dict["CASH"] = cash_w

            bars_df = pd.DataFrame(
                {"Mã / Tài sản": list(bars_dict.keys()), "Tỷ trọng": list(bars_dict.values())}
            )
            if not bars_df.empty:
                bars_df = bars_df.sort_values("Tỷ trọng", ascending=False)
                c_chart1, c_chart2 = st.columns([1.2, 1])
                with c_chart1:
                    fig_bar = px.bar(
                        bars_df,
                        x="Mã / Tài sản",
                        y="Tỷ trọng",
                        text=bars_df["Tỷ trọng"].map(lambda x: f"{x*100:.1f}%"),
                        color="Mã / Tài sản",
                        title=f"{label_prefix}Phân bổ mục tiêu kỳ gần nhất ({last_exec_date.strftime('%d/%m/%Y')})",
                    )
                    fig_bar.update_layout(showlegend=False, yaxis_tickformat=".0%", height=380)
                    st.plotly_chart(fig_bar, use_container_width=True)
                with c_chart2:
                    fig_pie = px.pie(
                        bars_df,
                        names="Mã / Tài sản",
                        values="Tỷ trọng",
                        hole=0.45,
                        title="Cơ cấu danh mục (%)",
                    )
                    fig_pie.update_layout(height=380)
                    st.plotly_chart(fig_pie, use_container_width=True)

            display_cols = [
                c for c in ["execution_date", "ticker", "score", "prior_weight", "target_weight", "cash_weight", "unfilled_buy"]
                if c in latest.columns
            ]
            st.dataframe(latest[display_cols].sort_values("target_weight", ascending=False), use_container_width=True)

            # Historical allocation stacked bar
            noncash_all = completed[completed.ticker.ne("CASH")].copy()
            if not noncash_all.empty:
                st.markdown("#### Lịch sử phân bổ tỷ trọng theo từng kỳ tái cân bằng")
                pivot_w = (
                    noncash_all.pivot_table(
                        index="execution_date", columns="ticker", values="target_weight", aggfunc="sum"
                    )
                    .fillna(0.0)
                )
                pivot_w["CASH"] = (1.0 - pivot_w.sum(axis=1)).clip(lower=0.0)
                pivot_w.index = pivot_w.index.strftime("%Y-%m-%d")
                fig_hist = px.bar(
                    pivot_w,
                    barmode="stack",
                    title="Tỷ trọng mục tiêu qua các tháng (bao gồm tiền mặt)",
                )
                fig_hist.update_layout(yaxis_tickformat=".0%", height=420, xaxis_title="Ngày khớp", yaxis_title="Tỷ trọng")
                st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("Tất cả kỳ tái cân bằng trong giai đoạn Test đều bị hoãn do volume = 0.")

        st.markdown("#### Nhật ký tái cân bằng & giao dịch (Test)")
        view_choice = st.radio(
            "Xem bảng chi tiết",
            options=["Tỷ trọng mục tiêu (Min Var)", "Nhật ký lệnh (Min Var)", "Tỷ trọng (Equal Weight)", "Nhật ký lệnh (Equal Weight)"],
            horizontal=True,
        )
        if view_choice == "Tỷ trọng mục tiêu (Min Var)":
            st.dataframe(test_rebals, use_container_width=True)
        elif view_choice == "Nhật ký lệnh (Min Var)":
            st.dataframe(test_trades, use_container_width=True)
        elif view_choice == "Tỷ trọng (Equal Weight)":
            st.dataframe(results["equal_rebals"], use_container_width=True)
        else:
            st.dataframe(results["equal_trades"], use_container_width=True)
    else:
        st.info("Không phát sinh kỳ tái cân bằng nào trong giai đoạn Test.")


# ================= TAB 3: GRID SEARCH =================
with tab_grid:
    st.subheader(f"Kết quả tối ưu tham số trên Training ({len(grid_results)} cấu hình)")
    if len(grid_results) == 1:
        st.info("Bạn đang tắt Grid Search; chỉ đánh giá cấu hình cơ sở (BASE).")

    valid_grid = grid_results[np.isfinite(grid_results["objective"])].copy()
    if not valid_grid.empty:
        valid_grid["config_label"] = valid_grid.apply(
            lambda r: f"RSI{int(r.rsi_period)}_M({int(r.macd_fast)}/{int(r.macd_slow)}/{int(r.macd_signal)})_w{r.weight_rsi:.1f}_cap{r.max_weight:.2f}_lb{int(r.lookback)}",
            axis=1,
        )
        top_n_plot = valid_grid.head(min(15, len(valid_grid)))
        fig_g = px.bar(
            top_n_plot.iloc[::-1],
            x="Sharpe",
            y="config_label",
            orientation="h",
            color="Return",
            color_continuous_scale="Blues",
            title="Top cấu hình theo Training Sharpe",
        )
        fig_g.update_layout(height=440, yaxis_title="", xaxis_title="Training Sharpe")
        st.plotly_chart(fig_g, use_container_width=True)

        if len(valid_grid) > 1:
            c_h1, c_h2 = st.columns(2)
            with c_h1:
                hm = valid_grid.pivot_table(
                    index="weight_rsi", columns="lookback", values="Sharpe", aggfunc="max"
                )
                fig_hm = px.imshow(
                    hm,
                    text_auto=".3f",
                    color_continuous_scale="YlGnBu",
                    title="Max Training Sharpe: weight_rsi vs lookback",
                )
                fig_hm.update_layout(height=320)
                st.plotly_chart(fig_hm, use_container_width=True)
            with c_h2:
                fig_sc = px.scatter(
                    valid_grid,
                    x="Volatility",
                    y="Return",
                    color="Sharpe",
                    hover_data=["rsi_period", "macd_fast", "macd_slow", "macd_signal", "weight_rsi", "max_weight", "lookback"],
                    title="Risk–Return các cấu hình (Training)",
                    color_continuous_scale="Viridis",
                )
                fig_sc.update_layout(height=320, xaxis_tickformat=".0%", yaxis_tickformat=".0%")
                st.plotly_chart(fig_sc, use_container_width=True)

    st.markdown("#### Bảng chi tiết tất cả cấu hình (sắp xếp theo Training Sharpe)")
    st.dataframe(grid_results.replace([np.inf, -np.inf], np.nan), use_container_width=True)


# ================= TAB 4: TICKER INDICATOR INSPECTOR =================
with tab_ticker:
    st.subheader("Soi tín hiệu kỹ thuật theo cấu hình tốt nhất")
    ticker_list = sorted(closes.columns.tolist())
    sel_ticker = st.selectbox("Chọn mã cổ phiếu", options=ticker_list, index=0)
    ind = results["best_ind"]

    price_s = closes[sel_ticker].dropna()
    rsi_s = ind["rsi"][sel_ticker].reindex(price_s.index)
    macd_s = ind["macd"][sel_ticker].reindex(price_s.index)
    sig_s = ind["signal"][sel_ticker].reindex(price_s.index)
    hist_s = ind["hist"][sel_ticker].reindex(price_s.index)

    date_range_opt = st.radio(
        "Phạm vi hiển thị",
        options=["Toàn bộ", "Giai đoạn Test", "12 tháng gần nhất"],
        horizontal=True,
    )
    if date_range_opt == "Giai đoạn Test":
        mask = price_s.index >= results["test_start"]
        price_s, rsi_s, macd_s, sig_s, hist_s = (
            price_s[mask], rsi_s[mask], macd_s[mask], sig_s[mask], hist_s[mask]
        )
    elif date_range_opt == "12 tháng gần nhất":
        cutoff = price_s.index.max() - pd.Timedelta(days=365)
        mask = price_s.index >= cutoff
        price_s, rsi_s, macd_s, sig_s, hist_s = (
            price_s[mask], rsi_s[mask], macd_s[mask], sig_s[mask], hist_s[mask]
        )

    if price_s.empty:
        st.info(f"Không có dữ liệu giá cho mã **{sel_ticker}** trong phạm vi thời gian đã chọn.")
    else:
        fig_ind = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.46, 0.27, 0.27],
            subplot_titles=(
                f"{sel_ticker} — Giá Close",
                f"Wilder RSI ({best_cfg.rsi_period}) | vùng lọc [{best_cfg.rsi_min:.0f}, {best_cfg.rsi_max:.0f}]",
                f"MACD ({best_cfg.macd_fast}/{best_cfg.macd_slow}/{best_cfg.macd_signal})",
            ),
        )
        fig_ind.add_trace(
            go.Scatter(x=price_s.index, y=price_s.values, name="Close", line=dict(color="#0f172a", width=1.9)),
            row=1, col=1,
        )
        fig_ind.add_trace(
            go.Scatter(x=rsi_s.index, y=rsi_s.values, name="RSI", line=dict(color="#7c3aed", width=1.6)),
            row=2, col=1,
        )
        fig_ind.add_hline(y=best_cfg.rsi_min, line_dash="dash", line_color="#16a34a", row=2, col=1)
        fig_ind.add_hline(y=best_cfg.rsi_max, line_dash="dash", line_color="#dc2626", row=2, col=1)

        hist_colors = ["#16a34a" if (pd.notna(v) and v > 0) else "#dc2626" for v in hist_s.values]
        fig_ind.add_trace(
            go.Bar(x=hist_s.index, y=hist_s.values, name="Histogram", marker_color=hist_colors),
            row=3, col=1,
        )
        fig_ind.add_trace(
            go.Scatter(x=macd_s.index, y=macd_s.values, name="MACD", line=dict(color="#2563eb", width=1.5)),
            row=3, col=1,
        )
        fig_ind.add_trace(
            go.Scatter(x=sig_s.index, y=sig_s.values, name="Signal", line=dict(color="#f59e0b", width=1.4)),
            row=3, col=1,
        )
        fig_ind.update_layout(height=680, hovermode="x unified", legend=dict(orientation="h", y=1.06))
        st.plotly_chart(fig_ind, use_container_width=True)

        last_idx = price_s.index[-1]
        last_rsi = rsi_s.iloc[-1]
        last_hist = hist_s.iloc[-1]
        in_filter = (
            pd.notna(last_rsi)
            and best_cfg.rsi_min <= last_rsi <= best_cfg.rsi_max
            and pd.notna(last_hist)
            and last_hist > 0
        )
        badge = (
            '<span class="badge-ok">ĐẠT BỘ LỌC RSI + MACD</span>'
            if in_filter
            else '<span class="badge-warn">KHÔNG ĐẠT BỘ LỌC</span>'
        )
        rsi_str = f"{last_rsi:.2f}" if pd.notna(last_rsi) else "N/A"
        hist_str = f"{last_hist:.4f}" if pd.notna(last_hist) else "N/A"
        st.markdown(
            f"Trạng thái phiên cuối (**{last_idx.strftime('%d/%m/%Y')}**): {badge} — "
            f"Close: `{price_s.iloc[-1]:.2f}` | RSI: `{rsi_str}` | Histogram: `{hist_str}`",
            unsafe_allow_html=True,
        )


# ================= TAB 5: AUDIT & EXCEL EXPORT =================
with tab_audit:
    st.subheader("Kiểm thử tính toàn vẹn (giống Cell 15 trong Notebook)")
    checks = run_integrity_checks(results, volumes)
    all_passed = all(ok for _, ok, _ in checks)
    if all_passed:
        st.success("✅ Tất cả kiểm thử cơ bản đều ĐẠT!")
    else:
        st.error("⚠️ Có kiểm thử không đạt — vui lòng xem chi tiết bên dưới.")

    for name, ok, detail in checks:
        icon = "✅" if ok else "❌"
        st.markdown(f"- {icon} **{name}** — {detail}")

    st.divider()
    st.subheader("Xuất báo cáo Excel (đủ 12 sheet giống Notebook)")
    st.markdown(
        "Bao gồm: `Summary`, `Config`, `Training_Grid`, `Train_Equity`, `Test_Equity`, "
        "`Equal_Equity`, `Test_Weights`, `Test_Trades`, `Train_Weights`, `Train_Trades`, "
        "`Equal_Weights`, `Equal_Trades`."
    )
    excel_bytes = build_excel_bytes(results)
    st.download_button(
        label="📥 Tải file RSI_MACD_Portfolio_Results.xlsx",
        data=excel_bytes,
        file_name="RSI_MACD_Portfolio_Results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )

    c_dl1, c_dl2 = st.columns(2)
    with c_dl1:
        st.download_button(
            "📄 Tải Summary (CSV)",
            data=summary.to_csv().encode("utf-8-sig"),
            file_name="summary_metrics.csv",
            mime="text/csv",
        )
    with c_dl2:
        st.download_button(
            "📄 Tải Test Trades (CSV)",
            data=test_trades.to_csv(index=False).encode("utf-8-sig"),
            file_name="test_trades.csv",
            mime="text/csv",
        )


# ================= TAB 6: GEMINI AI ASSISTANT =================
with tab_ai:
    st.subheader("🤖 Trợ lý phân tích định lượng Gemini API")
    st.caption(
        f"Sử dụng **Google GenAI SDK** (`google-genai`) & **Interactions API** với model `{gemini_model}`. "
        "Kết quả chỉ phục vụ nghiên cứu, không phải khuyến nghị đầu tư."
    )

    active_api_key = get_gemini_api_key(sidebar_api_key)

    if genai is None:
        st.error("Chưa cài đặt thư viện `google-genai`. Vui lòng chạy `pip install -U google-genai`.")
    elif not active_api_key:
        st.info(
            "🔑 Nhập **Gemini API Key** ở thanh bên trái (hoặc cấu hình `GEMINI_API_KEY` trong "
            "Streamlit Secrets / biến môi trường) để bật tính năng phân tích AI và hỏi đáp trực tiếp "
            "về kết quả danh mục. Toàn bộ tính năng định lượng và xuất Excel vẫn hoạt động bình thường không cần API key."
        )
        with st.expander("Cách lấy và cấu hình GEMINI_API_KEY trên Streamlit Cloud"):
            st.markdown(
                """
                1. Truy cập [Google AI Studio](https://aistudio.google.com/apikey) để tạo API Key.
                2. Trên **Streamlit Community Cloud** → **App Settings** → **Secrets**, thêm:
                   ```toml
                   GEMINI_API_KEY = "AIza..."
                   ```
                3. Không bao giờ commit API Key trực tiếp lên GitHub!
                """
            )
    else:
        context_text = build_portfolio_context_text(results)

        col_ai1, col_ai2 = st.columns([2, 1])
        with col_ai1:
            gen_report_btn = st.button(
                "✨ Tạo báo cáo phân tích tự động (Streaming)",
                type="primary",
                use_container_width=True,
            )
        with col_ai2:
            if st.button("🗑️ Xóa hội thoại AI", use_container_width=True):
                st.session_state["gemini_report"] = None
                st.session_state["gemini_chat"] = []
                st.session_state["gemini_prev_id"] = None
                st.session_state["gemini_seeded"] = False
                st.rerun()

        if gen_report_btn:
            report_prompt = (
                "Dưới đây là toàn bộ kết quả backtest thực tế vừa chạy từ ứng dụng:\n\n"
                f"{context_text}\n\n"
                "Hãy viết báo cáo phân tích ngắn gọn, sắc bén theo 5 mục sau (dùng Markdown rõ ràng):\n"
                "1. **Tóm tắt hiệu suất ngoài mẫu**: So sánh Min Variance vs Equal Weight (lợi suất, Sharpe, biến động, MDD, chi phí).\n"
                "2. **Đánh giá độ ổn định & nguy cơ Overfitting**: So sánh Training vs Test và Top 5 cấu hình Grid Search.\n"
                "3. **Nhận xét danh mục tái cân bằng gần nhất**: Mức độ tập trung, tỷ trọng tiền mặt, tín hiệu RSI/MACD.\n"
                "4. **Rủi ro & hạn chế dữ liệu**: Survivorship bias, phiên volume = 0, phí/thuế, lô giao dịch.\n"
                "5. **Gợi ý kiểm định tiếp theo** (mang tính nghiên cứu, không khuyến nghị mua/bán)."
            )
            try:
                gen, meta = stream_gemini_interaction(
                    api_key=active_api_key,
                    model=gemini_model,
                    prompt=report_prompt,
                    previous_interaction_id=None,
                    max_output_tokens=2048,
                )
                st.markdown("#### 📄 Báo cáo phân tích AI")
                full_report = st.write_stream(gen)
                st.session_state["gemini_report"] = full_report
                st.session_state["gemini_prev_id"] = meta.get("interaction_id")
                st.session_state["gemini_seeded"] = True
            except Exception as exc:
                st.error(f"❌ Lỗi gọi Gemini API: {exc}")
        elif st.session_state.get("gemini_report"):
            st.markdown("#### 📄 Báo cáo phân tích AI")
            st.markdown(st.session_state["gemini_report"])

        st.divider()
        st.markdown("#### 💬 Hỏi đáp tiếp nối về danh mục (Multi-turn Chat)")

        if "gemini_chat" not in st.session_state:
            st.session_state["gemini_chat"] = []

        for msg in st.session_state["gemini_chat"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_q = st.chat_input(
            "VD: Vì sao Min Variance vượt trội Equal Weight kỳ Test? Hay có dấu hiệu overfitting không?"
        )
        if user_q:
            st.session_state["gemini_chat"].append({"role": "user", "content": user_q})
            with st.chat_message("user"):
                st.markdown(user_q)

            if not st.session_state.get("gemini_seeded") or not st.session_state.get("gemini_prev_id"):
                turn_prompt = (
                    "Ngữ cảnh kết quả backtest hiện tại:\n\n"
                    f"{context_text}\n\n"
                    f"Câu hỏi của người dùng: {user_q}"
                )
                prev_id = None
            else:
                turn_prompt = user_q
                prev_id = st.session_state.get("gemini_prev_id")

            with st.chat_message("assistant"):
                try:
                    gen, meta = stream_gemini_interaction(
                        api_key=active_api_key,
                        model=gemini_model,
                        prompt=turn_prompt,
                        previous_interaction_id=prev_id,
                        max_output_tokens=1536,
                    )
                    answer = st.write_stream(gen)
                    st.session_state["gemini_chat"].append({"role": "assistant", "content": answer})
                    st.session_state["gemini_prev_id"] = meta.get("interaction_id")
                    st.session_state["gemini_seeded"] = True
                except Exception as exc:
                    st.error(f"❌ Lỗi gọi Gemini API: {exc}")
