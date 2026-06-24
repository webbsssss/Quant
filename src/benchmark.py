"""
Benchmarking and overfitting diagnostics.

Turns a raw equity curve into a defensible report: side-by-side performance
against passive and rule-based benchmarks, plus two statistics that a skeptical
reviewer will ask for first --

  * Deflated Sharpe Ratio (DSR): the probability that the true Sharpe is above
    zero once you account for non-normal returns AND the number of strategy
    variants that were tried. A high in-sample Sharpe found after testing many
    thresholds is worth far less than the same Sharpe found in one shot.

  * Probability of Backtest Overfitting (PBO): via Combinatorially Symmetric
    Cross-Validation (Bailey, Borwein, Lopez de Prado, Zhu). It estimates how
    often the configuration that looks best in-sample lands below the median
    out-of-sample -- i.e. how often the selection procedure is fooling itself.

References: Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio";
Bailey et al. (2017), "The Probability of Backtest Overfitting".
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, rankdata, skew

logger = logging.getLogger(__name__)

TRADING_DAYS = 252
EULER_MASCHERONI = 0.5772156649015329


# ------------------------------------------------------------------ #
# Equity / return helpers
# ------------------------------------------------------------------ #

def equity_to_returns(equity: pd.Series) -> pd.Series:
    """Simple period-over-period returns from an equity curve."""
    return equity.astype(float).pct_change().dropna()


def returns_to_equity(returns: pd.Series, initial: float = 1.0) -> pd.Series:
    """Compound a return series back into an equity curve."""
    return initial * (1.0 + returns).cumprod()


def buy_and_hold_equity(price: pd.Series, initial_capital: float = 1_000_000) -> pd.Series:
    """Equity curve of holding one instrument from the first available bar."""
    price = price.astype(float).dropna()
    if price.empty:
        return pd.Series(dtype=float)
    return initial_capital * price / price.iloc[0]


def equal_weight_equity(
    price_dict: Dict[str, pd.Series], initial_capital: float = 1_000_000
) -> pd.Series:
    """Equity of an equal-weight, buy-and-hold basket rebalanced only at entry."""
    norm_curves = []
    for sym, px in price_dict.items():
        px = px.astype(float).dropna()
        if px.empty:
            continue
        norm_curves.append(px / px.iloc[0])
    if not norm_curves:
        return pd.Series(dtype=float)
    basket = pd.concat(norm_curves, axis=1).dropna(how="all")
    # Average across whatever names are present on each date.
    return initial_capital * basket.mean(axis=1)


# ------------------------------------------------------------------ #
# Performance statistics
# ------------------------------------------------------------------ #

def performance_stats(
    returns: pd.Series,
    rf_annual: float = 0.065,
    periods_per_year: int = TRADING_DAYS,
) -> dict:
    """Standard risk/return metrics for one return stream.

    Sharpe and Sortino are computed on returns in EXCESS of the risk-free
    rate, so a strategy that merely matches the ~6.5% govt yield scores ~0.
    """
    returns = returns.astype(float).dropna()
    n = len(returns)
    if n < 2:
        return {k: 0.0 for k in (
            "cagr", "volatility", "sharpe", "sortino",
            "max_drawdown", "calmar", "positive_day_rate", "n_periods",
        )}

    growth = float((1.0 + returns).prod())
    cagr = growth ** (periods_per_year / n) - 1.0 if growth > 0 else -1.0
    vol = float(returns.std(ddof=1)) * math.sqrt(periods_per_year)
    excess = cagr - rf_annual

    sharpe = excess / vol if vol > 0 else 0.0

    downside = returns[returns < 0]
    dd_dev = float(downside.std(ddof=1)) * math.sqrt(periods_per_year) if len(downside) > 1 else 0.0
    sortino = excess / dd_dev if dd_dev > 0 else 0.0

    equity = returns_to_equity(returns)
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    max_dd = float(drawdown.min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    return {
        "cagr": cagr,
        "volatility": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "positive_day_rate": float((returns > 0).mean()),
        "n_periods": n,
    }


def _per_period_sharpe(returns: np.ndarray, rf_per_period: float = 0.0) -> float:
    """Non-annualised Sharpe of a return array (used by DSR / PBO)."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2:
        return 0.0
    sd = r.std(ddof=1)
    if sd == 0:
        return 0.0
    return float((r.mean() - rf_per_period) / sd)


def per_period_sharpe(returns, rf_per_period: float = 0.0) -> float:
    """Public alias: non-annualised Sharpe of a return series/array."""
    return _per_period_sharpe(np.asarray(returns, dtype=float), rf_per_period)


# ------------------------------------------------------------------ #
# Deflated Sharpe Ratio
# ------------------------------------------------------------------ #

def _expected_max_sharpe(sr_trials: Sequence[float]) -> float:
    """Expected maximum (per-period) Sharpe under N independent trials.

    SR* = sqrt(Var(SR_trials)) * [ (1-gamma)-Z^-1(1 - 1/N) + gamma-Z^-1(1 - 1/(N-e)) ]
    """
    sr_trials = np.asarray([s for s in sr_trials if np.isfinite(s)], dtype=float)
    n = sr_trials.size
    if n < 2:
        return 0.0
    var_sr = sr_trials.var(ddof=1)
    if var_sr <= 0:
        return 0.0
    term = (
        (1.0 - EULER_MASCHERONI) * norm.ppf(1.0 - 1.0 / n)
        + EULER_MASCHERONI * norm.ppf(1.0 - 1.0 / (n * math.e))
    )
    return float(math.sqrt(var_sr) * term)


def deflated_sharpe_ratio(
    returns: pd.Series,
    sr_trials: Optional[Sequence[float]] = None,
    rf_annual: float = 0.065,
    periods_per_year: int = TRADING_DAYS,
) -> dict:
    """Probabilistic and deflated Sharpe ratios for a single return stream.

    `sr_trials` should be the per-period Sharpes of every strategy variant that
    was evaluated during selection (e.g. one per threshold in a grid search).
    When provided, the benchmark Sharpe SR* is the *expected maximum* across
    those trials, so a Sharpe that merely looks good because many were tried is
    correctly discounted. When omitted, SR* = 0 (the plain Probabilistic
    Sharpe Ratio).
    """
    r = returns.astype(float).dropna().values
    n = r.size
    out = {
        "sharpe_annual": 0.0,
        "sharpe_per_period": 0.0,
        "sr_star_per_period": 0.0,
        "n_trials": int(len(sr_trials)) if sr_trials is not None else 1,
        "skew": 0.0,
        "kurtosis": 0.0,
        "psr": 0.0,
        "deflated_sharpe": 0.0,
        "n_periods": int(n),
    }
    if n < 8:
        return out

    rf_pp = rf_annual / periods_per_year
    sr_hat = _per_period_sharpe(r, rf_pp)
    g3 = float(skew(r, bias=False))
    g4 = float(kurtosis(r, fisher=False, bias=False))  # non-excess (normal=3)

    sr_star = _expected_max_sharpe(sr_trials) if sr_trials is not None else 0.0

    denom = 1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * sr_hat ** 2
    denom = max(denom, 1e-12)
    z = (sr_hat - sr_star) * math.sqrt(n - 1) / math.sqrt(denom)

    out.update({
        "sharpe_annual": sr_hat * math.sqrt(periods_per_year),
        "sharpe_per_period": sr_hat,
        "sr_star_per_period": sr_star,
        "skew": g3,
        "kurtosis": g4,
        "psr": float(norm.cdf((sr_hat - 0.0) * math.sqrt(n - 1) / math.sqrt(denom))),
        "deflated_sharpe": float(norm.cdf(z)),
    })
    return out


# ------------------------------------------------------------------ #
# Probability of Backtest Overfitting (CSCV)
# ------------------------------------------------------------------ #

def cscv_pbo(returns_matrix: pd.DataFrame, n_splits: int = 10) -> dict:
    """Probability of Backtest Overfitting via combinatorially symmetric CV.

    `returns_matrix`: rows = time periods, columns = candidate configurations.
    The matrix is split into `n_splits` contiguous blocks (n_splits must be
    even). For every way of choosing half the blocks as in-sample, we pick the
    best in-sample config and record its out-of-sample rank. PBO is the share
    of splits where that "winner" finishes below the OOS median.
    """
    M = returns_matrix.dropna(how="any")
    n_configs = M.shape[1]
    result = {"pbo": float("nan"), "n_configs": int(n_configs),
              "n_splits": int(n_splits), "n_combinations": 0,
              "logits": []}
    if n_configs < 2 or M.shape[0] < n_splits * 2:
        logger.warning("CSCV: not enough configs/observations for PBO.")
        return result
    if n_splits % 2 != 0:
        n_splits -= 1

    blocks = np.array_split(np.arange(M.shape[0]), n_splits)
    arr = M.values  # T x N
    half = n_splits // 2

    logits: List[float] = []
    for is_idx in combinations(range(n_splits), half):
        is_rows = np.concatenate([blocks[b] for b in is_idx])
        oos_rows = np.concatenate(
            [blocks[b] for b in range(n_splits) if b not in is_idx]
        )

        is_sr = np.array([_per_period_sharpe(arr[is_rows, c]) for c in range(n_configs)])
        oos_sr = np.array([_per_period_sharpe(arr[oos_rows, c]) for c in range(n_configs)])

        best = int(np.nanargmax(is_sr))
        # Rank of the IS winner among OOS performances (1 = worst .. N = best).
        oos_rank = rankdata(oos_sr, method="average")[best]
        omega = oos_rank / (n_configs + 1.0)
        omega = min(max(omega, 1e-6), 1.0 - 1e-6)
        logits.append(math.log(omega / (1.0 - omega)))

    logits_arr = np.asarray(logits)
    result["pbo"] = float((logits_arr <= 0).mean())
    result["n_combinations"] = int(len(logits))
    result["median_logit"] = float(np.median(logits_arr))
    return result


# ------------------------------------------------------------------ #
# Report assembly
# ------------------------------------------------------------------ #

def _markdown_table(df: pd.DataFrame) -> List[str]:
    """Render a DataFrame (with a named index) as GitHub-flavoured markdown."""
    index_name = df.index.name or ""
    headers = [index_name] + [str(c) for c in df.columns]
    rows = [headers, ["---"] * len(headers)]
    for idx, row in df.iterrows():
        rows.append([str(idx)] + [str(v) for v in row.tolist()])
    return ["| " + " | ".join(r) + " |" for r in rows]

@dataclass
class BenchmarkReport:
    rf_annual: float = 0.065
    periods_per_year: int = TRADING_DAYS
    rows: List[dict] = field(default_factory=list)
    dsr: dict = field(default_factory=dict)
    pbo: dict = field(default_factory=dict)
    curves: Dict[str, pd.Series] = field(default_factory=dict)
    bootstrap: dict = field(default_factory=dict)
    reality_check: dict = field(default_factory=dict)

    def add_curve(self, name: str, equity: pd.Series) -> None:
        stats = performance_stats(
            equity_to_returns(equity), self.rf_annual, self.periods_per_year
        )
        stats["name"] = name
        self.rows.append(stats)
        self.curves[name] = equity.astype(float)

    def table(self) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame()
        cols = ["name", "cagr", "volatility", "sharpe", "sortino",
                "max_drawdown", "calmar", "positive_day_rate", "n_periods"]
        return pd.DataFrame(self.rows)[cols].set_index("name")

    def to_dict(self) -> dict:
        return {
            "rf_annual": self.rf_annual,
            "performance": self.table().reset_index().to_dict(orient="records"),
            "deflated_sharpe": self.dsr,
            "pbo": self.pbo,
            "bootstrap": self.bootstrap,
            "reality_check": self.reality_check,
        }

    def to_markdown(self, title: str = "Strategy Benchmark Report") -> str:
        df = self.table()
        lines = [f"# {title}", ""]
        if not df.empty:
            disp = df.copy()
            for c in ("cagr", "volatility", "max_drawdown", "positive_day_rate"):
                if c in disp:
                    disp[c] = (disp[c] * 100).map(lambda v: f"{v:.2f}%")
            for c in ("sharpe", "sortino", "calmar"):
                if c in disp:
                    disp[c] = disp[c].map(lambda v: f"{v:.2f}")
            lines.append("## Performance vs benchmarks")
            lines.append("")
            lines.extend(_markdown_table(disp))
            lines.append("")
        if self.dsr:
            d = self.dsr
            lines += [
                "## Overfitting diagnostics",
                "",
                f"- Annualised Sharpe: **{d.get('sharpe_annual', 0):.2f}**",
                f"- Trials evaluated (selection): **{d.get('n_trials', 1)}**",
                f"- Return skew / kurtosis: {d.get('skew', 0):.2f} / {d.get('kurtosis', 0):.2f}",
                f"- Probabilistic Sharpe Ratio (vs 0): **{d.get('psr', 0):.1%}**",
                f"- Deflated Sharpe Ratio (vs expected best-of-trials): **{d.get('deflated_sharpe', 0):.1%}**",
                "",
            ]
        if self.pbo and not math.isnan(self.pbo.get("pbo", float("nan"))):
            lines += [
                f"- Probability of Backtest Overfitting (PBO): "
                f"**{self.pbo['pbo']:.1%}** "
                f"(over {self.pbo.get('n_combinations', 0)} CSCV splits, "
                f"{self.pbo.get('n_configs', 0)} configs)",
                "",
            ]
        if self.bootstrap and not math.isnan(self.bootstrap.get("lo", float("nan"))):
            b = self.bootstrap
            lines += [
                f"- Stationary-bootstrap 95% CI for annualised Sharpe "
                f"({b.get('n_boot', 0)} resamples): "
                f"**[{b.get('lo', 0):.2f}, {b.get('hi', 0):.2f}]** "
                f"(point {b.get('point', 0):.2f})",
                "",
            ]
        if self.reality_check and not math.isnan(self.reality_check.get("pvalue", float("nan"))):
            rc = self.reality_check
            lines += [
                f"- White's Reality Check p-value (best of "
                f"{rc.get('n_strategies', 0)} configs vs equal-weight): "
                f"**{rc['pvalue']:.3f}** (low = the edge survives the config search)",
                "",
            ]
        lines += [
            "_Interpretation: DSR is the probability the true Sharpe exceeds the "
            "best you'd expect from luck across all trials; higher is better. "
            "PBO is the probability the selected configuration is overfit; lower "
            "is better (rule of thumb: < 50%, ideally < 20%). Benchmarks are "
            "gross of costs while the strategy is net, so the comparison is "
            "conservative._",
        ]
        return "\n".join(lines)
