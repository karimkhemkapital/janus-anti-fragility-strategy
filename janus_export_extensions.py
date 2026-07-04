import numpy as np
import pandas as pd
import statsmodels.api as sm
from dataclasses import replace
from itertools import product
from typing import Any, Callable, Dict, List, Optional, Tuple
from statsmodels.tsa.stattools import adfuller, coint, kpss


def compute_stats(ret: pd.Series, name: str) -> Dict[str, Any]:
    r = pd.Series(ret).dropna()
    if len(r) < 30:
        return {"strat": name}
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(r)) - 1 if eq.iloc[-1] > 0 else -1
    vol = r.std() * np.sqrt(252)
    sharpe = r.mean() * 252 / vol if vol > 0 else 0
    dd = eq / eq.cummax() - 1
    maxdd = dd.min()
    calmar = cagr / abs(maxdd) if maxdd < 0 else 0
    return {"strat": name, "CAGR": cagr, "Sharpe": sharpe, "MaxDD": maxdd, "Calmar": calmar}


def cumulative_return(returns: pd.Series) -> float:
    r = pd.Series(returns).dropna()
    if len(r) == 0:
        return np.nan
    return float((1 + r).prod() - 1)


def max_drawdown_from_returns(returns: pd.Series) -> float:
    r = pd.Series(returns).dropna()
    if len(r) == 0:
        return np.nan
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    return float(dd.min())


def safe_adf_row(name: str, series: pd.Series) -> Dict[str, Any]:
    s = pd.Series(series).dropna()
    row = {"series": name, "obs": len(s), "adf_stat": np.nan, "adf_pvalue": np.nan, "adf_lags": np.nan, "adf_nobs": np.nan}
    if len(s) < 30 or s.nunique() < 2:
        return row
    try:
        stat, pvalue, lags, nobs, _, _ = adfuller(s, autolag="AIC")
        row.update({"adf_stat": stat, "adf_pvalue": pvalue, "adf_lags": lags, "adf_nobs": nobs})
    except Exception:
        pass
    return row


def safe_kpss_row(name: str, series: pd.Series) -> Dict[str, Any]:
    s = pd.Series(series).dropna()
    row = {"series": name, "kpss_stat": np.nan, "kpss_pvalue": np.nan, "kpss_lags": np.nan}
    if len(s) < 30 or s.nunique() < 2:
        return row
    try:
        stat, pvalue, lags, _ = kpss(s, regression="c", nlags="auto")
        row.update({"kpss_stat": stat, "kpss_pvalue": pvalue, "kpss_lags": lags})
    except Exception:
        pass
    return row


def binary_entropy(probability: float) -> float:
    p = float(np.clip(probability, 0.0, 1.0))
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p)))


def classify_pair_role(sym_plus: str, sym_minus: str, profiles: Dict[str, Dict[str, Any]]) -> Tuple[str, str]:
    plus_class = profiles.get(sym_plus, {}).get("classification", "")
    minus_class = profiles.get(sym_minus, {}).get("classification", "")
    if plus_class == "FRAGILE" and minus_class == "ANTI-FRAGILE":
        return "canonical_fragile_antifragile", "main_evidence"
    return "generalization_or_misaligned", "secondary_test"


def build_asset_diagnostics_exports(price_series: pd.Series, model: Any, config: Any,
                                    asset_history_builder: Callable[..., pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    hist = asset_history_builder(price_series, model, config=config)
    reg = model.reg_df.copy()
    window = max(config.rolling_fragility_window, 63)

    rolling = pd.DataFrame(index=hist.index)
    rolling["variance_252"] = hist["variance_252"]
    rolling["excess_return"] = hist["excess_return"]
    source = hist[["variance_252", "excess_return"]].dropna()
    if len(source) >= window:
        mx = source["variance_252"].rolling(window).mean()
        my = source["excess_return"].rolling(window).mean()
        cov = source["variance_252"].rolling(window).cov(source["excess_return"])
        var = source["variance_252"].rolling(window).var()
        slope = cov / var.replace(0, np.nan)
        beta_roll = -slope
        alpha_roll = my - slope * mx
        r2_roll = source["variance_252"].rolling(window).corr(source["excess_return"]) ** 2
        rolling.loc[source.index, "beta_roll"] = beta_roll
        rolling.loc[source.index, "alpha_roll"] = alpha_roll
        rolling.loc[source.index, "r2_roll"] = r2_roll
    else:
        rolling["beta_roll"] = np.nan
        rolling["alpha_roll"] = np.nan
        rolling["r2_roll"] = np.nan
    rolling["classification_roll"] = np.where(rolling["beta_roll"] > 0, "FRAGILE", np.where(rolling["beta_roll"] < 0, "ANTI-FRAGILE", "NEUTRAL"))

    fragility_hac = pd.DataFrame([{"status": "insufficient_data"}])
    if len(reg) >= 60:
        X = sm.add_constant(reg["variance"])
        fit = sm.OLS(reg["excess"], X).fit(cov_type="HAC", cov_kwds={"maxlags": min(config.hac_lags, max(1, len(reg) // 10))})
        conf_int = fit.conf_int()
        slope = float(fit.params.get("variance", np.nan))
        fragility_hac = pd.DataFrame([{
            "obs": float(fit.nobs),
            "alpha": float(fit.params.get("const", np.nan)),
            "slope_variance": slope,
            "beta": -slope,
            "slope_tvalue": float(fit.tvalues.get("variance", np.nan)),
            "slope_pvalue": float(fit.pvalues.get("variance", np.nan)),
            "beta_ci_low": float(-conf_int.loc["variance", 1]) if "variance" in conf_int.index else np.nan,
            "beta_ci_high": float(-conf_int.loc["variance", 0]) if "variance" in conf_int.index else np.nan,
            "rsquared": float(getattr(fit, "rsquared", np.nan)),
            "classification": "FRAGILE" if -slope > 0 else "ANTI-FRAGILE" if -slope < 0 else "NEUTRAL",
        }])

    valid_beta = rolling["beta_roll"].dropna()
    residuals = hist["regression_residual"].dropna()
    beta_sign_changes = int((np.sign(valid_beta).diff().fillna(0) != 0).sum()) if len(valid_beta) else 0
    fragility_tests = pd.DataFrame([{
        "obs": len(hist),
        "regression_obs": len(reg),
        "beta_full": model.beta,
        "alpha_full": model.alpha,
        "r2_full": model.r2,
        "classification_full": model.classification,
        "rolling_beta_mean": valid_beta.mean() if len(valid_beta) else np.nan,
        "rolling_beta_std": valid_beta.std() if len(valid_beta) else np.nan,
        "rolling_fragile_share": float((valid_beta > 0).mean()) if len(valid_beta) else np.nan,
        "rolling_antifragile_share": float((valid_beta < 0).mean()) if len(valid_beta) else np.nan,
        "rolling_sign_changes": beta_sign_changes,
        "residual_mean": residuals.mean() if len(residuals) else np.nan,
        "residual_std": residuals.std() if len(residuals) else np.nan,
        "hac_beta": fragility_hac.iloc[0].get("beta", np.nan),
        "hac_slope_pvalue": fragility_hac.iloc[0].get("slope_pvalue", np.nan),
    }])

    return {
        "calc_history": hist,
        "fragility_reg": model.reg_df,
        "rolling_fragility": rolling,
        "fragility_hac": fragility_hac,
        "fragility_tests": fragility_tests,
    }

def forward_compound_series(returns: pd.Series, horizon: int) -> pd.Series:
    values = pd.Series(returns).fillna(0).to_numpy(dtype=float)
    out = np.full(len(values), np.nan, dtype=float)
    for i in range(len(values) - horizon):
        out[i] = np.prod(1.0 + values[i + 1:i + 1 + horizon]) - 1.0
    return pd.Series(out, index=pd.Series(returns).index)


def forward_drawdown_series(returns: pd.Series, horizon: int) -> pd.Series:
    values = pd.Series(returns).fillna(0).to_numpy(dtype=float)
    out = np.full(len(values), np.nan, dtype=float)
    for i in range(len(values) - horizon):
        path = np.cumprod(1.0 + values[i + 1:i + 1 + horizon])
        if len(path) == 0:
            continue
        dd = path / np.maximum.accumulate(path) - 1.0
        out[i] = float(dd.min())
    return pd.Series(out, index=pd.Series(returns).index)


def returns_from_regime(history: pd.DataFrame, regime: pd.Series) -> pd.Series:
    reg = pd.Series(regime).reindex(history.index).fillna(False).astype(bool)
    pos_plus = (~reg).shift(1).fillna(True).astype(float)
    pos_minus = reg.shift(1).fillna(False).astype(float)
    return pos_plus * history["ret_plus"] + pos_minus * history["ret_minus"]


def build_stationarity_table(history: pd.DataFrame, diag: pd.DataFrame) -> pd.DataFrame:
    log_spread = np.log(history["price_plus"]) - np.log(history["price_minus"])
    rho_gap = diag["rho_plus"].reindex(history.index) - diag["rho_minus"].reindex(history.index)
    series_map = {
        "H2_plus": diag["H2_plus"].reindex(history.index),
        "psi_plus": diag["psi_plus"].reindex(history.index),
        "log_spread": log_spread,
        "rho_gap": rho_gap,
    }
    rows = []
    for name, series in series_map.items():
        row = {"series": name}
        row.update(safe_adf_row(name, series))
        row.update({k: v for k, v in safe_kpss_row(name, series).items() if k != "series"})
        row["stationary_vote"] = (row.get("adf_pvalue", np.nan) <= 0.05) and (row.get("kpss_pvalue", np.nan) >= 0.05)
        rows.append(row)
    return pd.DataFrame(rows)


def build_cointegration_table(history: pd.DataFrame) -> pd.DataFrame:
    aligned = pd.DataFrame({
        "log_plus": np.log(history["price_plus"]),
        "log_minus": np.log(history["price_minus"]),
    }).dropna()
    if len(aligned) < 60:
        return pd.DataFrame([{"status": "insufficient_data", "obs": len(aligned)}])
    coint_t, coint_pvalue, crit_values = coint(aligned["log_plus"], aligned["log_minus"])
    fit = sm.OLS(aligned["log_minus"], sm.add_constant(aligned["log_plus"])).fit()
    spread = fit.resid
    spread_adf = safe_adf_row("engle_granger_spread", spread)
    return pd.DataFrame([{
        "obs": len(aligned),
        "coint_t": coint_t,
        "coint_pvalue": coint_pvalue,
        "crit_1pct": crit_values[0],
        "crit_5pct": crit_values[1],
        "crit_10pct": crit_values[2],
        "hedge_ratio": float(fit.params.get("log_plus", np.nan)),
        "intercept": float(fit.params.get("const", np.nan)),
        "spread_adf_stat": spread_adf.get("adf_stat", np.nan),
        "spread_adf_pvalue": spread_adf.get("adf_pvalue", np.nan),
    }])


def build_leadlag_table(history: pd.DataFrame, diag: pd.DataFrame, config: Any) -> pd.DataFrame:
    signal = (-diag["H2_plus"]).reindex(history.index)
    relative_return = (history["ret_minus"] - history["ret_plus"]).reindex(history.index)
    rows = []
    for lag in config.lead_lag_horizons:
        aligned = pd.concat({
            "signal": signal,
            "relative_return": relative_return.shift(-lag),
        }, axis=1).dropna()
        rows.append({
            "lag": lag,
            "obs": len(aligned),
            "corr_signal_vs_rel_return": aligned["signal"].corr(aligned["relative_return"]) if len(aligned) else np.nan,
            "signal_mean": aligned["signal"].mean() if len(aligned) else np.nan,
            "relative_return_mean": aligned["relative_return"].mean() if len(aligned) else np.nan,
        })
    return pd.DataFrame(rows)


def build_regime_bucket_table(history: pd.DataFrame, diag: pd.DataFrame) -> pd.DataFrame:
    h2 = diag["H2_plus"].reindex(history.index)
    abs_h2 = h2.abs().dropna()
    neutral_band = float(abs_h2.quantile(0.33)) if len(abs_h2) else 0.0
    bucket = pd.Series("neutral", index=history.index)
    bucket[h2 < -neutral_band] = "negative"
    bucket[h2 > neutral_band] = "positive"
    df = history.copy()
    df["bucket"] = bucket
    df["h2_plus"] = h2
    df["relative_return"] = df["ret_minus"] - df["ret_plus"]
    rows = []
    for label, chunk in df.groupby("bucket"):
        rows.append({
            "bucket": label,
            "obs": len(chunk),
            "share": len(chunk) / len(df) if len(df) else np.nan,
            "mean_h2_plus": chunk["h2_plus"].mean(),
            "mean_strategy_return": chunk["strategy_return"].mean(),
            "mean_plus_return": chunk["ret_plus"].mean(),
            "mean_minus_return": chunk["ret_minus"].mean(),
            "mean_relative_return": chunk["relative_return"].mean(),
            "minus_win_rate": (chunk["ret_minus"] > chunk["ret_plus"]).mean(),
        })
    return pd.DataFrame(rows)

def build_forward_return_table(history: pd.DataFrame, config: Any) -> pd.DataFrame:
    series_map = {
        "strategy": history["strategy_return"],
        "plus": history["ret_plus"],
        "minus": history["ret_minus"],
    }
    forward_map = {name: {h: forward_compound_series(series, h) for h in config.forward_horizons} for name, series in series_map.items()}
    event_masks = {"entry": history["entry_signal"] == 1, "exit": history["exit_signal"] == 1}
    rows = []
    for event_name, mask in event_masks.items():
        for horizon in config.forward_horizons:
            strat_vals = forward_map["strategy"][horizon][mask].dropna()
            plus_vals = forward_map["plus"][horizon][mask].dropna()
            minus_vals = forward_map["minus"][horizon][mask].dropna()
            rows.append({
                "event": event_name,
                "horizon": horizon,
                "obs": len(strat_vals),
                "strategy_mean": strat_vals.mean() if len(strat_vals) else np.nan,
                "strategy_median": strat_vals.median() if len(strat_vals) else np.nan,
                "strategy_hit_rate": (strat_vals > 0).mean() if len(strat_vals) else np.nan,
                "plus_mean": plus_vals.mean() if len(plus_vals) else np.nan,
                "minus_mean": minus_vals.mean() if len(minus_vals) else np.nan,
                "relative_mean": (minus_vals - plus_vals).mean() if len(strat_vals) else np.nan,
            })
    return pd.DataFrame(rows)


def build_forward_drawdown_table(history: pd.DataFrame, config: Any) -> pd.DataFrame:
    draw_map = {
        "strategy": {h: forward_drawdown_series(history["strategy_return"], h) for h in config.forward_horizons},
        "plus": {h: forward_drawdown_series(history["ret_plus"], h) for h in config.forward_horizons},
        "minus": {h: forward_drawdown_series(history["ret_minus"], h) for h in config.forward_horizons},
    }
    event_masks = {"entry": history["entry_signal"] == 1, "exit": history["exit_signal"] == 1}
    rows = []
    for event_name, mask in event_masks.items():
        for horizon in config.forward_horizons:
            strat_vals = draw_map["strategy"][horizon][mask].dropna()
            plus_vals = draw_map["plus"][horizon][mask].dropna()
            minus_vals = draw_map["minus"][horizon][mask].dropna()
            rows.append({
                "event": event_name,
                "horizon": horizon,
                "obs": len(strat_vals),
                "strategy_dd_mean": strat_vals.mean() if len(strat_vals) else np.nan,
                "strategy_dd_median": strat_vals.median() if len(strat_vals) else np.nan,
                "strategy_dd_worst": strat_vals.min() if len(strat_vals) else np.nan,
                "plus_dd_mean": plus_vals.mean() if len(plus_vals) else np.nan,
                "minus_dd_mean": minus_vals.mean() if len(minus_vals) else np.nan,
            })
    return pd.DataFrame(rows)


def build_persistence_table(history: pd.DataFrame) -> pd.DataFrame:
    state = history["regime"].astype(int)
    runs = []
    for _, block in state.groupby(state.ne(state.shift()).cumsum()):
        runs.append({"state": int(block.iloc[0]), "start": block.index[0], "end": block.index[-1], "duration": len(block)})
    runs_df = pd.DataFrame(runs)
    rows = []
    for state_value, label in [(0, "normal"), (1, "crash")]:
        subset = runs_df[runs_df["state"] == state_value] if len(runs_df) else pd.DataFrame()
        rows.append({
            "section": "state_summary",
            "state": label,
            "count": len(subset),
            "mean_duration": subset["duration"].mean() if len(subset) else np.nan,
            "median_duration": subset["duration"].median() if len(subset) else np.nan,
            "max_duration": subset["duration"].max() if len(subset) else np.nan,
            "share": (state == state_value).mean() if len(state) else np.nan,
        })
    transitions = pd.crosstab(state.shift().dropna().astype(int), state.dropna().astype(int), normalize="index")
    for from_state in [0, 1]:
        for to_state in [0, 1]:
            rows.append({
                "section": "transition",
                "from_state": from_state,
                "to_state": to_state,
                "transition_probability": transitions.loc[from_state, to_state] if from_state in transitions.index and to_state in transitions.columns else np.nan,
            })
    return pd.DataFrame(rows)


def build_entropy_table(history: pd.DataFrame) -> pd.DataFrame:
    target = (history["ret_minus"].shift(-1) > history["ret_plus"].shift(-1)).astype(float)
    valid_target = target.dropna()
    base_probability = valid_target.mean() if len(valid_target) else np.nan
    base_entropy = binary_entropy(base_probability) if len(valid_target) else np.nan
    rows = []
    conditional_entropy = 0.0
    for regime_value in [0, 1]:
        subset = target[history["regime"] == regime_value].dropna()
        weight = len(subset) / len(valid_target) if len(valid_target) else np.nan
        probability = subset.mean() if len(subset) else np.nan
        entropy = binary_entropy(probability) if len(subset) else np.nan
        if len(subset) and np.isfinite(weight) and np.isfinite(entropy):
            conditional_entropy += weight * entropy
        rows.append({"section": "conditional", "regime": regime_value, "obs": len(subset), "prob_minus_outperforms_next_day": probability, "entropy": entropy})
    summary = {
        "section": "summary",
        "regime": "all",
        "obs": len(valid_target),
        "prob_minus_outperforms_next_day": base_probability,
        "entropy": base_entropy,
        "conditional_entropy": conditional_entropy if len(valid_target) else np.nan,
        "information_gain": (base_entropy - conditional_entropy) if len(valid_target) else np.nan,
    }
    return pd.concat([pd.DataFrame([summary]), pd.DataFrame(rows)], ignore_index=True)


def build_attribution_table(history: pd.DataFrame) -> pd.DataFrame:
    exposure_minus = history["position_minus"].mean() if len(history) else np.nan
    plus_contrib = history["position_plus"] * history["ret_plus"]
    minus_contrib = history["position_minus"] * history["ret_minus"]
    static_exposure = (1.0 - exposure_minus) * history["ret_plus"] + exposure_minus * history["ret_minus"]
    switch_alpha = history["strategy_return"] - static_exposure
    rows = [
        {"component": "strategy_total_return", "value": cumulative_return(history["strategy_return"])},
        {"component": "buy_hold_plus_total_return", "value": cumulative_return(history["buy_hold_return"])},
        {"component": "minus_exposure_share", "value": exposure_minus},
        {"component": "plus_leg_sum", "value": plus_contrib.sum()},
        {"component": "minus_leg_sum", "value": minus_contrib.sum()},
        {"component": "static_same_exposure_return", "value": cumulative_return(static_exposure)},
        {"component": "switch_alpha_sum", "value": switch_alpha.sum()},
    ]
    return pd.DataFrame(rows)


def build_event_table(history: pd.DataFrame) -> pd.DataFrame:
    events = {
        "2018_q4": ("2018-10-01", "2018-12-31"),
        "covid_2020": ("2020-02-19", "2020-04-30"),
        "bear_2022": ("2022-01-03", "2022-10-14"),
        "banking_2023": ("2023-03-01", "2023-04-30"),
    }
    rows = []
    for name, (start, end) in events.items():
        mask = (history.index >= pd.Timestamp(start)) & (history.index <= pd.Timestamp(end))
        window = history.loc[mask]
        if len(window) == 0:
            continue
        rows.append({
            "event": name,
            "start": pd.Timestamp(start),
            "end": pd.Timestamp(end),
            "obs": len(window),
            "regime_exposure": window["regime"].mean(),
            "entries": int(window["entry_signal"].sum()),
            "exits": int(window["exit_signal"].sum()),
            "strategy_cum_return": cumulative_return(window["strategy_return"]),
            "buy_hold_cum_return": cumulative_return(window["buy_hold_return"]),
            "minus_cum_return": cumulative_return(window["ret_minus"]),
            "strategy_maxdd": max_drawdown_from_returns(window["strategy_return"]),
            "buy_hold_maxdd": max_drawdown_from_returns(window["buy_hold_return"]),
        })
    return pd.DataFrame(rows)


def build_pair_diagnostics_exports(history: pd.DataFrame, diag: pd.DataFrame, config: Any) -> Dict[str, pd.DataFrame]:
    return {
        "stationarity": build_stationarity_table(history, diag),
        "cointegration": build_cointegration_table(history),
        "leadlag": build_leadlag_table(history, diag, config),
        "regime_buckets": build_regime_bucket_table(history, diag),
        "forward_returns": build_forward_return_table(history, config),
        "forward_drawdown": build_forward_drawdown_table(history, config),
        "persistence": build_persistence_table(history),
        "entropy": build_entropy_table(history),
        "attribution": build_attribution_table(history),
        "events": build_event_table(history),
    }


def apply_cost_model(history: pd.DataFrame, pair_name: str, config: Any) -> Tuple[pd.DataFrame, pd.DataFrame]:
    costed = history.copy()
    costed["base_transaction_cost"] = costed["turnover"] * (config.cost_base_bps + config.slippage_bps) / 10000.0
    costed["stress_transaction_cost"] = costed["turnover"] * (config.cost_stress_bps + config.stress_slippage_bps) / 10000.0
    costed["base_carry_cost"] = (config.financing_annual_bps / 10000.0 / 252.0) + costed["position_minus"] * (config.borrow_annual_bps / 10000.0 / 252.0)
    costed["stress_carry_cost"] = (config.stress_financing_annual_bps / 10000.0 / 252.0) + costed["position_minus"] * (config.stress_borrow_annual_bps / 10000.0 / 252.0)
    costed["base_total_cost"] = costed["base_transaction_cost"] + costed["base_carry_cost"]
    costed["stress_total_cost"] = costed["stress_transaction_cost"] + costed["stress_carry_cost"]
    costed["base_net_return"] = costed["gross_return"] - costed["base_total_cost"]
    costed["stress_net_return"] = costed["gross_return"] - costed["stress_total_cost"]
    costed["base_net_equity"] = (1 + costed["base_net_return"]).cumprod()
    costed["stress_net_equity"] = (1 + costed["stress_net_return"]).cumprod()
    rows = []
    scenario_cost_col = {"gross": None, "base_net": "base_total_cost", "stress_net": "stress_total_cost"}
    for scenario, series in [("gross", costed["gross_return"]), ("base_net", costed["base_net_return"]), ("stress_net", costed["stress_net_return"])]:
        row = compute_stats(series, f"JPP {scenario.upper()} {pair_name}")
        cost_col = scenario_cost_col[scenario]
        row.update({"scenario": scenario, "avg_turnover": costed["turnover"].mean(), "avg_cost_bps": costed[cost_col].mean() * 10000.0 if cost_col is not None else 0.0})
        rows.append(row)
    return costed, pd.DataFrame(rows)

def build_benchmark_exports(history: pd.DataFrame, pair_name: str, config: Any) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(config.random_seed + sum(ord(ch) for ch in pair_name))
    bench = pd.DataFrame(index=history.index)
    bench["ret_buy_hold_minus"] = history["ret_minus"]
    bench["ret_mix_50_50"] = 0.5 * history["ret_plus"] + 0.5 * history["ret_minus"]
    bench["ret_mix_60_40"] = 0.6 * history["ret_plus"] + 0.4 * history["ret_minus"]

    vol_plus = history["ret_plus"].rolling(config.benchmark_vol_window).std().shift(1).replace(0, np.nan)
    vol_minus = history["ret_minus"].rolling(config.benchmark_vol_window).std().shift(1).replace(0, np.nan)
    inv_plus = 1.0 / vol_plus
    inv_minus = 1.0 / vol_minus
    weight_plus = (inv_plus / (inv_plus + inv_minus)).fillna(0.5).clip(0.0, 1.0)
    bench["risk_parity_w_plus"] = weight_plus
    bench["ret_risk_parity"] = weight_plus * history["ret_plus"] + (1.0 - weight_plus) * history["ret_minus"]

    sma200 = history["price_plus"].rolling(200).mean()
    sma_regime = (history["price_plus"] <= sma200).fillna(False)
    bench["ret_sma_200_switch"] = returns_from_regime(history, sma_regime)

    trailing_plus = history["price_plus"].pct_change(config.benchmark_momentum_window).shift(1)
    trailing_minus = history["price_minus"].pct_change(config.benchmark_momentum_window).shift(1)
    momentum_regime = (trailing_minus > trailing_plus).fillna(False)
    bench["ret_dual_momentum"] = returns_from_regime(history, momentum_regime)

    vol_target_base = bench["ret_mix_60_40"]
    realized_vol = vol_target_base.rolling(21).std().shift(1) * np.sqrt(252)
    leverage = (config.target_vol / realized_vol).clip(lower=0.0, upper=2.0).fillna(1.0)
    bench["ret_vol_target"] = leverage * vol_target_base

    exposure_minus = history["position_minus"].mean() if len(history) else 0.0
    bench["ret_same_exposure_minus"] = (1.0 - exposure_minus) * history["ret_plus"] + exposure_minus * history["ret_minus"]
    random_regime = pd.Series(rng.random(len(history)) < exposure_minus, index=history.index)
    bench["ret_random_switch"] = returns_from_regime(history, random_regime)

    return_columns = [col for col in bench.columns if col.startswith("ret_")]
    for col in return_columns:
        bench[col.replace("ret_", "eq_")] = (1 + bench[col]).cumprod()

    labels = {
        "ret_buy_hold_minus": f"B&H Safe Haven {pair_name}",
        "ret_mix_50_50": f"Bench 50/50 {pair_name}",
        "ret_mix_60_40": f"Bench 60/40 {pair_name}",
        "ret_risk_parity": f"Bench Risk Parity {pair_name}",
        "ret_sma_200_switch": f"Bench SMA200 {pair_name}",
        "ret_dual_momentum": f"Bench Dual Momentum {pair_name}",
        "ret_vol_target": f"Bench Vol Target {pair_name}",
        "ret_same_exposure_minus": f"Bench Same Exposure {pair_name}",
        "ret_random_switch": f"Bench Random Switch {pair_name}",
    }
    rows = []
    for col, label in labels.items():
        row = compute_stats(bench[col], label)
        row["benchmark"] = col.replace("ret_", "")
        rows.append(row)
    return bench, pd.DataFrame(rows)


def moving_block_bootstrap_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=int)
    block = max(1, min(block_size, n))
    out = []
    while len(out) < n:
        start = int(rng.integers(0, max(1, n - block + 1)))
        out.extend(range(start, min(start + block, n)))
    return np.array(out[:n], dtype=int)


def stationary_bootstrap_indices(n: int, restart_prob: float, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=int)
    idx = np.empty(n, dtype=int)
    idx[0] = int(rng.integers(0, n))
    p = float(np.clip(restart_prob, 1e-6, 1.0))
    for i in range(1, n):
        if rng.random() < p:
            idx[i] = int(rng.integers(0, n))
        else:
            idx[i] = (idx[i - 1] + 1) % n
    return idx


def bootstrap_summary_table(series_map: Dict[str, pd.Series], method: str, config: Any, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed + seed)
    rows = []
    for label, series in series_map.items():
        clean = pd.Series(series).dropna().to_numpy(dtype=float)
        actual = compute_stats(pd.Series(clean), label) if len(clean) else {"Sharpe": np.nan, "CAGR": np.nan, "MaxDD": np.nan}
        sharpe_dist, cagr_dist, maxdd_dist = [], [], []
        if len(clean) >= 30:
            for _ in range(config.bootstrap_iterations):
                if method == "moving_block":
                    sample_idx = moving_block_bootstrap_indices(len(clean), config.bootstrap_block_size, rng)
                else:
                    sample_idx = stationary_bootstrap_indices(len(clean), config.stationary_bootstrap_p, rng)
                stats = compute_stats(pd.Series(clean[sample_idx]), label)
                sharpe_dist.append(stats.get("Sharpe", np.nan))
                cagr_dist.append(stats.get("CAGR", np.nan))
                maxdd_dist.append(stats.get("MaxDD", np.nan))
        rows.append({
            "series": label,
            "method": method,
            "actual_sharpe": actual.get("Sharpe", np.nan),
            "actual_cagr": actual.get("CAGR", np.nan),
            "actual_maxdd": actual.get("MaxDD", np.nan),
            "bootstrap_mean_sharpe": np.nanmean(sharpe_dist) if sharpe_dist else np.nan,
            "bootstrap_p05_sharpe": np.nanpercentile(sharpe_dist, 5) if sharpe_dist else np.nan,
            "bootstrap_p50_sharpe": np.nanpercentile(sharpe_dist, 50) if sharpe_dist else np.nan,
            "bootstrap_p95_sharpe": np.nanpercentile(sharpe_dist, 95) if sharpe_dist else np.nan,
            "bootstrap_mean_cagr": np.nanmean(cagr_dist) if cagr_dist else np.nan,
            "bootstrap_mean_maxdd": np.nanmean(maxdd_dist) if maxdd_dist else np.nan,
        })
    return pd.DataFrame(rows)


def true_run_lengths(regime: pd.Series) -> List[int]:
    reg = pd.Series(regime).fillna(False).astype(bool)
    runs = []
    for _, block in reg.groupby(reg.ne(reg.shift()).cumsum()):
        if bool(block.iloc[0]):
            runs.append(len(block))
    return runs


def random_regime_same_entries(index: pd.Index, target_entries: int, target_exposure: float,
                               durations: List[int], rng: np.random.Generator) -> pd.Series:
    n = len(index)
    regime = np.zeros(n, dtype=bool)
    if n == 0 or target_entries <= 0:
        return pd.Series(regime, index=index)
    target_days = max(target_entries, int(round(target_exposure * n)))
    duration_pool = durations or [max(1, target_days // max(target_entries, 1))]
    sampled = np.array(rng.choice(duration_pool, size=target_entries, replace=True), dtype=int)
    sampled = np.maximum(1, sampled)
    sampled = np.maximum(1, np.round(sampled * (target_days / max(sampled.sum(), 1))).astype(int))
    while sampled.sum() + (target_entries - 1) > n and sampled.max() > 1:
        sampled[np.argmax(sampled)] -= 1
    mandatory_gap = target_entries - 1
    extra_gap = max(0, n - sampled.sum() - mandatory_gap)
    cuts = np.sort(rng.integers(0, extra_gap + 1, size=target_entries)) if target_entries > 0 else np.array([], dtype=int)
    gap_parts = np.diff(np.concatenate(([0], cuts, [extra_gap])))
    start = int(gap_parts[0]) if len(gap_parts) else 0
    for i, duration in enumerate(sampled):
        end = min(start + int(duration), n)
        regime[start:end] = True
        if i < target_entries - 1:
            start = end + 1 + int(gap_parts[i + 1])
    return pd.Series(regime, index=index)


def build_pair_robustness_exports(history: pd.DataFrame, diag: pd.DataFrame, config: Any) -> Dict[str, pd.DataFrame]:
    series_map = {
        "strategy_gross": history["gross_return"],
        "strategy_base_net": history.get("base_net_return", history["gross_return"]),
        "strategy_stress_net": history.get("stress_net_return", history["gross_return"]),
        "buy_hold_plus": history["buy_hold_return"],
    }
    bootstrap_mb = bootstrap_summary_table(series_map, "moving_block", config, seed=11)
    bootstrap_sb = bootstrap_summary_table(series_map, "stationary", config, seed=29)

    regime = history["regime"].astype(bool)
    run_lengths = true_run_lengths(regime)
    target_entries = int(history["entry_signal"].sum())
    target_exposure = float(regime.mean()) if len(regime) else 0.0
    actual = compute_stats(history["gross_return"], "actual")

    signflip = pd.DataFrame([
        dict(row_type="actual", **actual),
        dict(row_type="signflip", **compute_stats(history["position_minus"] * history["ret_plus"] + history["position_plus"] * history["ret_minus"], "signflip")),
    ])

    def summarize_distribution(label: str, builder: Callable[[np.random.Generator], pd.Series], seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(config.random_seed + seed)
        rows = []
        for iteration in range(config.bootstrap_iterations):
            stats = compute_stats(builder(rng), label)
            stats["iteration"] = iteration
            rows.append(stats)
        df = pd.DataFrame(rows)
        summary = {
            "strat": f"summary_{label}",
            "iteration": "summary",
            "actual_sharpe": actual.get("Sharpe", np.nan),
            "placebo_mean_sharpe": df["Sharpe"].mean() if "Sharpe" in df else np.nan,
            "placebo_p95_sharpe": df["Sharpe"].quantile(0.95) if "Sharpe" in df else np.nan,
            "actual_cagr": actual.get("CAGR", np.nan),
            "placebo_mean_cagr": df["CAGR"].mean() if "CAGR" in df else np.nan,
        }
        return pd.concat([df, pd.DataFrame([summary])], ignore_index=True, sort=False)

    perm_regime = summarize_distribution("perm_regime", lambda rng: returns_from_regime(history, pd.Series(rng.permutation(regime.values), index=history.index)), seed=41)
    random_expo = summarize_distribution("random_expo", lambda rng: returns_from_regime(history, pd.Series(rng.random(len(history)) < target_exposure, index=history.index)), seed=53)
    random_entries = summarize_distribution("random_entries", lambda rng: returns_from_regime(history, random_regime_same_entries(history.index, target_entries, target_exposure, run_lengths, rng)), seed=67)

    return {
        "bootstrap_mb": bootstrap_mb,
        "bootstrap_sb": bootstrap_sb,
        "placebo_signflip": signflip,
        "placebo_perm_regime": perm_regime,
        "placebo_random_expo": random_expo,
        "placebo_random_entries": random_entries,
    }


def build_data_coverage_exports(prices: Dict[str, pd.Series], chains: Dict[str, Dict], config: Any) -> Dict[str, pd.DataFrame]:
    coverage_rows, options_rows = [], []
    for sym in sorted(prices):
        price = prices[sym]
        coverage_rows.append({
            "symbol": sym,
            "obs": len(price),
            "start_date": price.index.min(),
            "end_date": price.index.max(),
            "coverage_years": (price.index.max() - price.index.min()).days / 365.25 if len(price) else np.nan,
            "has_pre_2015": bool(len(price) and price.index.min() <= pd.Timestamp("2014-12-31")),
            "has_pre_2008": bool(len(price) and price.index.min() <= pd.Timestamp("2007-12-31")),
            "norm_window": config.norm_window,
        })
        chain = chains.get(sym, {})
        snapshot_rows = sum(len(calls) + len(puts) for calls, puts in chain.values()) if chain else 0
        expiries = sorted(chain.keys()) if chain else []
        options_rows.append({
            "symbol": sym,
            "snapshot_expiries": len(chain),
            "snapshot_rows": snapshot_rows,
            "earliest_expiry": expiries[0] if expiries else np.nan,
            "latest_expiry": expiries[-1] if expiries else np.nan,
            "historical_options_available": False,
            "status": "snapshot_only",
            "gap_note": "No historical option time series in current cache/export.",
        })
    return {"data_coverage": pd.DataFrame(coverage_rows), "options_history_status": pd.DataFrame(options_rows)}


def run_parameter_grid(prices: Dict[str, pd.Series], profiles: Dict[str, Dict[str, Any]], pairs: List[Tuple[str, str]],
                       config: Any, run_pair_strategy_fn: Callable[..., Dict], apply_cost_model_fn: Callable[..., Tuple[pd.DataFrame, pd.DataFrame]]) -> Dict[str, pd.DataFrame]:
    smooth_windows = tuple(sorted({max(11, config.smooth_window - 10), config.smooth_window, config.smooth_window + 10}))
    norm_windows = tuple(sorted({126, config.norm_window}))
    confirm_windows = tuple(sorted({2, config.min_confirm_window, 5}))
    exit_modes = ("acceleration", "h2_recross")
    rows = []
    for smooth_window, norm_window, confirm_window, exit_mode in product(smooth_windows, norm_windows, confirm_windows, exit_modes):
        cfg = replace(config, smooth_window=smooth_window, norm_window=norm_window, min_confirm_window=confirm_window, exit_mode=exit_mode)
        for sym_plus, sym_minus in pairs:
            if sym_plus not in prices or sym_minus not in prices:
                continue
            pair_name = f"{sym_plus}/{sym_minus}"
            role, hypothesis = classify_pair_role(sym_plus, sym_minus, profiles)
            res = run_pair_strategy_fn(prices[sym_plus], prices[sym_minus], config=cfg)
            costed, _ = apply_cost_model_fn(res["history"], pair_name, cfg)
            gross_stats = compute_stats(costed["gross_return"], pair_name)
            base_stats = compute_stats(costed["base_net_return"], pair_name)
            rows.append({
                "pair": pair_name,
                "pair_role": role,
                "pair_hypothesis": hypothesis,
                "smooth_window": smooth_window,
                "norm_window": norm_window,
                "min_confirm_window": confirm_window,
                "exit_mode": exit_mode,
                "gross_sharpe": gross_stats.get("Sharpe", np.nan),
                "gross_cagr": gross_stats.get("CAGR", np.nan),
                "base_net_sharpe": base_stats.get("Sharpe", np.nan),
                "base_net_cagr": base_stats.get("CAGR", np.nan),
                "crash_exposure": float(res["regime"].mean()) if len(res["regime"]) else np.nan,
                "entries": int((res["history"]["entry_signal"] == 1).sum()),
            })
    grid_runs = pd.DataFrame(rows)
    if grid_runs.empty:
        empty = pd.DataFrame({"info": ["No parameter grid results available"]})
        return {"grid_runs": empty, "grid_summary": empty, "grid_best": empty, "grid_sensitivity": empty}
    group_cols = ["smooth_window", "norm_window", "min_confirm_window", "exit_mode"]
    grid_summary = grid_runs.groupby(group_cols, dropna=False).agg(
        mean_gross_sharpe=("gross_sharpe", "mean"),
        mean_base_net_sharpe=("base_net_sharpe", "mean"),
        mean_crash_exposure=("crash_exposure", "mean"),
        mean_entries=("entries", "mean"),
    ).reset_index()
    grid_best = grid_runs.sort_values(["pair", "base_net_sharpe"], ascending=[True, False]).groupby("pair", as_index=False).head(1)
    sensitivity_rows = []
    for param in ["smooth_window", "norm_window", "min_confirm_window", "exit_mode"]:
        for value, chunk in grid_runs.groupby(param):
            sensitivity_rows.append({
                "parameter": param,
                "value": value,
                "mean_gross_sharpe": chunk["gross_sharpe"].mean(),
                "mean_base_net_sharpe": chunk["base_net_sharpe"].mean(),
                "mean_entries": chunk["entries"].mean(),
                "mean_crash_exposure": chunk["crash_exposure"].mean(),
            })
    return {
        "grid_runs": grid_runs,
        "grid_summary": grid_summary,
        "grid_best": grid_best,
        "grid_sensitivity": pd.DataFrame(sensitivity_rows),
    }
