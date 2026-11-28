from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    HAS_LGBM = True
except (ImportError, OSError):
    HAS_LGBM = False
    from sklearn.ensemble import HistGradientBoostingRegressor


def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent):
        if (candidate / "data").exists():
            return candidate
    return here


BASE_DIR = find_project_root()
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
OUT_DIR = BASE_DIR / "data" / "output"

BASELINE_V1_BUDGET = 84848.39
BASELINE_V1_PROFIT = 81107.32


def read_csv_auto(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(path, sep=sep)


def load_monthly_2025(campaign_months: list[str]) -> pd.DataFrame:
    agg_path = PROC_DIR / "monthly_user_cat_agg.parquet"
    if agg_path.exists():
        df = pd.read_parquet(agg_path)
        month_col = next((c for c in ("year_month", "month") if c in df.columns), None)
        spend_col = next((c for c in ("spend_rub", "amount_rub", "spend") if c in df.columns), None)
        if month_col and spend_col:
            out = df[["user_id", "category_id", month_col, spend_col]].copy()
            out.columns = ["user_id", "category_id", "month", "spend_2025"]
            out["month"] = out["month"].astype(str)
            out = out[out["month"].isin(campaign_months)].copy()
            out["user_id"] = out["user_id"].astype(int)
            out["category_id"] = out["category_id"].astype(int)
            out["spend_2025"] = pd.to_numeric(out["spend_2025"], errors="coerce").fillna(0.0)
            return out.groupby(["user_id", "category_id", "month"], as_index=False)["spend_2025"].sum()

    tx_path = PROC_DIR / "transactions_purchases.parquet"
    if not tx_path.exists():
        tx_path = PROC_DIR / "transactions_clean.parquet"
    tx = pd.read_parquet(tx_path, columns=["user_id", "category_id", "year_month", "amount_rub"])
    tx["month"] = tx["year_month"].astype(str)
    tx = tx[(tx["month"].isin(campaign_months)) & (tx["amount_rub"] > 0)].copy()
    tx["user_id"] = tx["user_id"].astype(int)
    tx["category_id"] = tx["category_id"].astype(int)
    return (
        tx.groupby(["user_id", "category_id", "month"], as_index=False)["amount_rub"]
        .sum()
        .rename(columns={"amount_rub": "spend_2025"})
    )


def fit_ml_uplift(
    segments_df: pd.DataFrame,
    s0_df: pd.DataFrame,
    offers_df: pd.DataFrame,
    categories_df: pd.DataFrame,
    rules: dict,
) -> tuple[pd.DataFrame, str]:
    start_m, end_m = rules["months"]["campaigns"]
    campaign_months = [m.strftime("%Y-%m") for m in pd.period_range(start_m, end_m, freq="M")]
    rate_grid = sorted(int(r) for r in rules["rate_grid_pct"])

    monthly_2025 = load_monthly_2025(campaign_months)
    elig_cats = categories_df[categories_df["eligible"] == 1].copy()
    elig_ids = set(elig_cats["category_id"])

    base_pairs = s0_df[(s0_df["category_id"].isin(elig_ids)) & (s0_df["s0"] > 0)][
        ["user_id", "category_id", "s0"]
    ].copy()
    base_pairs = base_pairs.merge(segments_df[["user_id", "segment_id"]], on="user_id", how="inner")

    panel = base_pairs.merge(pd.DataFrame({"month": campaign_months}), how="cross")
    panel = panel.merge(monthly_2025, on=["user_id", "category_id", "month"], how="left")
    panel["spend_2025"] = panel["spend_2025"].fillna(0.0)

    off = offers_df[["user_id", "month", "category_id", "rate_pct"]].copy()
    off["user_id"] = off["user_id"].astype(int)
    off["category_id"] = off["category_id"].astype(int)
    off["month"] = off["month"].astype(str)
    off["rate_pct"] = off["rate_pct"].astype(int)
    off = off.groupby(["user_id", "category_id", "month"], as_index=False)["rate_pct"].max()

    panel = panel.merge(off, on=["user_id", "category_id", "month"], how="left")
    panel["rate_pct"] = panel["rate_pct"].fillna(0).astype(int)
    panel = panel.merge(elig_cats[["category_id", "m_c", "r_max_pct"]], on="category_id", how="left")

    panel["month_num"] = panel["month"].str.slice(5, 7).astype(int)
    panel["log_s0"] = np.log1p(panel["s0"])
    panel["target_ratio"] = (panel["spend_2025"] / panel["s0"]).clip(0.0, 10.0)

    features = ["segment_id", "category_id", "rate_pct", "log_s0", "m_c", "month_num"]
    cat_features = ["segment_id", "category_id"]
    monotone = [0, 0, 1, 0, 0, 0]

    X = panel[features].copy()
    y = panel["target_ratio"].values

    if HAS_LGBM:
        model_name = "LightGBM"
        for c in cat_features:
            X[c] = X[c].astype("category")
        model = lgb.LGBMRegressor(
            n_estimators=180,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            monotone_constraints=monotone,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X, y)
    else:
        model_name = "HistGradientBoosting (sklearn)"
        model = HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            categorical_features=[0, 1],
            monotonic_cst=monotone,
            random_state=42,
        )
        model.fit(X, y)

    pair_stats = (
        base_pairs.groupby(["segment_id", "category_id"], as_index=False)["s0"]
        .agg(total_s0="sum", median_s0="median")
        .merge(elig_cats[["category_id", "name", "m_c", "r_max_pct"]], on="category_id", how="inner")
    )

    grid_rows = []
    for r in [0] + rate_grid:
        df_r = pair_stats.copy()
        df_r["rate_pct"] = r
        df_r["log_s0"] = np.log1p(df_r["median_s0"])
        df_r["month_num"] = 5
        grid_rows.append(df_r)

    pred_df = pd.concat(grid_rows, ignore_index=True)
    X_pred = pred_df[features].copy()
    if HAS_LGBM:
        for c in cat_features:
            X_pred[c] = X_pred[c].astype("category")

    pred_df["pred_ratio"] = np.clip(model.predict(X_pred), 1e-6, None)

    base_0 = (
        pred_df[pred_df["rate_pct"] == 0][["segment_id", "category_id", "pred_ratio"]]
        .rename(columns={"pred_ratio": "ratio_0"})
    )
    uplift_df = pred_df[pred_df["rate_pct"] > 0].merge(base_0, on=["segment_id", "category_id"], how="left")
    uplift_df["uplift"] = np.clip((uplift_df["pred_ratio"] / uplift_df["ratio_0"]) - 1.0, 0.0, 4.0)
    return uplift_df, model_name


def optimize_mckp_v2(
    uplift_df: pd.DataFrame,
    segments_df: pd.DataFrame,
    rules: dict,
    budget_limit: float,
) -> pd.DataFrame:
    horizon = float(rules.get("evaluation_horizon_months", 3))
    max_cats = int(rules.get("max_categories_per_client_month", 3))
    lam = float(rules.get("lambda_client_value_weight", 0.3))
    seg_names = segments_df.drop_duplicates("segment_id").set_index("segment_id")["segment_name"].to_dict()

    df = uplift_df.copy()
    df = df[df["rate_pct"] <= df["r_max_pct"]].copy()

    # Бизнес-правки Аналитика: исключаем спящих (0) и низкую маржу в сегменте 4
    df = df[df["segment_id"] != 0].copy()
    df = df[~((df["segment_id"] == 4) & (df["m_c"] < 0.025))].copy()

    df["spend_3m"] = df["total_s0"] * horizon
    df["r_frac"] = df["rate_pct"] / 100.0
    df["budget_cost"] = df["spend_3m"] * df["r_frac"]
    df["expected_profit"] = df["spend_3m"] * (df["uplift"] * df["m_c"] - df["r_frac"] * (1.0 + df["uplift"]))
    df["client_cashback"] = df["spend_3m"] * (1.0 + df["uplift"]) * df["r_frac"]
    df["score"] = df["expected_profit"] + lam * df["client_cashback"]
    df["segment"] = df["segment_id"].map(seg_names).fillna("Сегмент " + df["segment_id"].astype(str))
    df["category"] = df["name"]

    df = df[(df["expected_profit"] > 0) & (df["budget_cost"] > 0)].copy()

    pair_chains: dict[tuple[int, int], list[dict]] = {}
    for (seg_id, cat_id), grp in df.groupby(["segment_id", "category_id"]):
        grp = grp.sort_values("budget_cost")
        chain = []
        best_score = -1.0
        for _, r in grp.iterrows():
            if r["score"] > best_score:
                chain.append(r.to_dict())
                best_score = r["score"]
        if chain:
            pair_chains[(int(seg_id), int(cat_id))] = chain

    start_cands = []
    for key, chain in pair_chains.items():
        item = dict(chain[0])
        item["eff"] = item["score"] / item["budget_cost"]
        start_cands.append(item)

    start_cands.sort(key=lambda x: x["eff"], reverse=True)
    chosen: dict[tuple[int, int], int] = {}
    cats_per_seg: dict[int, int] = {}
    used_budget = 0.0

    for item in start_cands:
        seg_id = int(item["segment_id"])
        cat_id = int(item["category_id"])
        if cats_per_seg.get(seg_id, 0) >= max_cats:
            continue
        if used_budget + item["budget_cost"] > budget_limit:
            continue
        chosen[(seg_id, cat_id)] = 0
        cats_per_seg[seg_id] = cats_per_seg.get(seg_id, 0) + 1
        used_budget += item["budget_cost"]

    while True:
        best_upgrade = None
        best_marginal = 0.0

        for key, idx in chosen.items():
            chain = pair_chains[key]
            if idx + 1 >= len(chain):
                continue
            cur = chain[idx]
            nxt = chain[idx + 1]
            d_budget = nxt["budget_cost"] - cur["budget_cost"]
            d_score = nxt["score"] - cur["score"]
            if d_budget <= 0 or d_score <= 0:
                continue
            if used_budget + d_budget > budget_limit:
                continue
            marginal = d_score / d_budget
            if marginal > best_marginal:
                best_marginal = marginal
                best_upgrade = (key, idx + 1, d_budget)

        if best_upgrade is None:
            break
        key, nxt_idx, d_budget = best_upgrade
        chosen[key] = nxt_idx
        used_budget += d_budget

    rows = [pair_chains[key][idx] for key, idx in chosen.items()]
    res = pd.DataFrame(rows)
    res["budget_cost"] = res["budget_cost"].round(2)
    res["expected_profit"] = res["expected_profit"].round(2)
    res = res.sort_values(["segment_id", "expected_profit"], ascending=[True, False]).reset_index(drop=True)
    return res[["segment_id", "segment", "category_id", "category", "rate_pct", "budget_cost", "expected_profit"]]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rules = json.loads((RAW_DIR / "offer_rules.json").read_text(encoding="utf-8"))
    budget_summary = json.loads((PROC_DIR / "budget_summary.json").read_text(encoding="utf-8"))
    safe_budget = float(budget_summary.get("clean_budget_rub", budget_summary["official_budget_rub"]))

    categories_df = read_csv_auto(RAW_DIR / "categories.csv")
    categories_df["category_id"] = categories_df["category_id"].astype(int)
    categories_df["eligible"] = categories_df["eligible"].astype(int)
    categories_df["r_max_pct"] = pd.to_numeric(categories_df["r_max_pct"], errors="coerce").fillna(0).astype(int)
    categories_df["m_c"] = pd.to_numeric(categories_df["m_c"], errors="coerce").fillna(0.0)
    categories_df["name"] = categories_df["name"].astype(str).str.strip()

    offers_df = read_csv_auto(RAW_DIR / "offers_log.csv")
    s0_df = pd.read_parquet(PROC_DIR / "s0_official.parquet")
    if "s0_monthly" in s0_df.columns and "s0" not in s0_df.columns:
        s0_df = s0_df.rename(columns={"s0_monthly": "s0"})
    s0_df["user_id"] = s0_df["user_id"].astype(int)
    s0_df["category_id"] = s0_df["category_id"].astype(int)

    seg_raw = read_csv_auto(OUT_DIR / "segments.csv")
    name_col = next((c for c in ("segment_name", "segment") if c in seg_raw.columns), None)
    segments_df = seg_raw[["user_id", "segment_id"]].copy()
    segments_df["user_id"] = segments_df["user_id"].astype(int)
    segments_df["segment_id"] = segments_df["segment_id"].astype(int)
    segments_df["segment_name"] = (
        seg_raw[name_col].astype(str).str.strip()
        if name_col
        else "Сегмент " + segments_df["segment_id"].astype(str)
    )
    segments_df = segments_df.drop_duplicates("user_id").reset_index(drop=True)

    print("=== Обучение ML-модели отклика 2025 ===")
    uplift_df, model_name = fit_ml_uplift(segments_df, s0_df, offers_df, categories_df, rules)
    print(f"Модель: {model_name} | Оценено вариантов: {len(uplift_df)}")

    print("\n=== Оптимизация v2 (MCKP + бизнес-правки Аналитика) ===")
    dash_v2 = optimize_mckp_v2(uplift_df, segments_df, rules, safe_budget)

    dash_path = OUT_DIR / "dashboard_data.csv"
    dash_v2.to_csv(dash_path, index=False, encoding="utf-8")

    sub_df = (
        segments_df[["user_id", "segment_id"]]
        .merge(dash_v2[["segment_id", "category_id", "rate_pct"]], on="segment_id", how="inner")
        [["user_id", "category_id", "rate_pct"]]
        .sort_values(["user_id", "category_id"])
        .reset_index(drop=True)
    )
    sub_path = OUT_DIR / "submission.csv"
    sub_df.to_csv(sub_path, sep=";", index=False)

    b_v2 = float(dash_v2["budget_cost"].sum())
    p_v2 = float(dash_v2["expected_profit"].sum())
    roi_v2 = (p_v2 / b_v2 * 100.0) if b_v2 > 0 else 0.0

    metrics_cmp = pd.DataFrame([
        {
            "version": "Baseline v1",
            "budget_cost": BASELINE_V1_BUDGET,
            "expected_profit": BASELINE_V1_PROFIT,
            "roi_pct": round(BASELINE_V1_PROFIT / BASELINE_V1_BUDGET * 100.0, 2),
        },
        {
            "version": f"ML v2 ({model_name})",
            "budget_cost": round(b_v2, 2),
            "expected_profit": round(p_v2, 2),
            "roi_pct": round(roi_v2, 2),
        },
    ])
    metrics_cmp.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    print(f"\n[OK] Сохранено: {dash_path} ({len(dash_v2)} строк)")
    print(f"[OK] Сохранено: {sub_path} ({len(sub_df):,} строк, sep=';')")
    print(f"[OK] Сохранено: {OUT_DIR / 'model_comparison.csv'}")
    print("\n=== (Baseline v1 -> ML v2) ===")
    print(metrics_cmp.to_string(index=False))
    print(f"Прирост прибыли: +{p_v2 - BASELINE_V1_PROFIT:,.2f} ₽ (+{(p_v2 / BASELINE_V1_PROFIT - 1) * 100:.1f}%)\n")
    print(dash_v2.to_string(index=False))


if __name__ == "__main__":
    main()
