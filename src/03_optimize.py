from __future__ import annotations

import argparse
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
CLEAN_DIR = BASE_DIR / "data" / "clean"
PROC_DIR = BASE_DIR / "data" / "processed"
OUT_DIR = BASE_DIR / "data" / "output"

BASELINE_V1_BUDGET = 84848.39
BASELINE_V1_PROFIT = 81107.32


def read_csv_auto(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(path, sep=sep)


def first_existing(paths: list[Path], label: str) -> Path:
    for p in paths:
        if p.exists() and p.stat().st_size > 0:
            return p
    checked = "\n  - ".join(str(p) for p in paths)
    raise FileNotFoundError(f"Не найден непустой файл ({label}). Проверены пути:\n  - {checked}")


def load_offers_log() -> pd.DataFrame:
    """Загружает очищенный offers_log (parquet) или сырой offers_log.csv."""
    path = first_existing(
        [
            CLEAN_DIR / "offers_log.parquet",
            PROC_DIR / "offers_clean.parquet",
            RAW_DIR / "offers_log.csv",
        ],
        "offers_log",
    )
    df = pd.read_parquet(path) if path.suffix == ".parquet" else read_csv_auto(path)
    if "month" not in df.columns:
        for alt in ("ym", "year_month"):
            if alt in df.columns:
                df = df.rename(columns={alt: "month"})
                break
    df = df[["user_id", "month", "category_id", "rate_pct"]].dropna().copy()
    df["user_id"] = df["user_id"].astype(int)
    df["category_id"] = df["category_id"].astype(int)
    df["month"] = df["month"].astype(str).str.slice(0, 7)
    df["rate_pct"] = pd.to_numeric(df["rate_pct"], errors="coerce").fillna(0).astype(int)
    return df


def load_monthly_2025(campaign_months: list[str]) -> pd.DataFrame:
    """Загружает помесячные траты 2025 года из готовой витрины или очищенных транзакций."""
    agg_path = PROC_DIR / "monthly_user_cat_agg.parquet"
    if agg_path.exists() and agg_path.stat().st_size > 0:
        df = pd.read_parquet(agg_path)
        month_col = next((c for c in ("ym", "year_month", "month") if c in df.columns), None)
        spend_col = next((c for c in ("spend_rub", "amount_rub", "spend") if c in df.columns), None)
        if month_col and spend_col:
            out = df[["user_id", "category_id", month_col, spend_col]].copy()
            out.columns = ["user_id", "category_id", "month", "spend_2025"]
            out["month"] = out["month"].astype(str).str.slice(0, 7)
            out = out[out["month"].isin(campaign_months)].copy()
            out["user_id"] = out["user_id"].astype(int)
            out["category_id"] = out["category_id"].astype(int)
            out["spend_2025"] = pd.to_numeric(out["spend_2025"], errors="coerce").fillna(0.0)
            return out.groupby(["user_id", "category_id", "month"], as_index=False)["spend_2025"].sum()

    tx_path = first_existing(
        [
            CLEAN_DIR / "transactions.parquet",
            PROC_DIR / "transactions_purchases.parquet",
            PROC_DIR / "transactions_clean.parquet",
        ],
        "очищенные транзакции",
    )
    import pyarrow.parquet as pq

    avail = pq.read_schema(tx_path).names
    time_col = "year_month" if "year_month" in avail else "ts"
    tx = pd.read_parquet(tx_path, columns=["user_id", "category_id", time_col, "amount_rub"])
    if time_col == "ts":
        tx["month"] = pd.to_datetime(tx["ts"], errors="coerce").dt.strftime("%Y-%m")
    else:
        tx["month"] = tx[time_col].astype(str).str.slice(0, 7)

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

    off = offers_df.groupby(["user_id", "category_id", "month"], as_index=False)["rate_pct"].max()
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


def optimize_mckp_v3(
    uplift_df: pd.DataFrame,
    segments_df: pd.DataFrame,
    rules: dict,
    budget_limit: float,
    objective: str = "turnover",
    min_total_profit: float = -30000.0,
) -> pd.DataFrame:
    """
    Оптимизатор ставок по сегментам с фокусом на рост совершаемых покупок (delta_turnover)
    в рамках лимита бюджета и контролируемого порога прибыли (score > 0 и total_profit >= min_total_profit).

    Режимы objective:
      - 'turnover' (по умолчанию): максимизирует прирост покупок delta_turnover (₽).
      - 'profit': максимизирует чистую прибыль банка expected_profit (₽).
      - 'score': максимизирует официальный Score с учётом lambda = 0.3.
    """
    obj_col_map = {
        "turnover": "delta_turnover",
        "profit": "expected_profit",
        "score": "score",
    }
    if objective not in obj_col_map:
        raise ValueError(f"Неизвестный режим objective='{objective}'. Доступны: {list(obj_col_map)}")
    target_col = obj_col_map[objective]

    horizon = float(rules.get("evaluation_horizon_months", 3))
    max_cats = int(rules.get("max_categories_per_client_month", 3))
    lam = float(rules.get("lambda_client_value_weight", 0.3))
    seg_names = segments_df.drop_duplicates("segment_id").set_index("segment_id")["segment_name"].to_dict()

    df = uplift_df.copy()
    df = df[df["rate_pct"] <= df["r_max_pct"]].copy()

    # Бизнес-правила: не тратим бюджет на спящих (0) и низкую маржу в сегменте 4
    df = df[df["segment_id"] != 0].copy()
    df = df[~((df["segment_id"] == 4) & (df["m_c"] < 0.025))].copy()

    df["spend_3m"] = df["total_s0"] * horizon
    df["r_frac"] = df["rate_pct"] / 100.0
    df["budget_cost"] = df["spend_3m"] * df["r_frac"]
    df["delta_turnover"] = df["spend_3m"] * df["uplift"]
    df["client_cashback"] = df["spend_3m"] * (1.0 + df["uplift"]) * df["r_frac"]
    df["expected_profit"] = df["delta_turnover"] * df["m_c"] - df["client_cashback"]
    df["score"] = df["expected_profit"] + lam * df["client_cashback"]
    df["segment"] = df["segment_id"].map(seg_names).fillna("Сегмент " + df["segment_id"].astype(str))
    df["category"] = df["name"]

    # Золотая середина: отсекаем токсичные ставки (score <= 0), но оставляем максимум для роста покупок
    df = df[(df["delta_turnover"] > 0) & (df["score"] > 0) & (df["budget_cost"] > 0)].copy()

    # Для каждой пары (segment_id, category_id) строим Парето-цепочку по (budget_cost, target_col)
    pair_chains: dict[tuple[int, int], list[dict]] = {}
    for (seg_id, cat_id), grp in df.groupby(["segment_id", "category_id"]):
        grp = grp.sort_values("budget_cost")
        chain = []
        best_val = -1.0
        for _, r in grp.iterrows():
            if float(r[target_col]) > best_val:
                chain.append(r.to_dict())
                best_val = float(r[target_col])
        if chain:
            pair_chains[(int(seg_id), int(cat_id))] = chain

    # Шаг 1: Жадный старт по максимальному приросту целевой метрики на 1 рубль бюджета
    start_cands = []
    for key, chain in pair_chains.items():
        item = dict(chain[0])
        item["eff"] = item[target_col] / item["budget_cost"]
        start_cands.append(item)

    start_cands.sort(key=lambda x: x["eff"], reverse=True)
    chosen: dict[tuple[int, int], int] = {}
    cats_per_seg: dict[int, int] = {}
    used_budget = 0.0
    used_profit = 0.0

    for item in start_cands:
        seg_id = int(item["segment_id"])
        cat_id = int(item["category_id"])
        if cats_per_seg.get(seg_id, 0) >= max_cats:
            continue
        if used_budget + item["budget_cost"] > budget_limit:
            continue
        if used_profit + item["expected_profit"] < min_total_profit:
            continue
        chosen[(seg_id, cat_id)] = 0
        cats_per_seg[seg_id] = cats_per_seg.get(seg_id, 0) + 1
        used_budget += item["budget_cost"]
        used_profit += item["expected_profit"]

    def upgrade_rates_loop() -> bool:
        """Повышает ставки в выбранных категориях, пока растёт целевая метрика и соблюдаются лимиты."""
        nonlocal used_budget, used_profit
        any_upgraded = False
        while True:
            best_upgrade = None
            best_marginal = 0.0

            for key, idx in chosen.items():
                chain = pair_chains[key]
                for nxt_idx in range(idx + 1, len(chain)):
                    cur = chain[idx]
                    nxt = chain[nxt_idx]
                    d_budget = nxt["budget_cost"] - cur["budget_cost"]
                    d_profit = nxt["expected_profit"] - cur["expected_profit"]
                    d_val = nxt[target_col] - cur[target_col]
                    if d_budget <= 0 or d_val <= 0:
                        continue
                    if used_budget + d_budget > budget_limit:
                        continue
                    if used_profit + d_profit < min_total_profit:
                        continue
                    marginal = d_val / d_budget
                    if marginal > best_marginal:
                        best_marginal = marginal
                        best_upgrade = (key, nxt_idx, d_budget, d_profit)

            if best_upgrade is None:
                break
            key, nxt_idx, d_budget, d_profit = best_upgrade
            chosen[key] = nxt_idx
            used_budget += d_budget
            used_profit += d_profit
            any_upgraded = True
        return any_upgraded

    # Шаг 2: Апгрейд ставок внутри выбранных категорий
    upgrade_rates_loop()

    # Шаг 3: Локальный поиск (замены категорий ради большего прироста покупок в рамках бюджета и порога прибыли)
    for _ in range(100):
        best_swap = None
        best_gain = 1e-6

        current_keys = list(chosen.keys())
        for old_key in current_keys:
            old_item = pair_chains[old_key][chosen[old_key]]
            old_seg = old_key[0]
            rem_budget = budget_limit - (used_budget - old_item["budget_cost"])
            base_profit_without_old = used_profit - old_item["expected_profit"]

            for new_key, chain in pair_chains.items():
                if new_key in chosen:
                    continue
                new_seg = new_key[0]
                if new_seg != old_seg and cats_per_seg.get(new_seg, 0) >= max_cats:
                    continue

                for new_idx, cand in enumerate(chain):
                    if cand["budget_cost"] > rem_budget:
                        continue
                    if base_profit_without_old + cand["expected_profit"] < min_total_profit:
                        continue
                    gain = cand[target_col] - old_item[target_col]
                    if gain > best_gain:
                        best_gain = gain
                        best_swap = (
                            old_key,
                            new_key,
                            new_idx,
                            old_item["budget_cost"],
                            cand["budget_cost"],
                            old_item["expected_profit"],
                            cand["expected_profit"],
                        )

        if best_swap is not None:
            old_key, new_key, new_idx, old_cost, new_cost, old_prof, new_prof = best_swap
            del chosen[old_key]
            cats_per_seg[old_key[0]] -= 1
            chosen[new_key] = new_idx
            cats_per_seg[new_key[0]] = cats_per_seg.get(new_key[0], 0) + 1
            used_budget = used_budget - old_cost + new_cost
            used_profit = used_profit - old_prof + new_prof
            upgrade_rates_loop()
            continue

        if not upgrade_rates_loop():
            break

    rows = [pair_chains[key][idx] for key, idx in chosen.items()]
    res = pd.DataFrame(rows)
    res["budget_cost"] = res["budget_cost"].round(2)
    res["delta_turnover"] = res["delta_turnover"].round(2)
    res["expected_profit"] = res["expected_profit"].round(2)
    res["score"] = res["score"].round(2)
    res["uplift_pct"] = (res["uplift"] * 100.0).round(2)
    res["turnover_per_rub"] = (res["delta_turnover"] / res["budget_cost"]).round(2)
    res = res.sort_values(["segment_id", target_col], ascending=[True, False]).reset_index(drop=True)
    return res[
        [
            "segment_id",
            "segment",
            "category_id",
            "category",
            "rate_pct",
            "budget_cost",
            "delta_turnover",
            "expected_profit",
            "score",
            "uplift_pct",
            "turnover_per_rub",
        ]
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ML-оценка отклика 2025 и оптимизация кешбэка по сегментам"
    )
    parser.add_argument(
        "--objective",
        choices=("turnover", "profit", "score"),
        default="turnover",
        help="Целевая функция: turnover (рост покупок, по умолчанию), profit (прибыль банка) или score",
    )
    parser.add_argument(
        "--min-profit",
        type=float,
        default=-30000.0,
        help="Нижний порог суммарной чистой прибыли банка в рублях (по умолчанию -30000)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rules = json.loads((RAW_DIR / "offer_rules.json").read_text(encoding="utf-8"))
    budget_summary_path = first_existing(
        [CLEAN_DIR / "budget_summary.json", PROC_DIR / "budget_summary.json"],
        "budget_summary.json",
    )
    budget_summary = json.loads(budget_summary_path.read_text(encoding="utf-8"))
    safe_budget = float(budget_summary.get("clean_budget_rub", budget_summary["official_budget_rub"])) * 0.999

    categories_df = read_csv_auto(RAW_DIR / "categories.csv")
    categories_df["category_id"] = categories_df["category_id"].astype(int)
    categories_df["eligible"] = categories_df["eligible"].astype(int)
    categories_df["r_max_pct"] = pd.to_numeric(categories_df["r_max_pct"], errors="coerce").fillna(0).astype(int)
    categories_df["m_c"] = pd.to_numeric(categories_df["m_c"], errors="coerce").fillna(0.0)
    categories_df["name"] = categories_df["name"].astype(str).str.strip()

    offers_df = load_offers_log()

    s0_path = first_existing(
        [CLEAN_DIR / "s0_official.parquet", PROC_DIR / "s0_official.parquet"],
        "s0_official.parquet",
    )
    s0_df = pd.read_parquet(s0_path)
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

    print("Обучение ML-модели отклика 2025:")
    uplift_df, model_name = fit_ml_uplift(segments_df, s0_df, offers_df, categories_df, rules)
    print(f"Модель: {model_name} | Оценено вариантов: {len(uplift_df)}")

    print(f"\nОптимизация v3 (цель={args.objective}, порог прибыли >= {args.min_profit:,.0f} ₽, лимит={safe_budget:,.2f} ₽):")
    dash_v3 = optimize_mckp_v3(
        uplift_df,
        segments_df,
        rules,
        safe_budget,
        objective=args.objective,
        min_total_profit=args.min_profit,
    )

    dash_path = OUT_DIR / "dashboard_data.csv"
    dash_v3.to_csv(dash_path, index=False, encoding="utf-8-sig")

    sub_df = (
        segments_df[["user_id", "segment_id"]]
        .merge(dash_v3[["segment_id", "category_id", "rate_pct"]], on="segment_id", how="inner")
        [["user_id", "category_id", "rate_pct"]]
        .sort_values(["user_id", "category_id"])
        .reset_index(drop=True)
    )
    sub_path = OUT_DIR / "submission.csv"
    sub_df.to_csv(sub_path, sep=";", index=False)

    b_v3 = float(dash_v3["budget_cost"].sum())
    t_v3 = float(dash_v3["delta_turnover"].sum())
    p_v3 = float(dash_v3["expected_profit"].sum())
    s_v3 = float(dash_v3["score"].sum())
    roi_v3 = (p_v3 / b_v3 * 100.0) if b_v3 > 0 else 0.0

    metrics_cmp = pd.DataFrame([
        {
            "version": "Baseline v1",
            "budget_cost": BASELINE_V1_BUDGET,
            "delta_turnover": np.nan,
            "expected_profit": BASELINE_V1_PROFIT,
            "roi_pct": round(BASELINE_V1_PROFIT / BASELINE_V1_BUDGET * 100.0, 2),
            "budget_util_pct": round(BASELINE_V1_BUDGET / safe_budget * 100.0, 2),
        },
        {
            "version": f"ML v3 ({model_name}, {args.objective})",
            "budget_cost": round(b_v3, 2),
            "delta_turnover": round(t_v3, 2),
            "expected_profit": round(p_v3, 2),
            "roi_pct": round(roi_v3, 2),
            "budget_util_pct": round(b_v3 / safe_budget * 100.0, 2),
        },
    ])
    metrics_cmp.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    print(f"\n[OK] Сохранено: {dash_path} ({len(dash_v3)} строк)")
    print(f"[OK] Сохранено: {sub_path} ({len(sub_df):,} строк, sep=';')")
    print(f"[OK] Сохранено: {OUT_DIR / 'model_comparison.csv'}")
    print("\nСравнение (Baseline v1 -> ML v3):")
    print(metrics_cmp.to_string(index=False))
    print(f"\nИтоговый расход бюджета    : {b_v3:,.2f} ₽ / {safe_budget:,.2f} ₽ ({b_v3 / safe_budget * 100:.1f}%)")
    print(f"Прирост покупок (оборот)   : +{t_v3:,.2f} ₽ ({t_v3 / b_v3:.2f} ₽ оборота на 1 ₽ бюджета)")
    print(f"Чистая прибыль банка       : {p_v3:+,.2f} ₽ (ROI: {roi_v3:.1f}%)")
    print(f"Ожидаемый Score (lambda=0.3): {s_v3:,.2f} ₽\n")
    print(dash_v3.to_string(index=False))


if __name__ == "__main__":
    main()
