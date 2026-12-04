"""Разработчик 3: чистка offers_log.csv + оценка uplift и экономики кешбэка (2025).

v2: исправления по ревью (тест не затирает полные файлы, строгий контроль, нет NaN, устойчивое чтение).

Примеры запуска:
  # Быстрый тест на первых 200 клиентах:
  python offers_uplift.py --max-users 200

  # Полный расчёт по всем данным:
  python offers_uplift.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_YEAR = 2024
TEST_FROM, TEST_TO = "2025-01-01", "2025-09-01"


def to_rate(s: pd.Series) -> pd.Series:
    """'5%', '5,0', 5 -> 5.0"""
    return pd.to_numeric(
        s.astype(str)
        .str.replace("%", "", regex=False)
        .str.replace(",", ".", regex=False)
        .str.strip(),
        errors="coerce",
    )


def load_reference(data_dir: Path):
    cats = pd.read_csv(data_dir / "categories.csv", sep=";")
    rules = json.loads((data_dir / "offer_rules.json").read_text(encoding="utf-8"))
    users = pd.read_csv(data_dir / "users.csv", sep=";", usecols=["user_id"])
    return cats, rules, users


def clean_offers(path: Path, cats: pd.DataFrame, rules: dict, user_subset=None):
    """Чистит ВЕСЬ offers_log; фильтр по клиентам (тест) применяется в самом конце.

    Строки, нарушающие правила (ставка вне сетки / выше лимита в eligible-категории), НЕ выбрасываются
    молча: их пары (user, category) возвращаются отдельно и исключаются из панели,
    иначе реально выданные акции превратились бы в «контроль».
    """
    df = pd.read_csv(path, sep=";", dtype=str)
    rep = {"rows_raw": len(df)}

    df["user_id"] = pd.to_numeric(df["user_id"].str.strip(), errors="coerce")
    df["category_id"] = pd.to_numeric(df["category_id"].str.strip(), errors="coerce")
    df["rate_pct"] = to_rate(df["rate_pct"])
    df["month"] = pd.to_datetime(df["month"].str.strip(), format="%Y-%m", errors="coerce")

    bad = df[["user_id", "category_id", "rate_pct", "month"]].isna().any(axis=1)
    rep["dropped_missing"] = int(bad.sum())
    df = df[~bad].copy()
    df["user_id"] = df["user_id"].astype("int32")
    df["category_id"] = df["category_id"].astype("int16")

    el = cats[cats["eligible"] == 1].set_index("category_id")
    not_elig = ~df["category_id"].isin(el.index)
    rep["not_eligible_category_rows"] = int(not_elig.sum())  # вне панели, на оценку не влияют
    df = df[~not_elig].copy()

    # проверка правил ДО приведения типа (иначе 2.5 -> 2 прошло бы как допустимое)
    valid_rate = df["rate_pct"].isin(rules["rate_grid_pct"])
    within_max = df["rate_pct"] <= df["category_id"].map(el["r_max_pct"])
    viol = ~(valid_rate & within_max)
    rep["rule_violation_rows"] = int(viol.sum())
    excluded_pairs = df.loc[viol, ["user_id", "category_id"]].drop_duplicates().reset_index(drop=True)
    rep["excluded_pairs"] = len(excluded_pairs)
    df = df[~viol].copy()
    df["rate_pct"] = df["rate_pct"].astype("int16")

    key = ["user_id", "category_id", "month"]
    before = len(df)
    df = df.drop_duplicates(key + ["rate_pct"])
    rep["exact_dups_removed"] = before - len(df)

    conf = df.duplicated(key, keep=False)
    rep["conflicting_rates_rows"] = int(conf.sum())
    df = df.sort_values(key + ["rate_pct"]).drop_duplicates(key, keep="last")  # при конфликте - макс. ставка
    rep["rows_clean"] = len(df)

    if user_subset is not None:
        df = df[df["user_id"].isin(user_subset)]
        excluded_pairs = excluded_pairs[excluded_pairs["user_id"].isin(user_subset)]
        rep["rows_in_subset"] = len(df)

    return df[["user_id", "category_id", "month", "rate_pct"]].reset_index(drop=True), excluded_pairs, rep


def load_monthly_spend(tx_path: Path, eligible_ids: set, user_subset=None):
    """Агрегирует успешные покупки по (user_id, category_id, month) и бюджетную базу s0_budget.

    Чтение устойчивое: всё как строки, затем to_numeric/to_datetime с coerce (в данных есть пропуски и мусор).
    """
    tx = pd.read_csv(tx_path, sep=";", usecols=["user_id", "ts", "amount_rub", "category_id", "error"], dtype=str)
    rep = {"tx_rows_raw": len(tx)}
    tx["user_id"] = pd.to_numeric(tx["user_id"].str.strip(), errors="coerce")
    tx["category_id"] = pd.to_numeric(tx["category_id"].str.strip(), errors="coerce")
    tx["amount_rub"] = pd.to_numeric(tx["amount_rub"].str.replace(",", ".", regex=False).str.strip(), errors="coerce")
    tx["ts"] = pd.to_datetime(tx["ts"].str.strip(), errors="coerce")
    tx["error"] = tx["error"].fillna("").str.strip()
    bad = tx[["user_id", "category_id", "amount_rub", "ts"]].isna().any(axis=1)
    rep["tx_dropped_missing_or_unparsable"] = int(bad.sum())
    tx = tx[~bad].copy()
    tx["user_id"] = tx["user_id"].astype("int32")
    tx["category_id"] = tx["category_id"].astype("int16")
    rep["tx_exact_duplicate_rows_INFO_not_removed"] = int(tx.duplicated().sum())
    rep["tx_error_values_top"] = tx["error"].value_counts().head(5).to_dict()

    if user_subset is not None:
        tx = tx[tx["user_id"].isin(user_subset)]

    tx = tx[tx["category_id"].isin(eligible_ids) & (tx["amount_rub"] > 0)].copy()
    tx["month"] = tx["ts"].dt.to_period("M").dt.to_timestamp()

    # Бюджетная база s0 (как в check_submission.py: без фильтра error), только 2024 год
    t24_all = tx[tx["ts"].dt.year == BASE_YEAR]
    s0_budget = (t24_all.groupby(["user_id", "category_id"])["amount_rub"].sum() / 12.0).rename("s0_budget")

    # Для оценки реального uplift берём только успешные операции (error пустой)
    tx_ok = tx[tx["error"] == ""]
    spend = (
        tx_ok.groupby(["user_id", "category_id", "month"], as_index=False)["amount_rub"]
        .sum()
        .rename(columns={"amount_rub": "spend"})
    )
    return spend, s0_budget, rep


def build_panel(spend, offers, excluded_pairs, eligible_ids, all_users, control="strict"):
    """Панель user × eligible_category × month (2025-01..2025-09) с базой 2024.

    all_users - ВСЕ клиенты из users.csv (а не только те, у кого есть траты: это отбор по результату).
    control: 'strict'  - контроль = пары, у которых за 2025 не было акций ни в один месяц
             'monthly' - контроль = пары без акции в данном месяце (старое поведение)
    Пары из excluded_pairs (нарушения правил в логе) в панель не попадают.
    """
    s24 = spend[spend["month"].dt.year == BASE_YEAR]
    base = (
        s24.groupby(["user_id", "category_id"], as_index=False)["spend"]
        .sum()
        .assign(base_2024=lambda d: d["spend"] / 12.0)[["user_id", "category_id", "base_2024"]]
    )

    s25 = spend[(spend["month"] >= TEST_FROM) & (spend["month"] <= TEST_TO)]
    months = pd.date_range(TEST_FROM, TEST_TO, freq="MS")

    grid = (
        pd.DataFrame({"user_id": np.asarray(all_users, dtype="int32")})
        .merge(pd.DataFrame({"category_id": np.array(eligible_ids, dtype="int16")}), how="cross")
        .merge(pd.DataFrame({"month": months}), how="cross")
    )
    if len(excluded_pairs):
        ex = excluded_pairs.assign(_ex=1)
        grid = grid.merge(ex, how="left", on=["user_id", "category_id"])
        grid = grid[grid["_ex"].isna()].drop(columns="_ex")

    p = (
        grid.merge(s25, how="left", on=["user_id", "category_id", "month"])
        .merge(offers, how="left", on=["user_id", "category_id", "month"])
        .merge(base, how="left", on=["user_id", "category_id"])
    )
    p["spend"] = p["spend"].fillna(0.0)
    p["base_2024"] = p["base_2024"].fillna(0.0)
    p["rate_pct"] = p["rate_pct"].fillna(0).astype("int16")
    p["treated"] = p["rate_pct"] > 0
    ever = p.groupby(["user_id", "category_id"])["treated"].transform("max")
    p["is_control"] = ~p["treated"] if control == "monthly" else ~ever
    p["delta"] = p["spend"] - p["base_2024"]
    return p


def check_selection_bias(p: pd.DataFrame):
    """Проверка, отличается ли база 2024 у пар с оффером от контроля."""
    sub = p[p["base_2024"] > 0]
    m_tr = sub.loc[sub["treated"], "base_2024"].mean()
    m_ct = sub.loc[sub["is_control"], "base_2024"].mean()
    zero_tr = (p.loc[p["treated"], "base_2024"] == 0).mean() * 100
    zero_ct = (p.loc[p["is_control"], "base_2024"] == 0).mean() * 100
    print(
        f"Проверка смещения выдачи (offers_log): "
        f"средняя base_2024 (s0>0) treated={m_tr:,.1f} vs control={m_ct:,.1f} ₽; "
        f"доля пар с base_2024==0: treated={zero_tr:.1f}% vs control={zero_ct:.1f}%"
    )


def uplift_active_base(p: pd.DataFrame, cats: pd.DataFrame, lam: float, n_boot=200, seed=0):
    """Сезонно-скорректированный DiD для пар с base_2024 > 0 + экономика банка."""
    rng = np.random.default_rng(seed)
    sub = p[p["base_2024"] > 0].copy()

    # Вычитаем среднюю delta и отношение spend/base контрольной группы внутри каждого (category_id, month)
    ctrl_m = (
        sub[sub["is_control"]]
        .groupby(["category_id", "month"], as_index=False)
        .agg(ctrl_delta_m=("delta", "mean"), ctrl_spend_m=("spend", "sum"), ctrl_base_m=("base_2024", "sum"))
    )
    ctrl_m["ctrl_ratio_m"] = ctrl_m["ctrl_spend_m"] / ctrl_m["ctrl_base_m"].clip(lower=1e-9)
    sub = sub.merge(ctrl_m[["category_id", "month", "ctrl_delta_m", "ctrl_ratio_m"]], on=["category_id", "month"], how="left")
    n_before = int(sub["treated"].sum())
    sub = sub.dropna(subset=["ctrl_delta_m", "ctrl_ratio_m"])  # нет контроля в категории-месяце -> не оцениваем
    if int(sub["treated"].sum()) < n_before:
        print(f"Предупреждение: {n_before - int(sub['treated'].sum())} treated-наблюдений без контроля отброшено")
    sub["adj_delta"] = sub["delta"] - sub["ctrl_delta_m"]
    sub["expected_no_offer"] = sub["base_2024"] * sub["ctrl_ratio_m"]
    sub["rel_excess"] = sub["spend"] - sub["expected_no_offer"]

    cat_meta = cats.set_index("category_id")[["name", "m_c", "r_max_pct"]]
    rows = []
    for (cat, rate), gt in sub[sub["treated"]].groupby(["category_id", "rate_pct"]):
        if len(gt) < 15:
            continue
        adj = gt["adj_delta"].to_numpy()
        uplift_rub = float(adj.mean())
        bs = [rng.choice(adj, len(adj)).mean() for _ in range(n_boot)]
        se_rub = float(np.std(bs))

        mean_base = float(gt["base_2024"].mean())
        mean_exp_no_offer = float(gt["expected_no_offer"].mean())
        mean_spend_tr = float(gt["spend"].mean())
        rel_uplift_pct = 100.0 * float(gt["rel_excess"].sum()) / max(float(gt["base_2024"].sum()), 1e-9)

        m_c = float(cat_meta.loc[cat, "m_c"])
        r = rate / 100.0
        # Экономика на 1 клиента в месяц
        margin_gain = m_c * uplift_rub
        actual_cb_cost = r * mean_spend_tr
        net_bank_profit = margin_gain - actual_cb_cost
        combined_score = net_bank_profit + lam * actual_cb_cost
        nom_budget_month = r * mean_base
        roi_per_budget = combined_score / max(nom_budget_month, 1e-9)

        rows.append(
            dict(
                category_id=cat,
                category_name=cat_meta.loc[cat, "name"],
                m_c=m_c,
                rate_pct=rate,
                n_treated=len(gt),
                mean_base_2024=mean_base,
                mean_spend_treated=mean_spend_tr,
                uplift_rub_month=uplift_rub,
                se_rub=se_rub,
                rel_uplift_pct=rel_uplift_pct,
                net_bank_profit_rub=net_bank_profit,
                combined_score_rub=combined_score,
                nom_budget_month_rub=nom_budget_month,
                score_per_budget_rub=roi_per_budget,
                base_spend_3m_per_client=3 * mean_base,
                nom_budget_3m_per_client=3 * nom_budget_month,
                net_profit_3m_per_client=3 * net_bank_profit,
            )
        )
    cols = ["category_id", "category_name", "m_c", "rate_pct", "n_treated", "mean_base_2024", "mean_spend_treated",
            "uplift_rub_month", "se_rub", "rel_uplift_pct", "net_bank_profit_rub", "combined_score_rub",
            "nom_budget_month_rub", "score_per_budget_rub", "base_spend_3m_per_client",
            "nom_budget_3m_per_client", "net_profit_3m_per_client"]
    out = pd.DataFrame(rows, columns=cols)
    if out.empty:
        print("Предупреждение: нет комбинаций «категория-ставка» с достаточным числом наблюдений (мало данных)")
    return out.sort_values(["category_id", "rate_pct"]).reset_index(drop=True)


def uplift_zero_base(p: pd.DataFrame, cats: pd.DataFrame, lam: float):
    """Оценка активации «спящих» категорий (base_2024 == 0, номинальная цена бюджета = 0)."""
    sub = p[p["base_2024"] == 0].copy()
    ctrl_m = (
        sub[sub["is_control"]]
        .groupby(["category_id", "month"], as_index=False)["spend"]
        .mean()
        .rename(columns={"spend": "ctrl_spend_m"})
    )
    sub = sub.merge(ctrl_m, on=["category_id", "month"], how="left").dropna(subset=["ctrl_spend_m"])
    sub["uplift"] = sub["spend"] - sub["ctrl_spend_m"]

    cat_meta = cats.set_index("category_id")[["name", "m_c"]]
    rows = []
    for (cat, rate), gt in sub[sub["treated"]].groupby(["category_id", "rate_pct"]):
        if len(gt) < 10:
            continue
        uplift_rub = float(gt["uplift"].mean())
        mean_spend_tr = float(gt["spend"].mean())
        m_c = float(cat_meta.loc[cat, "m_c"])
        r = rate / 100.0
        actual_cb_cost = r * mean_spend_tr
        net_bank_profit = m_c * uplift_rub - actual_cb_cost
        combined_score = net_bank_profit + lam * actual_cb_cost
        rows.append(
            dict(
                category_id=cat,
                category_name=cat_meta.loc[cat, "name"],
                rate_pct=rate,
                n_treated=len(gt),
                activation_rate_pct=100.0 * float((gt["spend"] > 0).mean()),
                uplift_rub_month=uplift_rub,
                net_bank_profit_rub=net_bank_profit,
                combined_score_rub=combined_score,
            )
        )
    cols = ["category_id", "category_name", "rate_pct", "n_treated", "activation_rate_pct",
            "uplift_rub_month", "net_bank_profit_rub", "combined_score_rub"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["combined_score_rub"], ascending=False).reset_index(drop=True)


def main():
    default_data = Path(__file__).resolve().parent.parent
    default_out = Path(__file__).resolve().parent

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=default_data, help="папка с исходными CSV/JSON")
    ap.add_argument("--out", type=Path, default=default_out, help="папка для сохранения результатов")
    ap.add_argument("--max-users", type=int, default=None, help="взять первые N клиентов (для быстрого теста)")
    ap.add_argument("--n-boot", type=int, default=200, help="число bootstrap-итераций для СКО")
    ap.add_argument("--control", choices=["strict", "monthly"], default="strict",
                    help="strict: контроль = пары без акций в 2025 вообще; monthly: без акции в этом месяце")
    a = ap.parse_args()

    cats, rules, users = load_reference(a.data)
    eligible_ids = sorted(cats.loc[cats["eligible"] == 1, "category_id"].astype(int).tolist())
    if "lambda_client_value_weight" not in rules:
        print("ПРЕДУПРЕЖДЕНИЕ: в offer_rules.json нет lambda_client_value_weight, взято 0.3 по умолчанию")
    lam = float(rules.get("lambda_client_value_weight", 0.3))
    suffix = "_test" if a.max_users is not None else ""   # тестовый запуск не затирает полные результаты

    user_subset = None
    if a.max_users is not None:
        user_subset = set(users["user_id"].sort_values().head(a.max_users).tolist())
        print(f"Тестовый режим: выбрано первых {len(user_subset)} клиентов.")

    offers, excluded_pairs, rep = clean_offers(a.data / "offers_log.csv", cats, rules, user_subset=user_subset)
    print("Чистка offers_log:", rep)

    spend, s0_budget, rep_tx = load_monthly_spend(a.data / "transactions.csv", set(eligible_ids), user_subset=user_subset)
    print("Чтение transactions:", rep_tx)
    budget_3m = rules["budget_share_of_organic_spend"] * rules["evaluation_horizon_months"] * float(s0_budget.sum())
    print(f"Номинальный 3-мес. бюджет (по выборке): {budget_3m:,.2f} ₽")

    all_users = np.sort(users["user_id"].unique())
    if user_subset is not None:
        all_users = np.array(sorted(user_subset))
    panel = build_panel(spend, offers, excluded_pairs, eligible_ids, all_users, control=a.control)
    check_selection_bias(panel)

    res_active = uplift_active_base(panel, cats, lam=lam, n_boot=a.n_boot)
    res_zero = uplift_zero_base(panel, cats, lam=lam)

    a.out.mkdir(parents=True, exist_ok=True)
    offers.to_csv(a.out / f"offers_clean{suffix}.csv", sep=";", index=False)
    excluded_pairs.to_csv(a.out / f"offers_excluded_pairs{suffix}.csv", sep=";", index=False)
    res_active.to_csv(a.out / f"uplift_by_cat_rate{suffix}.csv", sep=";", index=False)
    res_zero.to_csv(a.out / f"uplift_zero_base{suffix}.csv", sep=";", index=False)
    print(f"Сохранено в {a.out} (суффикс файлов: '{suffix}')")

    print("\nТоп-15 комбинаций (base_2024 > 0) по combined_score_rub:")
    cols_show = [
        "category_id", "category_name", "rate_pct", "n_treated",
        "uplift_rub_month", "rel_uplift_pct", "net_bank_profit_rub", "combined_score_rub", "score_per_budget_rub",
    ]
    print(res_active.sort_values("combined_score_rub", ascending=False)[cols_show].head(15).round(2).to_string(index=False))

    print("\nТоп-10 активаций (base_2024 == 0, бюджетная цена = 0 ₽):")
    print(res_zero.head(10).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
