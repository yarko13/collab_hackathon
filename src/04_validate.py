from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


def find_project_root() -> Path:
    """Находит корень репозитория (работает и из корня, и из папки src/)."""
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent):
        if (candidate / "data").exists():
            return candidate
    return here


BASE_DIR = find_project_root()
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "data" / "output"


def read_csv_auto(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    sep = ";" if ";" in header else ","
    return pd.read_csv(path, sep=sep)


def first_existing(paths: list[Path], label: str) -> Path:
    for p in paths:
        if p is not None and p.exists():
            return p
    checked = "\n  - ".join(str(p) for p in paths)
    raise FileNotFoundError(f"Не найден файл ({label}). Проверены пути:\n  - {checked}")


def load_rules() -> dict[str, Any]:
    path = first_existing([RAW_DIR / "offer_rules.json", BASE_DIR / "offer_rules.json"], "offer_rules.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_categories() -> pd.DataFrame:
    path = first_existing([RAW_DIR / "categories.csv", BASE_DIR / "categories.csv"], "categories.csv")
    df = read_csv_auto(path)
    df["category_id"] = df["category_id"].astype(int)
    df["eligible"] = df["eligible"].astype(int)
    df["r_max_pct"] = pd.to_numeric(df["r_max_pct"], errors="coerce").fillna(0)
    return df


def load_valid_users() -> set[int]:
    path = first_existing(
        [CLEAN_DIR / "users.parquet", RAW_DIR / "users.csv"],
        "users.parquet / users.csv",
    )
    if path.suffix == ".parquet":
        df = pd.read_parquet(path, columns=["user_id"])
    else:
        df = read_csv_auto(path)[["user_id"]]
    return set(df["user_id"].dropna().astype(int).tolist())


def load_segments(segments_path: Path | None = None) -> tuple[pd.DataFrame, Path]:
    paths = (
        [segments_path]
        if segments_path is not None
        else [
            OUTPUT_DIR / "segments.csv",
            PROCESSED_DIR / "user_segments_v2.parquet",
            PROCESSED_DIR / "segments.csv",
        ]
    )
    path = first_existing(paths, "сегменты клиентов")
    df = pd.read_parquet(path) if path.suffix == ".parquet" else read_csv_auto(path)

    missing = {"user_id", "segment_id"} - set(df.columns)
    if missing:
        raise ValueError(f"В {path.name} нет колонок: {missing}")

    df = df[["user_id", "segment_id"]].dropna().copy()
    df["user_id"] = df["user_id"].astype(int)
    df["segment_id"] = df["segment_id"].astype(int)

    dups = int(df["user_id"].duplicated().sum())
    if dups > 0:
        raise ValueError(f"В файле сегментов {path.name} найдены дубли user_id: {dups}")
    return df, path


def load_segment_offers(offers_path: Path | None = None) -> tuple[pd.DataFrame, Path]:
    paths = (
        [offers_path]
        if offers_path is not None
        else [
            OUTPUT_DIR / "dashboard_data.csv",
            OUTPUT_DIR / "segment_offers.csv",
            PROCESSED_DIR / "segment_offers_summary.csv",
        ]
    )
    path = first_existing(paths, "ставки по сегментам от Разраба 3")
    df = pd.read_parquet(path) if path.suffix == ".parquet" else read_csv_auto(path)

    missing = {"segment_id", "category_id", "rate_pct"} - set(df.columns)
    if missing:
        raise ValueError(f"В {path.name} нет колонок: {missing}")

    # Если передана полная таблица кандидатов с флагом выбора — берём только выбранные
    for flag_col in ("selected", "is_selected", "is_active"):
        if flag_col in df.columns:
            df = df[df[flag_col].astype(bool)].copy()
            break

    df = df[["segment_id", "category_id", "rate_pct"]].copy()
    df["rate_pct"] = pd.to_numeric(df["rate_pct"], errors="coerce")
    df = df[df["rate_pct"].notna() & (df["rate_pct"] > 0)].copy()
    return df, path


def load_budget_reference() -> dict[str, Any]:
    for p in (CLEAN_DIR / "budget_summary.json", PROCESSED_DIR / "budget_summary.json", OUTPUT_DIR / "budget_summary.json"):
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    return {}


def load_s0_monthly(rules: dict[str, Any], budget_ref: dict[str, Any], categories_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Возвращает среднемесячную органическую базу 2024 года по (user_id, category_id).
    Сначала ищет готовый s0_official.parquet, иначе считает из transactions.parquet.
    """
    s0_paths = [
        CLEAN_DIR / "s0_official.parquet",
        PROCESSED_DIR / "s0_official.parquet",
        OUTPUT_DIR / "s0_official.parquet",
    ]
    s0_path = next((p for p in s0_paths if p.exists()), None)

    if s0_path is not None:
        s0 = pd.read_parquet(s0_path)
        val_col = "s0_monthly" if "s0_monthly" in s0.columns else "s0"
        s0 = s0[["user_id", "category_id", val_col]].copy()
        s0.rename(columns={val_col: "s0_monthly"}, inplace=True)
        s0["user_id"] = s0["user_id"].astype(int)
        s0["category_id"] = s0["category_id"].astype(int)

        # Автопроверка размерности (среднемесячная vs 3-месячная) по budget_summary.json
        ref_3m = budget_ref.get("official_organic_3m_spend_rub") or budget_ref.get("clean_organic_3m_spend_rub")
        if ref_3m:
            elig_ids = set(categories_df.loc[categories_df["eligible"] == 1, "category_id"])
            raw_sum = float(s0.loc[s0["category_id"].isin(elig_ids), "s0_monthly"].sum())
            if abs(raw_sum - float(ref_3m)) < abs(raw_sum * 3.0 - float(ref_3m)):
                s0["s0_monthly"] = s0["s0_monthly"] / 3.0
        return s0, f"prebuilt:{s0_path.relative_to(BASE_DIR)}"

    # Фолбэк: считаем напрямую из очищенных транзакций
    tx_path = first_existing(
        [CLEAN_DIR / "transactions.parquet", PROCESSED_DIR / "transactions_clean.parquet"],
        "очищенные транзакции для расчёта базы 2024",
    )
    import pyarrow.parquet as pq

    avail = pq.read_schema(tx_path).names
    wanted = ["user_id", "ts", "amount_rub", "category_id", "error"]
    tx = pd.read_parquet(tx_path, columns=[c for c in wanted if c in avail])

    if "error" in tx.columns:
        no_err = tx["error"].isna() | tx["error"].astype(str).str.strip().isin(["", "nan", "None"])
        tx = tx[no_err]
    if not pd.api.types.is_datetime64_any_dtype(tx["ts"]):
        tx["ts"] = pd.to_datetime(tx["ts"], errors="coerce")

    start_ym, end_ym = rules["months"]["history_free"]
    ym = tx["ts"].dt.strftime("%Y-%m")
    mask = (ym >= start_ym) & (ym <= end_ym) & (tx["amount_rub"] > 0) & tx["category_id"].notna()

    tx24 = tx.loc[mask, ["user_id", "category_id", "amount_rub"]].copy()
    tx24["user_id"] = tx24["user_id"].astype(int)
    tx24["category_id"] = tx24["category_id"].astype(int)

    s0 = tx24.groupby(["user_id", "category_id"], as_index=False)["amount_rub"].sum()
    s0["s0_monthly"] = s0["amount_rub"] / 12.0
    return s0[["user_id", "category_id", "s0_monthly"]], f"computed:{tx_path.relative_to(BASE_DIR)}"


def expand_and_validate(
    segments_df: pd.DataFrame,
    seg_offers_df: pd.DataFrame,
    categories_df: pd.DataFrame,
    valid_users: set[int],
    s0_df: pd.DataFrame,
    rules: dict[str, Any],
    budget_ref: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Разворачивает ставки сегментов на всех клиентов и проверяет все ограничения."""
    expanded = segments_df.merge(seg_offers_df, on="segment_id", how="inner")
    expanded = expanded.sort_values(["user_id", "category_id"]).reset_index(drop=True)

    checks: list[dict[str, str]] = []

    def add_check(name: str, passed: bool, details: str, severity: str = "ERROR") -> None:
        checks.append({
            "check": name,
            "status": "PASS" if passed else ("WARN" if severity == "WARN" else "FAIL"),
            "details": details,
        })

    n_rows = len(expanded)
    add_check("non_empty", n_rows > 0, f"Строк после разворота: {n_rows:,}")
    if n_rows == 0:
        return expanded, {"valid": False, "checks": checks, "summary": {"rows_count": 0}}

    # 1. Пропуски и целочисленность
    nulls = int(expanded[["user_id", "category_id", "rate_pct"]].isna().sum().sum())
    rates_int = bool((expanded["rate_pct"] % 1 == 0).all())
    add_check("schema_and_types", nulls == 0 and rates_int, f"Пропусков: {nulls}, целые ставки: {rates_int}")

    sub = expanded.copy()
    sub["user_id"] = sub["user_id"].astype(int)
    sub["category_id"] = sub["category_id"].astype(int)
    sub["rate_pct"] = sub["rate_pct"].astype(int)

    # 2. Все user_id из базы клиентов
    unknown_users = set(sub["user_id"].unique()) - valid_users
    add_check("valid_users", len(unknown_users) == 0, f"Неизвестных user_id: {len(unknown_users)}")

    # 3. Без повторов (user_id, category_id)
    dup_pairs = int(sub.duplicated(subset=["user_id", "category_id"]).sum())
    add_check("no_duplicates", dup_pairs == 0, f"Дублей (user_id, category_id): {dup_pairs}")

    # 4. Не более 3 категорий на клиента
    max_cats_rule = int(rules.get("max_categories_per_client_month", 3))
    per_user = sub.groupby("user_id")["category_id"].nunique()
    viol_cats = int((per_user > max_cats_rule).sum())
    add_check(
        "max_categories_per_client",
        viol_cats == 0,
        f"Макс. категорий у клиента: {int(per_user.max())} (лимит {max_cats_rule}, нарушителей: {viol_cats})",
    )

    # 5. Одинаковые условия внутри каждого сегмента
    bad_segs = 0
    for seg_id, seg_users in segments_df.groupby("segment_id")["user_id"]:
        seg_sub = sub[sub["user_id"].isin(seg_users)]
        if seg_sub.empty:
            continue
        sigs = (
            seg_sub.sort_values(["category_id", "rate_pct"])
            .groupby("user_id")
            .apply(lambda g: tuple(zip(g["category_id"], g["rate_pct"])), include_groups=False)
        )
        if len(sigs) != len(seg_users) or sigs.nunique() > 1:
            bad_segs += 1
    add_check("segment_consistency", bad_segs == 0, f"Сегментов с разными условиями внутри: {bad_segs}")

    # 6. Только eligible = 1
    cat_map = categories_df.set_index("category_id")
    unknown_cats = set(sub["category_id"].unique()) - set(cat_map.index)
    inelig = 0 if unknown_cats else int((sub["category_id"].map(cat_map["eligible"]) != 1).sum())
    add_check(
        "only_eligible_categories",
        len(unknown_cats) == 0 and inelig == 0,
        f"Неизвестных категорий: {len(unknown_cats)}, с eligible != 1: {inelig}",
    )

    # 7. Ставки строго из rate_grid_pct
    allowed_rates = set(int(r) for r in rules["rate_grid_pct"])
    bad_rates = int((~sub["rate_pct"].isin(allowed_rates)).sum())
    add_check(
        "allowed_rate_grid",
        bad_rates == 0,
        f"Строк со ставкой вне {sorted(allowed_rates)}: {bad_rates}",
    )

    # 8. Ставки <= r_max_pct категории
    over_rmax = 0 if unknown_cats else int((sub["rate_pct"] > sub["category_id"].map(cat_map["r_max_pct"])).sum())
    add_check("category_r_max_limit", over_rmax == 0, f"Строк с превышением r_max_pct: {over_rmax}")

    # 9. Бюджет (строго по формуле из offer_rules.json)
    horizon = float(rules.get("evaluation_horizon_months", 3))
    budget_share = float(rules.get("budget_share_of_organic_spend", 0.0025))
    eligible_ids = set(categories_df.loc[categories_df["eligible"] == 1, "category_id"])

    organic_3m = float(s0_df.loc[s0_df["category_id"].isin(eligible_ids), "s0_monthly"].sum() * horizon)
    budget_limit = organic_3m * budget_share

    sub_cost = sub.merge(s0_df, on=["user_id", "category_id"], how="left")
    sub_cost["s0_monthly"] = sub_cost["s0_monthly"].fillna(0.0)
    sub_cost["offer_cost_rub"] = sub_cost["s0_monthly"] * horizon * (sub_cost["rate_pct"] / 100.0)
    total_cost = float(sub_cost["offer_cost_rub"].sum())
    util_pct = (total_cost / budget_limit * 100.0) if budget_limit > 0 else 0.0

    add_check(
        "budget_limit",
        total_cost <= budget_limit + 1e-6,
        f"Расход: {total_cost:,.2f} ₽ / лимит: {budget_limit:,.2f} ₽ ({util_pct:.2f}%)",
    )

    clean_ref = budget_ref.get("clean_budget_rub")
    if clean_ref is not None and total_cost > float(clean_ref):
        add_check(
            "clean_budget_margin",
            False,
            f"Расход ({total_cost:,.2f} ₽) выше очищенного лимита ({float(clean_ref):,.2f} ₽)",
            severity="WARN",
        )

    hard_fails = [c for c in checks if c["status"] == "FAIL"]
    report = {
        "valid": len(hard_fails) == 0,
        "checks": checks,
        "summary": {
            "rows_count": int(n_rows),
            "unique_users": int(sub["user_id"].nunique()),
            "unique_categories": int(sub["category_id"].nunique()),
            "organic_3m_eligible_rub": round(organic_3m, 2),
            "budget_limit_rub": round(budget_limit, 2),
            "budget_used_rub": round(total_cost, 2),
            "budget_utilization_pct": round(util_pct, 2),
        },
    }
    return sub[["user_id", "category_id", "rate_pct"]], report


def print_report(report: dict[str, Any], title: str = "VALIDATION REPORT") -> None:
    print(f"\n================ {title} ================")
    for item in report["checks"]:
        badge = {"PASS": "[OK]  ", "WARN": "[WARN]", "FAIL": "[FAIL]"}[item["status"]]
        print(f" {badge} {item['check']:<26} | {item['details']}")
    print("=" * (len(title) + 34))


def run_self_test() -> int:
    """
    Проверяет работу 04_validate.py прямо сейчас на реальных данных проекта,
    не дожидаясь готового файла от Разраба 3.
    """
    rules = load_rules()
    cats = load_categories()
    valid_users = load_valid_users()
    budget_ref = load_budget_reference()
    s0_df, s0_src = load_s0_monthly(rules, budget_ref, cats)
    segs, seg_src = load_segments()

    print(f"[SELF-TEST] База s0: {s0_src} | Сегменты: {seg_src}")
    active_segs = [s for s in sorted(segs["segment_id"].unique()) if s != 0]

    # Тест 1: валидный набор ставок (должен дать valid=True)
    good_offers = pd.DataFrame([
        {"segment_id": active_segs[0], "category_id": 14, "rate_pct": 2},
        {"segment_id": active_segs[1], "category_id": 18, "rate_pct": 2},
    ])
    _, rep_ok = expand_and_validate(segs, good_offers, cats, valid_users, s0_df, rules, budget_ref)
    print_report(rep_ok, "SELF-TEST 1: ВАЛИДНЫЕ СТАВКИ (ждём все OK)")

    # Тест 2: специально сломанные ставки (дубль, 4 категории, eligible=0, ставка>r_max, ставка=4, перерасход)
    bad_offers = pd.DataFrame([
        {"segment_id": active_segs[0], "category_id": 1, "rate_pct": 10},   # > r_max (5) + дорого
        {"segment_id": active_segs[0], "category_id": 1, "rate_pct": 10},   # дубль
        {"segment_id": active_segs[0], "category_id": 12, "rate_pct": 4},   # вне сетки + > r_max (1)
        {"segment_id": active_segs[0], "category_id": 23, "rate_pct": 1},   # eligible = 0
        {"segment_id": active_segs[0], "category_id": 2, "rate_pct": 5},    # 4-я категория на сегмент
    ])
    _, rep_bad = expand_and_validate(segs, bad_offers, cats, valid_users, s0_df, rules, budget_ref)
    print_report(rep_bad, "SELF-TEST 2: СЛОМАННЫЕ СТАВКИ (должны пойматься FAIL)")

    ok_pass = rep_ok["valid"] is True
    caught_bad = rep_bad["valid"] is False and sum(c["status"] == "FAIL" for c in rep_bad["checks"]) >= 5
    if ok_pass and caught_bad:
        print("\n[SELF-TEST PASSED] Валидатор полностью готов к работе с файлом от Разраба 3!")
        return 0
    print("\n[SELF-TEST FAILED] Что-то пошло не так, проверь вывод выше.")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Разворот ставок сегментов в submission.csv и проверка offer_rules.json")
    parser.add_argument("--offers", type=Path, default=None, help="Путь к CSV со ставками по сегментам")
    parser.add_argument("--segments", type=Path, default=None, help="Путь к таблице сегментов")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "submission.csv", help="Куда сохранить submission.csv")
    parser.add_argument("--self-test", action="store_true", help="Проверить валидатор на тестовых ставках")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rules = load_rules()
    cats = load_categories()
    valid_users = load_valid_users()
    budget_ref = load_budget_reference()
    s0_df, s0_src = load_s0_monthly(rules, budget_ref, cats)
    segs, seg_src = load_segments(args.segments)
    seg_offers, offers_src = load_segment_offers(args.offers)

    sub_df, report = expand_and_validate(segs, seg_offers, cats, valid_users, s0_df, rules, budget_ref)
    report["meta"] = {
        "s0_source": s0_src,
        "segments_source": str(seg_src),
        "offers_source": str(offers_src),
        "submission_path": str(args.out),
    }
    print_report(report)

    with open(OUTPUT_DIR / "validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if not report["valid"]:
        print("[BLOCKED] submission.csv НЕ сохранён: исправьте ошибки [FAIL] выше.")
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(args.out, sep=";", index=False)
    print(f"[EXPORT] Сохранено: {args.out} (строк: {len(sub_df):,}, разделитель ';')")
    return 0


if __name__ == "__main__":
    sys.exit(main())