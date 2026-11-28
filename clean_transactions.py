import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
OUT_DIR = DATA_DIR / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_offer_rules() -> Path:
    """Ищет offer_rules.json в data/, data/raw/ и остальных подпапках проекта."""
    candidates = [
        DATA_DIR / "offer_rules.json",
        RAW_DIR / "offer_rules.json",
        BASE_DIR / "offer_rules.json",
        *BASE_DIR.rglob("offer_rules.json"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Файл offer_rules.json не найден внутри {BASE_DIR}. "
        f"Скопируйте его в {RAW_DIR} или {DATA_DIR}."
    )


def safe_downcast_int(s: pd.Series) -> pd.Series:
    """Безопасно сжимает целочисленный столбец без переполнения."""
    s_min, s_max = int(s.min()), int(s.max())
    if -128 <= s_min and s_max <= 127:
        return s.astype("int8")
    if -32768 <= s_min and s_max <= 32767:
        return s.astype("int16")
    if -2147483648 <= s_min and s_max <= 2147483647:
        return s.astype("int32")
    return s.astype("int64")


def main():
    t_start = time.perf_counter()

    # 1. Чтение справочников (read-only) и сырых транзакций
    rules_path = find_offer_rules()
    tx_path = RAW_DIR / "transactions.csv"

    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    cats = pd.read_csv(RAW_DIR / "categories.csv", sep=";")
    cats["name"] = cats["name"].astype(str).str.strip()
    cats["slug"] = cats["slug"].astype(str).str.strip()

    el_ids = set(cats.loc[cats["eligible"] == 1, "category_id"])
    share = float(rules["budget_share_of_organic_spend"])
    horizon = int(rules["evaluation_horizon_months"])

    print(f"1/5 Загрузка {tx_path}...")
    tx = pd.read_csv(
        tx_path,
        sep=";",
        dtype={"ts": "string", "error": "string"},
        low_memory=False,
    )
    raw_rows = len(tx)

    # 2. Официальный расчёт бюджета (1-в-1 как в check_submission.py — до удаления error)
    print("2/5 Расчёт точного бюджета (official и clean)...")
    t0_off = tx[
        (tx["ts"] < "2025-01-01")
        & (tx["amount_rub"] > 0)
        & tx["category_id"].isin(el_ids)
    ]
    s0_off = (
        t0_off.groupby(["user_id", "category_id"], as_index=False)["amount_rub"]
        .sum()
        .rename(columns={"amount_rub": "s0"})
    )
    s0_off["s0"] = s0_off["s0"] / 12.0
    s0_off["user_id"] = safe_downcast_int(s0_off["user_id"])
    s0_off["category_id"] = safe_downcast_int(s0_off["category_id"])

    organic_3m_off = horizon * float(s0_off["s0"].sum())
    budget_off = share * organic_3m_off

    # 3. Очистка transactions.csv
    print("3/5 Очистка: ошибки, даты, регионы, названия категорий, покупки/возвраты...")

    # 3.1 Убираем строки с ошибками
    is_error = tx["error"].notna() & (tx["error"].str.strip() != "")
    n_errors = int(is_error.sum())
    tx = tx.loc[~is_error].drop(columns=["error"]).copy()

    # 3.2 Чиним даты и порядок строк (исправляет битый порядок 28.02.2025)
    tx["ts"] = pd.to_datetime(tx["ts"], format="%Y-%m-%d %H:%M", errors="raise")
    tx["month_index"] = ((tx["ts"].dt.year - 2024) * 12 + tx["ts"].dt.month).astype("int8")
    tx["year_month"] = tx["ts"].dt.strftime("%Y-%m")
    tx = tx.sort_values(["user_id", "ts", "tx_id"], kind="mergesort").reset_index(drop=True)

    # 3.3 Нормализуем строки и заполняем region для ONLINE-покупок
    tx["channel"] = tx["channel"].astype(str).str.strip()
    tx["merchant_city"] = tx["merchant_city"].astype(str).str.strip()
    tx["region"] = tx["region"].fillna("ONLINE").astype(str).str.strip()

    # 3.4 Подтягиваем эталонные названия категорий и флаг eligible
    cat_meta = cats[["category_id", "name", "slug", "eligible"]].rename(
        columns={"name": "category_name", "slug": "category_slug"}
    )
    tx = tx.merge(cat_meta, on="category_id", how="left", validate="many_to_one")
    tx["eligible"] = tx["eligible"].astype("bool")

    # 3.5 Отделяем возвраты от покупок
    n_zero_after_err = int((tx["amount_rub"] == 0).sum())
    tx["tx_type"] = np.where(
        tx["amount_rub"] > 0,
        "purchase",
        np.where(tx["amount_rub"] < 0, "refund", "zero"),
    )
    tx["is_return"] = tx["amount_rub"] < 0
    tx["spend_rub"] = np.where(tx["amount_rub"] > 0, tx["amount_rub"], 0.0)
    tx["refund_rub"] = np.where(tx["amount_rub"] < 0, -tx["amount_rub"], 0.0)

    # Расчёт чистого бюджета (без error) для справки
    t0_clean = tx[
        (tx["month_index"] <= 12)
        & (tx["amount_rub"] > 0)
        & (tx["eligible"])
    ]
    organic_3m_clean = horizon * float(t0_clean["amount_rub"].sum() / 12.0)
    budget_clean = share * organic_3m_clean

    # 3.6 Оптимизация типов (денежные колонки оставляем в float64 ради точности до копейки)
    for col in ["tx_id", "user_id", "card_index", "merchant_id", "mcc", "category_id"]:
        tx[col] = safe_downcast_int(tx[col])

    for col in ["channel", "merchant_city", "region", "category_name", "category_slug", "year_month", "tx_type"]:
        tx[col] = tx[col].astype("category")

    # 4. Сохранение в Parquet (compression="snappy" даёт максимальную скорость чтения)
    print("4/5 Сохранение Parquet и budget_summary.json...")

    clean_path = OUT_DIR / "transactions_clean.parquet"
    purchases_path = OUT_DIR / "transactions_purchases.parquet"
    refunds_path = OUT_DIR / "transactions_refunds.parquet"
    s0_path = OUT_DIR / "s0_official.parquet"
    budget_path = OUT_DIR / "budget_summary.json"

    tx.to_parquet(clean_path, index=False, compression="snappy")

    # Отдельные файлы для покупок и возвратов (без нулевых строк)
    tx[tx["tx_type"] == "purchase"].to_parquet(purchases_path, index=False, compression="snappy")
    tx[tx["tx_type"] == "refund"].to_parquet(refunds_path, index=False, compression="snappy")
    s0_off.to_parquet(s0_path, index=False, compression="snappy")

    n_purchases = int((tx["tx_type"] == "purchase").sum())
    n_refunds = int((tx["tx_type"] == "refund").sum())

    budget_summary = {
        "official_budget_rub": round(budget_off, 2),
        "official_budget_rub_exact": budget_off,
        "official_organic_3m_spend_rub": round(organic_3m_off, 2),
        "clean_budget_rub": round(budget_clean, 2),
        "clean_budget_rub_exact": budget_clean,
        "clean_organic_3m_spend_rub": round(organic_3m_clean, 2),
        "budget_diff_clean_minus_official_rub": round(budget_clean - budget_off, 2),
        "budget_share": share,
        "evaluation_horizon_months": horizon,
        "row_stats": {
            "raw_rows": raw_rows,
            "removed_error_rows": n_errors,
            "clean_total_rows": len(tx),
            "clean_purchases": n_purchases,
            "clean_refunds": n_refunds,
            "clean_zero_amount": n_zero_after_err,
        },
    }
    budget_path.write_text(json.dumps(budget_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. Замер скорости чтения Parquet и итоговый отчёт
    print("5/5 Проверка скорости чтения...")
    t_read = time.perf_counter()
    _ = pd.read_parquet(clean_path)
    read_sec = time.perf_counter() - t_read

    csv_mb = tx_path.stat().st_size / (1024 ** 2)
    pq_mb = clean_path.stat().st_size / (1024 ** 2)

    print("\n================ ГОТОВО ================")
    print(f"Общее время работы скрипта: {time.perf_counter() - t_start:.2f} сек")
    print(f"Размер transactions.csv:           {csv_mb:.1f} МБ")
    print(f"Размер transactions_clean.parquet: {pq_mb:.1f} МБ (чтение: {read_sec:.2f} сек)")
    print(f"Строк: сырых {raw_rows:,} -> чистых {len(tx):,} (удалено ошибок: {n_errors:,})")
    print(f"  покупки: {n_purchases:,} | возвраты: {n_refunds:,} | нулевые: {n_zero_after_err:,}")
    print("----------------------------------------")
    print(f"ГЛАВНАЯ ЦИФРА — ОФИЦИАЛЬНЫЙ БЮДЖЕТ (check_submission.py): {budget_off:,.2f} руб.")
    print(f"Чистый бюджет (без error, для справки):                   {budget_clean:,.2f} руб.")
    print(f"Файлы сохранены в: {OUT_DIR}")


if __name__ == "__main__":
    main()