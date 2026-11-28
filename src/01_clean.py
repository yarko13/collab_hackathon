import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Скрипт лежит в src/, поэтому корень проекта на уровень выше
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
PROCESSED_DIR = DATA_DIR / "processed"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def find_file(filename: str) -> Path:
    """Ищет исходный файл в data/raw/, data/, корне проекта, затем рекурсивно."""
    for path in (RAW_DIR / filename, DATA_DIR / filename, BASE_DIR / filename):
        if path.is_file():
            return path
    for path in BASE_DIR.rglob(filename):
        if path.is_file() and ".venv" not in path.parts and ".git" not in path.parts:
            return path
    raise FileNotFoundError(
        f"Файл {filename} не найден внутри {BASE_DIR}. "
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


def clean_users_table() -> pd.DataFrame:
    """Очищает users.csv и сохраняет data/clean/users.parquet."""
    raw_path = find_file("users.csv")
    print(f"[users] Загрузка {raw_path.relative_to(BASE_DIR)}...")
    df = pd.read_csv(raw_path, sep=";")

    # 1. Проверка и удаление дублей по user_id
    before = len(df)
    df = df.drop_duplicates(subset=["user_id"], keep="first").copy()
    df["user_id"] = df["user_id"].astype("int32")
    print(f"[users] Строк: {before} -> {len(df)} (дублей удалено: {before - len(df)})")

    # 2. Пол -> строго Female / Male
    g = df["gender"].astype(str).str.strip().str.lower()
    df["gender"] = g.map({"female": "Female", "f": "Female", "male": "Male", "m": "Male"})

    # 3. Строковые поля -> без пробелов и лишнего регистра
    str_cols = [
        "education_level",
        "marital_status",
        "housing_type",
        "employment_type",
        "segment",
        "income_kind",
    ]
    for col in str_cols:
        df[col] = df[col].map(lambda x: x.strip().lower() if isinstance(x, str) else np.nan)

    # 4. Города -> приводим регистр, пробелы и синонимы
    city_aliases = {
        "спб": "Санкт-Петербург",
        "санкт-петербург": "Санкт-Петербург",
        "ростов на дону": "Ростов-на-Дону",
        "ростов-на-дону": "Ростов-на-Дону",
        "нижний новгород": "Нижний Новгород",
        "набережные челны": "Набережные Челны",
    }

    def norm_city(val):
        if not isinstance(val, str):
            return "unknown"
        s = " ".join(val.strip().split())
        low = s.lower()
        if low in city_aliases:
            return city_aliases[low]
        return "-".join(part.capitalize() for part in s.split("-"))

    df["home_city"] = df["home_city"].map(norm_city)
    df["region"] = df["region"].astype(str).str.strip()

    # 5. Контроль возраста (пересчёт из birth_year при расхождении)
    expected_age = 2025 - df["birth_year"]
    age_mismatch = int((df["age_at_window_end"] != expected_age).sum())
    if age_mismatch > 0:
        df["age_at_window_end"] = expected_age
    print(
        f"[users] Возраст: min={df['age_at_window_end'].min()}, "
        f"max={df['age_at_window_end'].max()}, расхождений с birth_year={age_mismatch}"
    )

    # 6. Заполнение пропусков
    df["income_rub_year"] = df["income_rub_year"].fillna(
        df.groupby(["segment", "employment_type"])["income_rub_year"].transform("median")
    )
    df["income_rub_year"] = df["income_rub_year"].fillna(df["income_rub_year"].median())
    df["children_under18"] = df["children_under18"].fillna(0).astype(int)
    df["has_car"] = (
        df["has_car"]
        .fillna(df.groupby("segment")["has_car"].transform("median"))
        .fillna(0)
        .astype(int)
    )
    for col in ["education_level", "marital_status", "housing_type"]:
        df[col] = df[col].fillna("unknown")

    out_path = CLEAN_DIR / "users.parquet"
    df.to_parquet(out_path, index=False, compression="snappy")
    print(f"[users] Сохранено: {out_path.relative_to(BASE_DIR)} | пропусков осталось: {int(df.isna().sum().sum())}")
    return df


def clean_transactions_table() -> dict:
    """Очищает transactions.csv, сохраняет data/clean/transactions.parquet и считает бюджет."""
    rules_path = find_file("offer_rules.json")
    cats_path = find_file("categories.csv")
    mcc_path = find_file("mcc_catalog.csv")
    tx_path = find_file("transactions.csv")

    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    cats = pd.read_csv(cats_path, sep=";")
    cats["name"] = cats["name"].astype(str).str.strip()
    cats["slug"] = cats["slug"].astype(str).str.strip()
    mcc_cat = pd.read_csv(mcc_path, sep=";").drop_duplicates("mcc").set_index("mcc")["category_id"]

    el_ids = set(cats.loc[cats["eligible"] == 1, "category_id"])
    share = float(rules["budget_share_of_organic_spend"])
    horizon = int(rules["evaluation_horizon_months"])

    print(f"\n[tx] 1/5 Загрузка {tx_path.relative_to(BASE_DIR)}...")
    tx = pd.read_csv(
        tx_path,
        sep=";",
        dtype={"ts": "string", "error": "string"},
        low_memory=False,
    )
    raw_rows = len(tx)

    # Восстанавливаем пропуски category_id через mcc_catalog.csv (если есть)
    missing_cat_before = int(tx["category_id"].isna().sum())
    if missing_cat_before > 0:
        tx["category_id"] = tx["category_id"].fillna(tx["mcc"].map(mcc_cat))
    if tx["category_id"].isna().any():
        raise ValueError("В transactions.csv остались нераспознанные category_id!")
    tx["category_id"] = tx["category_id"].astype("int32")
    tx["user_id"] = tx["user_id"].astype("int32")

    # 2. Официальный расчёт бюджета (1-в-1 как в check_submission.py — до удаления error)
    print("[tx] 2/5 Расчёт точного бюджета (official и clean)...")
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

    organic_3m_off = horizon * float(s0_off["s0"].sum())
    budget_off = share * organic_3m_off

    # 3. Очистка transactions.csv
    print("[tx] 3/5 Очистка: ошибки, даты, утечка будущего, регионы, категории, покупки/возвраты...")

    # 3.1 Убираем строки с ошибками и проверяем, не было ли по ним кэшбэка
    is_error = tx["error"].notna() & (tx["error"].str.strip() != "")
    n_errors = int(is_error.sum())
    error_cashback_rows = int((tx.loc[is_error, "cashback_rub"] > 0).sum()) if "cashback_rub" in tx.columns else 0
    tx = tx.loc[~is_error].drop(columns=["error"]).copy()

    # 3.2 Чиним даты, отсекаем утечку будущего (>= 2025-10-01) и восстанавливаем порядок строк
    tx["ts"] = pd.to_datetime(tx["ts"], format="%Y-%m-%d %H:%M", errors="raise")
    n_future_rows = int((tx["ts"] >= "2025-10-01").sum())
    if n_future_rows > 0:
        tx = tx.loc[tx["ts"] < "2025-10-01"].copy()

    tx["month_index"] = ((tx["ts"].dt.year - 2024) * 12 + tx["ts"].dt.month).astype("int8")
    tx["year_month"] = tx["ts"].dt.strftime("%Y-%m")
    tx = tx.sort_values(["user_id", "ts", "tx_id"], kind="mergesort").reset_index(drop=True)

    # 3.3 Нормализуем строки и заполняем region = "ONLINE" только для онлайн-покупок
    tx["channel"] = tx["channel"].astype(str).str.strip()
    tx["merchant_city"] = tx["merchant_city"].astype(str).str.strip()
    tx["region"] = tx["region"].astype("string").str.strip()
    is_online = tx["merchant_city"].str.upper() == "ONLINE"
    tx.loc[is_online, "region"] = tx.loc[is_online, "region"].fillna("ONLINE")
    n_non_online_missing_region = int((~is_online & tx["region"].isna()).sum())
    tx["region"] = tx["region"].fillna("UNKNOWN")

    # 3.4 Подтягиваем эталонные названия категорий и флаг eligible
    cat_meta = cats[["category_id", "name", "slug", "eligible"]].rename(
        columns={"name": "category_name", "slug": "category_slug"}
    )
    tx = tx.merge(cat_meta, on="category_id", how="left", validate="many_to_one")
    tx["eligible"] = tx["eligible"].astype("bool")

    # 3.5 Отделяем возвраты от покупок флагом is_return (не удаляя их)
    n_zero_after_err = int((tx["amount_rub"] == 0).sum())
    tx["tx_type"] = np.where(
        tx["amount_rub"] > 0,
        "purchase",
        np.where(tx["amount_rub"] < 0, "refund", "zero"),
    )
    tx["is_return"] = (tx["amount_rub"] < 0).astype("bool")
    tx["spend_rub"] = np.where(tx["amount_rub"] > 0, tx["amount_rub"], 0.0)
    tx["refund_rub"] = np.where(tx["amount_rub"] < 0, -tx["amount_rub"], 0.0)

    # Расчёт чистого бюджета (без error) для справки
    t0_clean = tx[
        (tx["month_index"] <= 12)
        & (tx["amount_rub"] > 0)
        & (~tx["is_return"])
        & (tx["eligible"])
    ]
    organic_3m_clean = horizon * float(t0_clean["amount_rub"].sum() / 12.0)
    budget_clean = share * organic_3m_clean

    # 3.6 Оптимизация типов (user_id и category_id оставляем int32 для безопасных merge)
    for col in ["tx_id", "card_index", "merchant_id", "mcc"]:
        tx[col] = safe_downcast_int(tx[col])

    for col in [
        "channel",
        "merchant_city",
        "region",
        "category_name",
        "category_slug",
        "year_month",
        "tx_type",
    ]:
        tx[col] = tx[col].astype("category")

    # 4. Сохранение чистых транзакций в data/clean/ и сводки бюджета в data/processed/
    print("[tx] 4/5 Сохранение data/clean/transactions.parquet и сводки бюджета...")
    clean_tx_path = CLEAN_DIR / "transactions.parquet"
    s0_path = PROCESSED_DIR / "s0_official.parquet"
    budget_path = PROCESSED_DIR / "budget_summary.json"

    tx.to_parquet(clean_tx_path, index=False, compression="snappy")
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
            "error_rows_with_cashback": error_cashback_rows,
            "removed_future_rows": n_future_rows,
            "missing_category_id_restored": missing_cat_before,
            "non_online_missing_region": n_non_online_missing_region,
            "clean_total_rows": len(tx),
            "clean_purchases": n_purchases,
            "clean_refunds": n_refunds,
            "clean_zero_amount": n_zero_after_err,
        },
    }
    budget_path.write_text(json.dumps(budget_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. Замер скорости чтения Parquet
    print("[tx] 5/5 Проверка скорости чтения...")
    t_read = time.perf_counter()
    _ = pd.read_parquet(clean_tx_path)
    read_sec = time.perf_counter() - t_read

    csv_mb = tx_path.stat().st_size / (1024 ** 2)
    pq_mb = clean_tx_path.stat().st_size / (1024 ** 2)

    print(f"[tx] Размер transactions.csv:     {csv_mb:.1f} МБ")
    print(f"[tx] Размер transactions.parquet: {pq_mb:.1f} МБ (чтение: {read_sec:.2f} сек)")
    print(f"[tx] Строк: сырых {raw_rows:,} -> чистых {len(tx):,} (ошибок: {n_errors:,}, будущего: {n_future_rows:,})")
    print(f"[tx]   покупки: {n_purchases:,} | возвраты: {n_refunds:,} | нулевые: {n_zero_after_err:,}")
    print(f"[tx] ОФИЦИАЛЬНЫЙ БЮДЖЕТ (check_submission.py): {budget_off:,.2f} руб.")
    print(f"[tx] Чистый бюджет (без error, для справки):  {budget_clean:,.2f} руб.")
    return budget_summary


def main() -> None:
    t_start = time.perf_counter()
    clean_users_table()
    clean_transactions_table()
    print("\n================ ГОТОВО ================")
    print(f"Общее время очистки: {time.perf_counter() - t_start:.2f} сек")
    print(f"Чистые файлы: {CLEAN_DIR / 'users.parquet'} и {CLEAN_DIR / 'transactions.parquet'}")


if __name__ == "__main__":
    main()