from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")
CLEAN_DIR.mkdir(parents=True, exist_ok=True)


def clean_users_table(raw_path: Path = RAW_DIR / "users.csv") -> pd.DataFrame:
    df = pd.read_csv(raw_path, sep=";")

    # 1. Проверка и удаление дублей по user_id (на всякий случай)
    before = len(df)
    df = df.drop_duplicates(subset=["user_id"], keep="first").copy()
    print(f"[users] Строк: {before} -> {len(df)} (дублей удалено: {before - len(df)})")

    # 2. Пол -> строго Female / Male
    g = df["gender"].astype(str).str.strip().str.lower()
    df["gender"] = g.map({"female": "Female", "f": "Female", "male": "Male", "m": "Male"})

    # 3. Строковые поля -> без пробелов и лишнего регистра
    for col in ["education_level", "marital_status", "housing_type", "employment_type", "segment", "income_kind"]:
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

    # 5. Контроль возраста (пересчёт из birth_year, если вдруг разъедется, и лог границ)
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
    df.to_parquet(out_path, index=False)
    print(f"[users] Сохранено: {out_path} | пропусков осталось: {int(df.isna().sum().sum())}")
    return df


if __name__ == "__main__":
    clean_users_table()