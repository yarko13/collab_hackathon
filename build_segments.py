from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Черновик: 100_000 строк. Для финального расчёта по всем 3 млн поставь None
SAMPLE_ROWS: Optional[int] = 100_000


def clean_users(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "users.csv", sep=";")

    # 1. Пол -> строго Female / Male
    g = df["gender"].astype(str).str.strip().str.lower()
    df["gender"] = g.map({"female": "Female", "f": "Female", "male": "Male", "m": "Male"})
    df["is_female"] = (df["gender"] == "Female").astype(int)

    # 2. Строковые категории -> чистим пробелы и регистр
    for col in ["education_level", "marital_status", "housing_type", "employment_type", "segment"]:
        df[col] = df[col].map(lambda x: x.strip().lower() if isinstance(x, str) else np.nan)

    # 3. Города -> нормализуем регистр, пробелы и синонимы
    city_aliases = {
        "спб": "Санкт-Петербург",
        "санкт-петербург": "Санкт-Петербург",
        "ростов на дону": "Ростов-на-Дону",
        "ростов-на-дону": "Ростов-на-Дону",
        "нижний новгород": "Нижний Новгород",
        "набережные челны": "Набережные Челны",
    }

    def norm_city(x):
        if not isinstance(x, str):
            return "unknown"
        s = " ".join(x.strip().split())
        low = s.lower()
        if low in city_aliases:
            return city_aliases[low]
        return "-".join(part.capitalize() for part in s.split("-"))

    df["home_city"] = df["home_city"].map(norm_city)
    df["is_capital"] = df["home_city"].isin(["Москва", "Санкт-Петербург"]).astype(int)

    # 4. Заполнение пропусков (доход — медианой внутри сегмента и типа занятости)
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

    # 5. Производные анкетные признаки
    df["debt_to_income"] = (df["total_debt_rub"] / df["income_rub_year"].clip(lower=1.0)).clip(upper=5.0)
    df["bank_tenure_years"] = (2025 - df["client_since_year"]).clip(lower=0)
    df["is_married"] = (df["marital_status"] == "married").astype(int)
    df["is_pensioner"] = (df["employment_type"] == "pensioner").astype(int)
    df["segment_ord"] = df["segment"].map({"mass": 0, "affluent": 1, "premium": 2}).fillna(0)

    return df


def build_card_features(raw_dir: Path) -> pd.DataFrame:
    cards = pd.read_csv(raw_dir / "cards.csv", sep=";")
    cards["card_type_clean"] = cards["card_type"].astype(str).str.strip().str.lower()
    cards["is_credit"] = (cards["card_type_clean"] == "credit").astype(int)
    cards["is_debit"] = (cards["card_type_clean"] == "debit").astype(int)

    agg = cards.groupby("user_id", as_index=False).agg(
        actual_cards_count=("card_index", "count"),
        has_credit_card=("is_credit", "max"),
        credit_cards_count=("is_credit", "sum"),
        total_credit_limit=("credit_limit_rub", "sum"),
    )
    agg["total_credit_limit"] = agg["total_credit_limit"].fillna(0.0)
    return agg


def build_tx_features_2024(
    raw_dir: Path,
    sample_rows: Optional[int] = 100_000,
    top_n_categories: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Считает поведенческие признаки строго по 2024 году (без акций) +
    сохраняет органическую базу 2024 по (user_id, category_id) для расчёта бюджета.
    """
    tx_path = raw_dir / "transactions.csv"
    usecols = ["user_id", "ts", "amount_rub", "error", "channel", "category_id"]

    # Определяем разделитель автоматически (; или ,)
    with open(tx_path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    sep = ";" if ";" in header else ","

    def process_chunk(chunk: pd.DataFrame):
        # Парсинг даты и отбор только 2024 года
        chunk["ts"] = pd.to_datetime(chunk["ts"], errors="coerce")
        chunk = chunk[chunk["ts"].dt.year == 2024].copy()
        if chunk.empty:
            return None

        # Убираем ошибочные операции
        no_err = chunk["error"].isna() | (chunk["error"].astype(str).str.strip().isin(["", "nan", "None"]))
        chunk = chunk[no_err].copy()
        if chunk.empty:
            return None

        # На случай если в amount_rub попались строки с запятой
        if chunk["amount_rub"].dtype == "object":
            chunk["amount_rub"] = pd.to_numeric(
                chunk["amount_rub"].astype(str).str.replace(",", ".", regex=False),
                errors="coerce",
            )
        chunk = chunk.dropna(subset=["amount_rub", "category_id"])
        chunk["category_id"] = chunk["category_id"].astype(int)

        chunk["ym"] = chunk["ts"].dt.strftime("%Y-%m")
        chunk["is_weekend"] = (chunk["ts"].dt.dayofweek >= 5).astype(int)
        ch = chunk["channel"].astype(str).str.strip().str.lower()
        chunk["is_online"] = (ch == "online").astype(int)
        chunk["is_nfc"] = (ch == "nfc").astype(int)
        chunk["is_refund"] = (chunk["amount_rub"] < 0).astype(int)

        refund_part = chunk.groupby("user_id", as_index=False).agg(
            all_valid_tx=("is_refund", "count"),
            refund_tx=("is_refund", "sum"),
        )

        pos = chunk[chunk["amount_rub"] > 0]
        if pos.empty:
            return refund_part, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

        user_part = pos.groupby("user_id", as_index=False).agg(
            total_spend_2024=("amount_rub", "sum"),
            tx_count=("amount_rub", "count"),
            online_tx=("is_online", "sum"),
            nfc_tx=("is_nfc", "sum"),
            weekend_tx=("is_weekend", "sum"),
        )
        ym_part = pos.groupby(["user_id", "ym"], as_index=False)["amount_rub"].sum()
        cat_part = pos.groupby(["user_id", "category_id"], as_index=False)["amount_rub"].sum()

        return refund_part, user_part, ym_part, cat_part

    refund_parts, user_parts, ym_parts, cat_parts = [], [], [], []

    if sample_rows is not None:
        df_chunk = pd.read_csv(tx_path, sep=sep, usecols=usecols, nrows=sample_rows)
        res = process_chunk(df_chunk)
        if res is not None:
            refund_parts.append(res[0])
            user_parts.append(res[1])
            ym_parts.append(res[2])
            cat_parts.append(res[3])
    else:
        for df_chunk in pd.read_csv(tx_path, sep=sep, usecols=usecols, chunksize=500_000):
            res = process_chunk(df_chunk)
            if res is not None:
                refund_parts.append(res[0])
                user_parts.append(res[1])
                ym_parts.append(res[2])
                cat_parts.append(res[3])

    if not user_parts or all(p.empty for p in user_parts):
        raise ValueError("В выбранных строках transactions.csv не нашлось валидных покупок за 2024 год!")

    # Сводим агрегаты по чанкам
    refunds = pd.concat(refund_parts, ignore_index=True).groupby("user_id", as_index=False).sum()
    refunds["refund_rate"] = refunds["refund_tx"] / refunds["all_valid_tx"].clip(lower=1)

    user_tx = pd.concat(user_parts, ignore_index=True).groupby("user_id", as_index=False).sum()
    ym_df = pd.concat(ym_parts, ignore_index=True).groupby(["user_id", "ym"], as_index=False)["amount_rub"].sum()
    cat_df = pd.concat(cat_parts, ignore_index=True).groupby(["user_id", "category_id"], as_index=False)["amount_rub"].sum()

    observed_months = max(ym_df["ym"].nunique(), 1)
    print(f"[ETL] Охвачено месяцев 2024: {observed_months}, клиентов с транзакциями: {user_tx['user_id'].nunique()}")

    # Признаки стабильности трат
    ym_stats = ym_df.groupby("user_id", as_index=False).agg(
        active_months=("ym", "nunique"),
        monthly_std=("amount_rub", "std"),
        monthly_mean_active=("amount_rub", "mean"),
    )
    ym_stats["active_months_share"] = ym_stats["active_months"] / observed_months
    ym_stats["spend_cv"] = ym_stats["monthly_std"].fillna(0) / ym_stats["monthly_mean_active"].clip(lower=1.0)

    # Основные RFM-метрики
    user_tx["monthly_spend_mean"] = user_tx["total_spend_2024"] / observed_months
    user_tx["tx_per_month"] = user_tx["tx_count"] / observed_months
    user_tx["avg_check"] = user_tx["total_spend_2024"] / user_tx["tx_count"].clip(lower=1)
    user_tx["online_share"] = user_tx["online_tx"] / user_tx["tx_count"].clip(lower=1)
    user_tx["nfc_share"] = user_tx["nfc_tx"] / user_tx["tx_count"].clip(lower=1)
    user_tx["weekend_share"] = user_tx["weekend_tx"] / user_tx["tx_count"].clip(lower=1)

    # Доли категорий и разнообразие
    cat_div = cat_df.groupby("user_id", as_index=False)["category_id"].nunique().rename(
        columns={"category_id": "cat_diversity"}
    )
    cat_shares = cat_df.merge(user_tx[["user_id", "total_spend_2024"]], on="user_id", how="left")
    cat_shares["cat_share"] = cat_shares["amount_rub"] / cat_shares["total_spend_2024"].clip(lower=1.0)

    top1_share = cat_shares.groupby("user_id", as_index=False)["cat_share"].max().rename(
        columns={"cat_share": "top1_cat_share"}
    )

    top_cats = cat_df.groupby("category_id")["amount_rub"].sum().nlargest(top_n_categories).index.tolist()
    cat_pivot = (
        cat_shares[cat_shares["category_id"].isin(top_cats)]
        .pivot(index="user_id", columns="category_id", values="cat_share")
        .fillna(0.0)
    )
    cat_pivot.columns = [f"share_cat_{int(c)}" for c in cat_pivot.columns]
    cat_pivot = cat_pivot.reset_index()

    # Сохраняем базу 2024 для бюджета (среднее за 12 мес. при полном файле, иначе за observed_months)
    base_2024 = cat_df.copy()
    denom = 12.0 if sample_rows is None else float(observed_months)
    base_2024["monthly_base_rub"] = base_2024["amount_rub"] / denom

    # Собираем всё транзакционное в одну таблицу
    tx_features = user_tx[
        ["user_id", "total_spend_2024", "monthly_spend_mean", "tx_per_month",
         "avg_check", "online_share", "nfc_share", "weekend_share"]
    ]
    for part in [ym_stats[["user_id", "active_months_share", "spend_cv"]],
                 refunds[["user_id", "refund_rate"]], cat_div, top1_share, cat_pivot]:
        tx_features = tx_features.merge(part, on="user_id", how="left")

    return tx_features, base_2024[["user_id", "category_id", "monthly_base_rub"]]


def segment_clients(clean_df: pd.DataFrame, k_range=range(4, 9), random_state: int = 42):
    """
    Принимает чистую таблицу клиентов (1 строка = 1 user_id),
    сравнивает KMeans и GMM по Silhouette / Davies-Bouldin и делит на сегменты.
    """
    base_features = [
        # Сколько и как часто тратит (2024)
        "monthly_spend_mean", "tx_per_month", "avg_check", "spend_cv",
        "active_months_share", "online_share", "weekend_share",
        "cat_diversity", "top1_cat_share",
        # Финансовый потенциал и отношения с банком
        "spend_to_income", "income_rub_year", "debt_to_income",
        "credit_score", "has_credit_card", "is_salary_client",
        # Жизненный профиль
        "age_at_window_end", "children_under18", "has_car", "has_pet", "is_capital",
    ]
    cat_share_cols = [c for c in clean_df.columns if c.startswith("share_cat_")]
    feature_cols = [c for c in base_features if c in clean_df.columns] + cat_share_cols

    log_cols = {"monthly_spend_mean", "tx_per_month", "avg_check", "income_rub_year", "total_credit_limit"}

    X = clean_df[feature_cols].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)
        if col in log_cols:
            X[col] = np.log1p(X[col].clip(lower=0.0))

    X_scaled = RobustScaler().fit_transform(X)

    results = []
    best = {"score": -1.0, "method": "kmeans", "k": 5, "labels": None}

    for method in ["kmeans", "gmm"]:
        for k in k_range:
            if method == "kmeans":
                labels = KMeans(n_clusters=k, random_state=random_state, n_init=25).fit_predict(X_scaled)
            else:
                labels = GaussianMixture(n_components=k, random_state=random_state, n_init=5).fit_predict(X_scaled)

            sil = silhouette_score(X_scaled, labels)
            db = davies_bouldin_score(X_scaled, labels)
            min_cluster_size = int(pd.Series(labels).value_counts().min())
            results.append({
                "method": method, "k": k,
                "silhouette": round(sil, 4),
                "davies_bouldin": round(db, 4),
                "min_cluster_size": min_cluster_size,
            })

            # Выбираем лучший вариант, где нет микрокластеров (< 40 человек)
            if min_cluster_size >= 40 and sil > best["score"]:
                best = {"score": sil, "method": method, "k": k, "labels": labels}

    metrics_df = pd.DataFrame(results).sort_values(["method", "k"])
    out = clean_df.copy()
    out["segment_id"] = best["labels"]

    # Портрет каждого сегмента (медианы — чтобы не искажали выбросы)
    profile_cols = [
        c for c in [
            "monthly_spend_mean", "tx_per_month", "avg_check",
            "income_rub_year", "spend_to_income", "online_share",
            "cat_diversity", "age_at_window_end", "has_car",
            "children_under18", "has_credit_card", "is_salary_client",
        ] if c in out.columns
    ]
    profile = out.groupby("segment_id").agg(
        users_count=("user_id", "count"),
        **{col: (col, "median") for col in profile_cols},
    ).reset_index()
    profile["users_share_pct"] = (profile["users_count"] / len(out) * 100).round(1)

    print(f"\n[SEGMENTATION] Лучшая модель: {best['method']} (k={best['k']}, silhouette={best['score']:.4f})")
    return out, profile, metrics_df


def main():
    users = clean_users(RAW_DIR)
    cards = build_card_features(RAW_DIR)
    tx_feats, base_2024 = build_tx_features_2024(RAW_DIR, sample_rows=SAMPLE_ROWS)

    # Единая чистая витрина клиентов
    clean_df = users.merge(cards, on="user_id", how="left").merge(tx_feats, on="user_id", how="left")

    # Заполняем нулями тех, кто не попал в первые 100k строк (на полном файле таких почти не будет)
    tx_zero_cols = [c for c in tx_feats.columns if c != "user_id"] + [
        "actual_cards_count", "has_credit_card", "credit_cards_count", "total_credit_limit"
    ]
    for col in tx_zero_cols:
        if col in clean_df.columns:
            clean_df[col] = clean_df[col].fillna(0.0)

    clean_df["spend_to_income"] = (
        (clean_df["monthly_spend_mean"] * 12.0) / clean_df["income_rub_year"].clip(lower=1.0)
    ).clip(upper=3.0)

    # Сохраняем чистую таблицу и базу 2024
    clean_df.to_parquet(OUT_DIR / "clean_users_features.parquet", index=False)
    base_2024.to_parquet(OUT_DIR / "base_2024_user_cat.parquet", index=False)

    # Сегментируем
    segmented_df, profile, metrics = segment_clients(clean_df)
    segmented_df.to_parquet(OUT_DIR / "user_segments.parquet", index=False)
    profile.to_csv(OUT_DIR / "segment_profile.csv", sep=";", index=False)
    metrics.to_csv(OUT_DIR / "clustering_metrics.csv", sep=";", index=False)

    print("\n=== МЕТРИКИ ПОДБОРА K ===")
    print(metrics.to_string(index=False))
    print("\n=== ПОРТРЕТ СЕГМЕНТОВ ===")
    print(profile.round(2).to_string(index=False))


if __name__ == "__main__":
    main()