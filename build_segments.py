from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _read_csv_auto(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    sep = ";" if ";" in header else ","
    return pd.read_csv(path, sep=sep)


def clean_users(raw_dir: Path) -> pd.DataFrame:
    df = _read_csv_auto(raw_dir / "users.csv")

    g = df["gender"].astype(str).str.strip().str.lower()
    df["gender"] = g.map({"female": "Female", "f": "Female", "male": "Male", "m": "Male"})
    df["is_female"] = (df["gender"] == "Female").astype(int)

    for col in ["education_level", "marital_status", "housing_type", "employment_type", "segment"]:
        df[col] = df[col].map(lambda x: x.strip().lower() if isinstance(x, str) else np.nan)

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

    df["debt_to_income"] = (df["total_debt_rub"] / df["income_rub_year"].clip(lower=1.0)).clip(upper=5.0)
    df["bank_tenure_years"] = (2025 - df["client_since_year"]).clip(lower=0)
    df["is_married"] = (df["marital_status"] == "married").astype(int)
    df["is_pensioner"] = (df["employment_type"] == "pensioner").astype(int)
    df["segment_ord"] = df["segment"].map({"mass": 0, "affluent": 1, "premium": 2}).fillna(0)
    return df


def build_card_features(raw_dir: Path) -> pd.DataFrame:
    cards = _read_csv_auto(raw_dir / "cards.csv")
    cards["card_type_clean"] = cards["card_type"].astype(str).str.strip().str.lower()
    cards["is_credit"] = (cards["card_type_clean"] == "credit").astype(int)

    agg = cards.groupby("user_id", as_index=False).agg(
        actual_cards_count=("card_index", "count"),
        has_credit_card=("is_credit", "max"),
        credit_cards_count=("is_credit", "sum"),
        total_credit_limit=("credit_limit_rub", "sum"),
    )
    agg["total_credit_limit"] = agg["total_credit_limit"].fillna(0.0)
    return agg


def build_tx_features_from_clean_parquet(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tx_path = processed_dir / "transactions_clean.parquet"
    avail_cols = pq.read_schema(tx_path).names
    wanted = ["user_id", "ts", "amount_rub", "cashback_rub", "error", "channel", "category_id"]
    usecols = [c for c in wanted if c in avail_cols]

    print(f"[ETL] Читаем {tx_path.name}, колонки: {usecols}")
    tx = pd.read_parquet(tx_path, columns=usecols)

    # На случай если error ещё осталась в файле
    if "error" in tx.columns:
        no_err = tx["error"].isna() | (tx["error"].astype(str).str.strip().isin(["", "nan", "None"]))
        tx = tx[no_err].copy()

    if not pd.api.types.is_datetime64_any_dtype(tx["ts"]):
        tx["ts"] = pd.to_datetime(tx["ts"], errors="coerce")

    tx = tx.dropna(subset=["ts", "amount_rub", "category_id"]).copy()
    tx["category_id"] = tx["category_id"].astype(int)
    tx["year"] = tx["ts"].dt.year
    tx["ym"] = tx["ts"].dt.strftime("%Y-%m")

    # 1. Сохраняем помесячную витрину 2024–2025 для расчёта uplift на следующем шаге
    pos_all = tx[tx["amount_rub"] > 0]
    agg_spec = {"spend_rub": ("amount_rub", "sum"), "tx_count": ("amount_rub", "count")}
    if "cashback_rub" in pos_all.columns:
        agg_spec["cashback_rub"] = ("cashback_rub", "sum")
    monthly_agg = pos_all.groupby(["user_id", "ym", "category_id"], as_index=False).agg(**agg_spec)
    monthly_agg.to_parquet(processed_dir / "monthly_user_cat_agg.parquet", index=False)
    print(f"[ETL] Сохранена витрина monthly_user_cat_agg.parquet: {len(monthly_agg):,} строк")

    # 2. Строго 2024 год для чистых поведенческих признаков сегментации (без утечки акций 2025)
    tx24 = tx[tx["year"] == 2024].copy()
    tx24["is_weekend"] = (tx24["ts"].dt.dayofweek >= 5).astype(int)
    if "channel" in tx24.columns:
        ch = tx24["channel"].astype(str).str.strip().str.lower()
        tx24["is_online"] = (ch == "online").astype(int)
        tx24["is_nfc"] = (ch == "nfc").astype(int)
    else:
        tx24["is_online"] = 0
        tx24["is_nfc"] = 0

    # Возвраты: либо из отрицательных сумм в transactions_clean, либо из transactions_refunds.parquet
    neg_count = int((tx24["amount_rub"] < 0).sum())
    if neg_count > 0:
        tx24["is_refund"] = (tx24["amount_rub"] < 0).astype(int)
        refunds = tx24.groupby("user_id", as_index=False).agg(
            all_tx=("is_refund", "count"),
            refund_tx=("is_refund", "sum"),
        )
        refunds["refund_rate"] = refunds["refund_tx"] / refunds["all_tx"].clip(lower=1)
    elif (processed_dir / "transactions_refunds.parquet").exists():
        ref_df = pd.read_parquet(processed_dir / "transactions_refunds.parquet", columns=["user_id", "ts"])
        if not pd.api.types.is_datetime64_any_dtype(ref_df["ts"]):
            ref_df["ts"] = pd.to_datetime(ref_df["ts"], errors="coerce")
        ref24 = ref_df[ref_df["ts"].dt.year == 2024].groupby("user_id", as_index=False).size().rename(
            columns={"size": "refund_tx"}
        )
        pos_cnt = tx24[tx24["amount_rub"] > 0].groupby("user_id", as_index=False).size().rename(
            columns={"size": "pos_tx"}
        )
        refunds = pos_cnt.merge(ref24, on="user_id", how="left").fillna({"refund_tx": 0})
        refunds["refund_rate"] = refunds["refund_tx"] / (refunds["pos_tx"] + refunds["refund_tx"]).clip(lower=1)
    else:
        refunds = pd.DataFrame({"user_id": tx24["user_id"].unique(), "refund_rate": 0.0})

    pos = tx24[tx24["amount_rub"] > 0]
    observed_months = max(pos["ym"].nunique(), 1)
    print(f"[ETL] 2024 год: месяцев={observed_months}, клиентов={pos['user_id'].nunique()}, покупок={len(pos):,}")

    # Стабильность трат по месяцам
    ym_df = pos.groupby(["user_id", "ym"], as_index=False)["amount_rub"].sum()
    ym_stats = ym_df.groupby("user_id", as_index=False).agg(
        active_months=("ym", "nunique"),
        monthly_std=("amount_rub", "std"),
        monthly_mean_active=("amount_rub", "mean"),
    )
    ym_stats["active_months_share"] = ym_stats["active_months"] / 12.0
    ym_stats["spend_cv"] = ym_stats["monthly_std"].fillna(0) / ym_stats["monthly_mean_active"].clip(lower=1.0)

    # Основные RFM-метрики
    user_tx = pos.groupby("user_id", as_index=False).agg(
        total_spend_2024=("amount_rub", "sum"),
        tx_count=("amount_rub", "count"),
        median_check=("amount_rub", "median"),
        online_share=("is_online", "mean"),
        nfc_share=("is_nfc", "mean"),
        weekend_share=("is_weekend", "mean"),
        cat_diversity=("category_id", "nunique"),
    )
    user_tx["monthly_spend_mean"] = user_tx["total_spend_2024"] / 12.0
    user_tx["tx_per_month"] = user_tx["tx_count"] / 12.0
    user_tx["avg_check"] = user_tx["total_spend_2024"] / user_tx["tx_count"].clip(lower=1)

    # Доли всех категорий (чтобы потом можно было гибко подбирать фичи)
    cat_df = pos.groupby(["user_id", "category_id"], as_index=False)["amount_rub"].sum()
    cat_shares = cat_df.merge(user_tx[["user_id", "total_spend_2024"]], on="user_id", how="left")
    cat_shares["cat_share"] = cat_shares["amount_rub"] / cat_shares["total_spend_2024"].clip(lower=1.0)

    top1_share = cat_shares.groupby("user_id", as_index=False)["cat_share"].max().rename(
        columns={"cat_share": "top1_cat_share"}
    )

    cat_pivot = (
        cat_shares.pivot(index="user_id", columns="category_id", values="cat_share")
        .fillna(0.0)
    )
    cat_pivot.columns = [f"share_cat_{int(c)}" for c in cat_pivot.columns]
    cat_pivot = cat_pivot.reset_index()

    # Индекс энтропии / равномерности трат по категориям (HHI)
    hhi = (
        cat_shares.assign(sq=lambda d: d["cat_share"] ** 2)
        .groupby("user_id", as_index=False)["sq"]
        .sum()
        .rename(columns={"sq": "cat_hhi"})
    )

    tx_features = user_tx
    for part in [
        ym_stats[["user_id", "active_months_share", "spend_cv"]],
        refunds[["user_id", "refund_rate"]],
        top1_share,
        hhi,
        cat_pivot,
    ]:
        tx_features = tx_features.merge(part, on="user_id", how="left")

    base_2024 = cat_df.assign(monthly_base_rub=lambda d: d["amount_rub"] / 12.0)[
        ["user_id", "category_id", "monthly_base_rub"]
    ]
    return tx_features, base_2024


def segment_clients(clean_df: pd.DataFrame, k_range=range(4, 9), random_state: int = 42):
    # Ядро поведенческих и финансовых признаков (без лишнего шума)
    base_features = [
        "monthly_spend_mean", "tx_per_month", "avg_check", "spend_cv",
        "online_share", "weekend_share", "cat_hhi",
        "spend_to_income", "income_rub_year", "debt_to_income",
        "has_credit_card", "is_salary_client",
        "age_at_window_end", "children_under18", "has_car", "is_capital",
    ]
    # Берём топ-6 самых весомых категорий по средней доле в кошельке
    all_cat_cols = [c for c in clean_df.columns if c.startswith("share_cat_")]
    top_cat_cols = clean_df[all_cat_cols].mean().nlargest(6).index.tolist()
    feature_cols = [c for c in base_features if c in clean_df.columns] + top_cat_cols

    log_cols = {"monthly_spend_mean", "tx_per_month", "avg_check", "income_rub_year"}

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
                labels = KMeans(n_clusters=k, random_state=random_state, n_init=30).fit_predict(X_scaled)
            else:
                labels = GaussianMixture(n_components=k, random_state=random_state, n_init=5).fit_predict(X_scaled)

            sil = silhouette_score(X_scaled, labels)
            db = davies_bouldin_score(X_scaled, labels)
            min_size = int(pd.Series(labels).value_counts().min())
            results.append({
                "method": method, "k": k,
                "silhouette": round(sil, 4),
                "davies_bouldin": round(db, 4),
                "min_cluster_size": min_size,
            })

            if min_size >= 60 and sil > best["score"]:
                best = {"score": sil, "method": method, "k": k, "labels": labels}

    metrics_df = pd.DataFrame(results).sort_values(["method", "k"])
    out = clean_df.copy()
    out["segment_id"] = best["labels"]

    profile_cols = [
        "monthly_spend_mean", "tx_per_month", "avg_check",
        "income_rub_year", "spend_to_income", "online_share",
        "weekend_share", "age_at_window_end", "has_car",
        "children_under18", "has_credit_card", "is_salary_client",
    ]
    profile = out.groupby("segment_id").agg(
        users_count=("user_id", "count"),
        **{col: (col, "median") for col in profile_cols if col in out.columns},
    ).reset_index()
    profile["users_share_pct"] = (profile["users_count"] / len(out) * 100).round(1)

    print(f"\n[SEGMENTATION] Лучшая модель: {best['method']} (k={best['k']}, silhouette={best['score']:.4f})")
    return out, profile, metrics_df


def main():
    users = clean_users(RAW_DIR)
    cards = build_card_features(RAW_DIR)
    tx_feats, base_2024 = build_tx_features_from_clean_parquet(OUT_DIR)

    clean_df = users.merge(cards, on="user_id", how="left").merge(tx_feats, on="user_id", how="left")
    zero_cols = [c for c in tx_feats.columns if c != "user_id"] + [
        "actual_cards_count", "has_credit_card", "credit_cards_count", "total_credit_limit"
    ]
    for col in zero_cols:
        if col in clean_df.columns:
            clean_df[col] = clean_df[col].fillna(0.0)

    clean_df["spend_to_income"] = (
        (clean_df["monthly_spend_mean"] * 12.0) / clean_df["income_rub_year"].clip(lower=1.0)
    ).clip(upper=3.0)

    clean_df.to_parquet(OUT_DIR / "clean_users_features.parquet", index=False)
    base_2024.to_parquet(OUT_DIR / "base_2024_user_cat.parquet", index=False)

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