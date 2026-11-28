from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score

ROOT_DIR = Path(__file__).resolve().parent
RAW_DIR = ROOT_DIR / "data" / "raw"
OUT_DIR = ROOT_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Настройки выбора итоговой модели для выгрузки:
# На слот 12:55 — фиксируем K-Means (5–6 групп) со StandardScaler по ТЗ.
# В 13:00–13:20 можно поставить TARGET_METHOD = None и TARGET_K_RANGE = (4, 5, 6, 7, 8),
# чтобы автоматически выбрать лучший вариант между K-Means и GMM.
TARGET_METHOD = "kmeans"       # "kmeans", "gmm" или None (лучший из всех)
TARGET_SCALER = "standard"     # "standard" или "robust"
TARGET_K_RANGE = (5, 6)        # допустимые k для итоговой выгрузки
MIN_CLUSTER_SIZE = 60          # минимальный адекватный размер кластера (~4% от 1535)


def _read_csv_auto(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    sep = ";" if ";" in header else ","
    return pd.read_csv(path, sep=sep)


def load_or_clean_users(raw_dir: Path, processed_dir: Path) -> pd.DataFrame:
    """Берёт users.parquet от Ани (data/clean или data/processed); иначе чистит data/raw/users.csv."""
    for users_pq in (ROOT_DIR / "data" / "clean" / "users.parquet", processed_dir / "users.parquet"):
        if users_pq.exists():
            print(f"[ETL] Загружен готовый {users_pq.relative_to(ROOT_DIR)}")
            df = pd.read_parquet(users_pq)
            break
    else:
        print("[ETL] users.parquet не найден — чистим data/raw/users.csv")
        df = _read_csv_auto(raw_dir / "users.csv")


    g = df["gender"].astype(str).str.strip().str.lower()
    df["gender"] = g.map({"female": "Female", "f": "Female", "male": "Male", "m": "Male"}).fillna("Unknown")
    df["is_female"] = (df["gender"] == "Female").astype(int)

    for col in ["education_level", "marital_status", "housing_type", "employment_type", "segment"]:
        if col in df.columns:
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

    if "home_city" in df.columns:
        df["home_city"] = df["home_city"].map(norm_city)
        df["is_capital"] = df["home_city"].isin(["Москва", "Санкт-Петербург"]).astype(int)
    else:
        df["is_capital"] = 0

    df["income_rub_year"] = pd.to_numeric(df["income_rub_year"], errors="coerce")
    if {"segment", "employment_type"}.issubset(df.columns):
        df["income_rub_year"] = df["income_rub_year"].fillna(
            df.groupby(["segment", "employment_type"])["income_rub_year"].transform("median")
        )
    df["income_rub_year"] = df["income_rub_year"].fillna(df["income_rub_year"].median())

    df["children_under18"] = pd.to_numeric(df["children_under18"], errors="coerce").fillna(0).astype(int)
    df["has_car"] = pd.to_numeric(df["has_car"], errors="coerce")
    if "segment" in df.columns:
        df["has_car"] = df["has_car"].fillna(df.groupby("segment")["has_car"].transform("median"))
    df["has_car"] = df["has_car"].fillna(0).round().astype(int)

    for col in ["education_level", "marital_status", "housing_type", "employment_type", "segment"]:
        if col in df.columns:
            df[col] = df[col].fillna("unknown")

    df["total_debt_rub"] = pd.to_numeric(df["total_debt_rub"], errors="coerce").fillna(0.0)
    df["debt_to_income"] = (df["total_debt_rub"] / df["income_rub_year"].clip(lower=1.0)).clip(upper=5.0)
    df["bank_tenure_years"] = (2025 - pd.to_numeric(df["client_since_year"], errors="coerce").fillna(2025)).clip(lower=0)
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


def build_tx_features(processed_dir: Path, cats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tx_path = processed_dir / "transactions_clean.parquet"
    if not tx_path.exists():
        tx_path = processed_dir / "transactions.parquet"
    if not tx_path.exists():
        raise FileNotFoundError(
            f"Не найден ни transactions_clean.parquet, ни transactions.parquet в {processed_dir}"
        )

    avail_cols = pq.read_schema(tx_path).names
    wanted = ["user_id", "ts", "amount_rub", "cashback_rub", "error", "is_return", "channel", "category_id"]
    usecols = [c for c in wanted if c in avail_cols]

    print(f"[ETL] Читаем {tx_path.name}, колонки: {usecols}")
    tx = pd.read_parquet(tx_path, columns=usecols)

    if "error" in tx.columns:
        no_err = tx["error"].isna() | (tx["error"].astype(str).str.strip().isin(["", "nan", "None"]))
        tx = tx[no_err].copy()

    if not pd.api.types.is_datetime64_any_dtype(tx["ts"]):
        tx["ts"] = pd.to_datetime(tx["ts"], errors="coerce")

    tx = tx.dropna(subset=["ts", "amount_rub", "category_id"]).copy()
    tx["category_id"] = tx["category_id"].astype(int)
    tx["year"] = tx["ts"].dt.year
    tx["ym"] = tx["ts"].dt.strftime("%Y-%m")

    # 1. Помесячная витрина 2024–2025 для расчёта uplift на следующем шаге
    is_purchase_all = tx["amount_rub"] > 0
    if "is_return" in tx.columns:
        is_purchase_all = is_purchase_all & (~tx["is_return"].astype(bool))
    pos_all = tx[is_purchase_all]

    agg_spec = {"spend_rub": ("amount_rub", "sum"), "tx_count": ("amount_rub", "count")}
    if "cashback_rub" in pos_all.columns:
        agg_spec["cashback_rub"] = ("cashback_rub", "sum")
    monthly_agg = pos_all.groupby(["user_id", "ym", "category_id"], as_index=False).agg(**agg_spec)
    monthly_agg.to_parquet(processed_dir / "monthly_user_cat_agg.parquet", index=False)
    print(f"[ETL] Сохранена витрина monthly_user_cat_agg.parquet: {len(monthly_agg):,} строк")

    # 2. Строго 2024 год для чистых поведенческих признаков сегментации (без акций 2025)
    tx24 = tx[tx["year"] == 2024].copy()
    tx24["is_weekend"] = (tx24["ts"].dt.dayofweek >= 5).astype(int)
    if "channel" in tx24.columns:
        ch = tx24["channel"].astype(str).str.strip().str.lower()
        tx24["is_online"] = (ch == "online").astype(int)
        tx24["is_nfc"] = (ch == "nfc").astype(int)
    else:
        tx24["is_online"] = 0
        tx24["is_nfc"] = 0

    # Доля возвратов (используем is_return или amount_rub < 0)
    if "is_return" in tx24.columns:
        tx24["is_ret_int"] = tx24["is_return"].astype(int)
    else:
        tx24["is_ret_int"] = (tx24["amount_rub"] < 0).astype(int)

    refunds = tx24.groupby("user_id", as_index=False).agg(
        all_tx=("is_ret_int", "count"),
        refund_tx=("is_ret_int", "sum"),
    )
    refunds["refund_rate"] = refunds["refund_tx"] / refunds["all_tx"].clip(lower=1)

    pos = tx24[(tx24["amount_rub"] > 0) & (tx24["is_ret_int"] == 0)]
    print(f"[ETL] 2024 год: месяцев={pos['ym'].nunique()}, клиентов={pos['user_id'].nunique()}, покупок={len(pos):,}")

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

    # Доли категорий и Топ-3 категории каждого клиента
    cat_df = pos.groupby(["user_id", "category_id"], as_index=False)["amount_rub"].sum()
    cat_shares = cat_df.merge(user_tx[["user_id", "total_spend_2024"]], on="user_id", how="left")
    cat_shares["cat_share"] = cat_shares["amount_rub"] / cat_shares["total_spend_2024"].clip(lower=1.0)

    cat_names_map = cats.set_index("category_id")["name"].to_dict()
    cat_ranked = cat_shares.sort_values(["user_id", "amount_rub"], ascending=[True, False]).copy()
    cat_ranked["rank"] = cat_ranked.groupby("user_id").cumcount() + 1
    top3_user = cat_ranked[cat_ranked["rank"] <= 3].copy()
    top3_user["cat_name"] = top3_user["category_id"].map(cat_names_map).fillna("Unknown")

    top3_pivot = top3_user.pivot(index="user_id", columns="rank", values="cat_name")
    top3_pivot.columns = [f"top{int(r)}_category" for r in top3_pivot.columns]
    top3_pivot = top3_pivot.reset_index()

    top1_share = cat_shares.groupby("user_id", as_index=False)["cat_share"].max().rename(
        columns={"cat_share": "top1_cat_share"}
    )

    cat_pivot = cat_shares.pivot(index="user_id", columns="category_id", values="cat_share").fillna(0.0)
    cat_pivot.columns = [f"share_cat_{int(c)}" for c in cat_pivot.columns]
    cat_pivot = cat_pivot.reset_index()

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
        top3_pivot,
        cat_pivot,
    ]:
        tx_features = tx_features.merge(part, on="user_id", how="left")

    base_2024 = cat_df.assign(monthly_base_rub=lambda d: d["amount_rub"] / 12.0)[
        ["user_id", "category_id", "monthly_base_rub"]
    ]
    return tx_features, base_2024, cat_df


def build_segment_profile(
    segmented_df: pd.DataFrame,
    cat_df_2024: pd.DataFrame,
    cats: pd.DataFrame,
) -> pd.DataFrame:
    """Формирует понятный бизнес-профиль сегментов для Аналитика и дашборда."""
    total_bank_spend = max(float(segmented_df["total_spend_2024"].sum()), 1.0)

    profile = segmented_df.groupby("segment_id", as_index=False).agg(
        users_count=("user_id", "count"),
        total_spend_2024_rub=("total_spend_2024", "sum"),
        monthly_spend_median=("monthly_spend_mean", "median"),
        monthly_spend_mean=("monthly_spend_mean", "mean"),
        tx_per_month_median=("tx_per_month", "median"),
        avg_check_median=("avg_check", "median"),
        income_rub_year_median=("income_rub_year", "median"),
        spend_to_income_median=("spend_to_income", "median"),
        age_median=("age_at_window_end", "median"),
        online_share_pct=("online_share", lambda s: round(float(s.mean()) * 100, 1)),
        weekend_share_pct=("weekend_share", lambda s: round(float(s.mean()) * 100, 1)),
        refund_rate_pct=("refund_rate", lambda s: round(float(s.mean()) * 100, 2)),
        has_car_pct=("has_car", lambda s: round(float(s.mean()) * 100, 1)),
        has_children_pct=("children_under18", lambda s: round(float((s > 0).mean()) * 100, 1)),
        has_credit_card_pct=("has_credit_card", lambda s: round(float(s.mean()) * 100, 1)),
        is_salary_client_pct=("is_salary_client", lambda s: round(float(s.mean()) * 100, 1)),
        is_capital_pct=("is_capital", lambda s: round(float(s.mean()) * 100, 1)),
    )
    profile["users_share_pct"] = (profile["users_count"] / len(segmented_df) * 100).round(1)
    profile["spend_share_of_bank_pct"] = (profile["total_spend_2024_rub"] / total_bank_spend * 100).round(1)

    # Топ-3 категории по суммарным тратам каждого сегмента за 2024 год
    seg_cats = (
        cat_df_2024
        .merge(segmented_df[["user_id", "segment_id"]], on="user_id", how="inner")
        .merge(cats[["category_id", "name"]], on="category_id", how="left")
        .groupby(["segment_id", "category_id", "name"], as_index=False)["amount_rub"]
        .sum()
    )
    seg_totals = seg_cats.groupby("segment_id", as_index=False)["amount_rub"].sum().rename(
        columns={"amount_rub": "seg_total"}
    )
    seg_cats = seg_cats.merge(seg_totals, on="segment_id", how="left")
    seg_cats["cat_share_pct"] = (seg_cats["amount_rub"] / seg_cats["seg_total"].clip(lower=1.0) * 100).round(1)
    seg_cats = seg_cats.sort_values(["segment_id", "amount_rub"], ascending=[True, False])

    top_rows = []
    for seg_id, grp in seg_cats.groupby("segment_id"):
        top3 = grp.head(3).reset_index(drop=True)
        row = {"segment_id": seg_id}
        summary_parts = []
        for idx in range(3):
            if idx < len(top3):
                cname = str(top3.loc[idx, "name"])
                cshare = float(top3.loc[idx, "cat_share_pct"])
                row[f"top{idx + 1}_category"] = cname
                row[f"top{idx + 1}_share_pct"] = cshare
                summary_parts.append(f"{cname} ({cshare:.1f}%)")
            else:
                row[f"top{idx + 1}_category"] = ""
                row[f"top{idx + 1}_share_pct"] = 0.0
        row["top3_categories"] = ", ".join(summary_parts)
        top_rows.append(row)

    top_df = pd.DataFrame(top_rows)
    profile = profile.merge(top_df, on="segment_id", how="left")

    # Округляем денежные колонки для читаемости
    for col in [
        "total_spend_2024_rub", "monthly_spend_median", "monthly_spend_mean",
        "tx_per_month_median", "avg_check_median", "income_rub_year_median",
        "spend_to_income_median", "age_median",
    ]:
        profile[col] = profile[col].round(2)

    return profile


def segment_clients(
    clean_df: pd.DataFrame,
    cat_df_2024: pd.DataFrame,
    cats: pd.DataFrame,
    k_range=range(4, 9),
    random_state: int = 42,
):
    base_features = [
        "monthly_spend_mean", "tx_per_month", "avg_check", "spend_cv",
        "online_share", "weekend_share", "refund_rate", "cat_hhi",
        "spend_to_income", "income_rub_year", "debt_to_income",
        "has_credit_card", "is_salary_client",
        "age_at_window_end", "children_under18", "has_car", "is_capital",
    ]
    all_cat_cols = [c for c in clean_df.columns if c.startswith("share_cat_")]
    top_cat_cols = clean_df[all_cat_cols].mean().nlargest(6).index.tolist()
    feature_cols = [c for c in base_features if c in clean_df.columns] + top_cat_cols

    log_cols = {"monthly_spend_mean", "tx_per_month", "avg_check", "income_rub_year"}

    X = clean_df[feature_cols].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)
        if col in log_cols:
            X[col] = np.log1p(X[col].clip(lower=0.0))

    scalers = {
        "standard": StandardScaler().fit_transform(X),
        "robust": RobustScaler().fit_transform(X),
    }

    results = []
    candidates = []

    for scaler_name, X_scaled in scalers.items():
        for method in ["kmeans", "gmm"]:
            for k in k_range:
                if method == "kmeans":
                    labels = KMeans(n_clusters=k, random_state=random_state, n_init=30).fit_predict(X_scaled)
                else:
                    labels = GaussianMixture(n_components=k, random_state=random_state, n_init=5).fit_predict(X_scaled)

                counts = pd.Series(labels).value_counts().sort_values(ascending=False)
                min_size = int(counts.min())
                max_size = int(counts.max())
                sil = float(silhouette_score(X_scaled, labels))
                db = float(davies_bouldin_score(X_scaled, labels))

                row = {
                    "scaler": scaler_name,
                    "method": method,
                    "k": k,
                    "silhouette": round(sil, 4),
                    "davies_bouldin": round(db, 4),
                    "min_cluster_size": min_size,
                    "max_cluster_size": max_size,
                    "cluster_sizes": str(counts.tolist()),
                }
                results.append(row)
                candidates.append({**row, "labels": labels})

    # Фильтруем кандидатов по заданным настройкам (TARGET_SCALER / TARGET_METHOD / TARGET_K_RANGE)
    pool = [
        c for c in candidates
        if (TARGET_SCALER is None or c["scaler"] == TARGET_SCALER)
        and (TARGET_METHOD is None or c["method"] == TARGET_METHOD)
        and (c["k"] in TARGET_K_RANGE)
    ]
    if not pool:
        pool = candidates

    valid_pool = [c for c in pool if c["min_cluster_size"] >= MIN_CLUSTER_SIZE]
    if valid_pool:
        best = max(valid_pool, key=lambda c: c["silhouette"])
    else:
        # Безопасный фоллбек, чтобы скрипт никогда не упал с labels=None
        print(f"[WARN] Нет моделей с min_cluster_size >= {MIN_CLUSTER_SIZE}, берём максимально сбалансированную.")
        best = max(pool, key=lambda c: (c["min_cluster_size"], c["silhouette"]))

    # Перенумеровываем segment_id по убыванию медианных трат (0 = самые крупные траты) для красоты
    out = clean_df.copy()
    raw_labels = pd.Series(best["labels"], index=out.index)
    order = (
        out.assign(_tmp=raw_labels)
        .groupby("_tmp")["monthly_spend_mean"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    remap = {old: new for new, old in enumerate(order)}
    out["segment_id"] = raw_labels.map(remap).astype(int)

    profile = build_segment_profile(out, cat_df_2024, cats)
    metrics_df = pd.DataFrame(results).sort_values(["scaler", "method", "k"])

    print(
        f"\n[SEGMENTATION] Выбрана модель: method={best['method']}, scaler={best['scaler']}, "
        f"k={best['k']}, silhouette={best['silhouette']:.4f}, sizes={best['cluster_sizes']}"
    )
    return out, profile, metrics_df


def main():
    cats = _read_csv_auto(RAW_DIR / "categories.csv")
    cats["name"] = cats["name"].astype(str).str.strip()

    users = load_or_clean_users(RAW_DIR, OUT_DIR)
    cards = build_card_features(RAW_DIR)
    tx_feats, base_2024, cat_df_2024 = build_tx_features(OUT_DIR, cats)

    # LEFT JOIN от users: сохраняем строго всех 1 535 клиентов (включая user_id=199)
    clean_df = users.merge(cards, on="user_id", how="left").merge(tx_feats, on="user_id", how="left")

    str_top_cols = {"top1_category", "top2_category", "top3_category"}
    zero_cols = [c for c in tx_feats.columns if c != "user_id" and c not in str_top_cols] + [
        "actual_cards_count", "has_credit_card", "credit_cards_count", "total_credit_limit"
    ]
    for col in zero_cols:
        if col in clean_df.columns:
            clean_df[col] = clean_df[col].fillna(0.0)
    for col in str_top_cols:
        if col in clean_df.columns:
            clean_df[col] = clean_df[col].fillna("Нет трат в 2024")

    clean_df["spend_to_income"] = (
        (clean_df["monthly_spend_mean"] * 12.0) / clean_df["income_rub_year"].clip(lower=1.0)
    ).clip(upper=3.0)

    clean_df.to_parquet(OUT_DIR / "clean_users_features.parquet", index=False)
    base_2024.to_parquet(OUT_DIR / "base_2024_user_cat.parquet", index=False)

    segmented_df, profile, metrics = segment_clients(clean_df, cat_df_2024, cats)

    # Проверка целостности базы
    assert len(segmented_df) == len(users), f"Потерялись клиенты: {len(segmented_df)} != {len(users)}"
    assert segmented_df["segment_id"].isna().sum() == 0, "Есть NaN в segment_id!"

    # Главные артефакты для команды:
    # 1) segments.csv -> Разрабу 3 (user_id;segment_id)
    segments_out = segmented_df[["user_id", "segment_id"]].sort_values("user_id")
    segments_out.to_csv(OUT_DIR / "segments.csv", sep=";", index=False)

    # 2) segments_profile.csv -> Разрабу 4 и Аналитику (дублируем и в segment_profile.csv для совместимости)
    profile.to_csv(OUT_DIR / "segments_profile.csv", sep=";", index=False)
    profile.to_csv(OUT_DIR / "segment_profile.csv", sep=";", index=False)

    # 3) Полные данные и метрики экспериментов
    segmented_df.to_parquet(OUT_DIR / "user_segments.parquet", index=False)
    metrics.to_csv(OUT_DIR / "clustering_metrics.csv", sep=";", index=False)

    print(f"\n[OK] Сохранено в {OUT_DIR}:")
    print(f"  - segments.csv ({len(segments_out)} клиентов, sep=';')")
    print(f"  - segments_profile.csv ({len(profile)} сегментов, sep=';')")
    print(f"  - user_segments.parquet, clustering_metrics.csv")

    print("\n=== МЕТРИКИ ПОДБОРА (StandardScaler vs RobustScaler, K-Means vs GMM) ===")
    print(metrics.to_string(index=False))

    print("\n=== ПОРТРЕТ СЕГМЕНТОВ (segments_profile.csv) ===")
    show_cols = [
        "segment_id", "users_count", "users_share_pct", "spend_share_of_bank_pct",
        "monthly_spend_median", "tx_per_month_median", "avg_check_median",
        "age_median", "online_share_pct", "has_car_pct", "top3_categories",
    ]
    print(profile[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()
