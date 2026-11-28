from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")


def add_macro_category_shares(df: pd.DataFrame) -> pd.DataFrame:
    """Группируем 22 категории в понятные смысловые корзины (доли в тратах 2024)."""
    df = df.copy()
    groups = {
        "basket_daily": [1, 2, 3],            # Супермаркеты, магазины у дома, дискаунтеры
        "basket_dining": [5, 6],              # Рестораны, бары, фастфуд
        "basket_auto": [4, 8, 11],            # АЗС, платные дороги, автосервис
        "basket_transport": [9, 10],          # Такси, общественный транспорт
        "basket_health": [7, 19],             # Аптеки, здоровье и медицина
        "basket_lifestyle": [17, 18, 20, 21], # Одежда, красота, развлечения, хобби/спорт
        "basket_home_tech": [15, 16],         # Дом и ремонт, электроника
        "basket_travel": [22],                # Путешествия
        "basket_bills_digital": [12, 13, 14], # ЖКХ, связь, цифровые сервисы
    }
    for name, ids in groups.items():
        cols = [f"share_cat_{i}" for i in ids if f"share_cat_{i}" in df.columns]
        df[name] = df[cols].sum(axis=1) if cols else 0.0
    return df


def prepare_matrix(active_df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    log_cols = {"monthly_spend_mean", "tx_per_month", "avg_check", "income_rub_year"}
    X = active_df[feature_cols].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)
        # Мягкая обрезка экстремальных выбросов (1% - 99%)
        lo, hi = X[col].quantile(0.01), X[col].quantile(0.99)
        X[col] = X[col].clip(lower=lo, upper=hi)
        if col in log_cols:
            X[col] = np.log1p(X[col].clip(lower=0.0))
    return StandardScaler().fit_transform(X)


def main():
    df = pd.read_parquet(OUT_DIR / "clean_users_features.parquet")
    cats = pd.read_csv(RAW_DIR / "categories.csv", sep=";")
    cat_names = dict(zip(cats["category_id"], cats["name"]))

    df = add_macro_category_shares(df)

    # 1. Отделяем неактивных клиентов (0 трат в 2024) в отдельный сегмент 0
    inactive_mask = df["total_spend_2024"] <= 0
    active_df = df[~inactive_mask].copy().reset_index(drop=True)
    inactive_df = df[inactive_mask].copy().reset_index(drop=True)
    print(f"[INFO] Активных в 2024: {len(active_df)}, неактивных (отдельный сегмент 0): {len(inactive_df)}")

    # 2. Чистые непрерывные поведенческие и финансовые признаки (без 0/1 шума)
    cluster_features = [
        "monthly_spend_mean",
        "tx_per_month",
        "avg_check",
        "spend_cv",
        "income_rub_year",
        "spend_to_income",
        "age_at_window_end",
        "online_share",
        "weekend_share",
        "basket_daily",
        "basket_dining",
        "basket_auto",
        "basket_health",
        "basket_lifestyle",
        "basket_home_tech",
        "basket_travel",
    ]
    X_scaled = prepare_matrix(active_df, cluster_features)

    # 3. Сравниваем 3 метода кластеризации на k = 4..8
    rows = []
    models_labels = {}

    for k in range(4, 9):
        for method in ["kmeans", "ward", "gmm"]:
            if method == "kmeans":
                labels = KMeans(n_clusters=k, random_state=42, n_init=40).fit_predict(X_scaled)
            elif method == "ward":
                labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_scaled)
            else:
                labels = GaussianMixture(n_components=k, random_state=42, n_init=8).fit_predict(X_scaled)

            vc = pd.Series(labels).value_counts()
            sil = silhouette_score(X_scaled, labels)
            db = davies_bouldin_score(X_scaled, labels)
            ch = calinski_harabasz_score(X_scaled, labels)
            rows.append({
                "method": method,
                "k": k,
                "silhouette": round(sil, 4),
                "davies_bouldin": round(db, 4),
                "calinski_harabasz": round(ch, 1),
                "min_size": int(vc.min()),
                "max_share_pct": round(vc.max() / len(active_df) * 100, 1),
            })
            models_labels[(method, k)] = labels

    metrics_df = pd.DataFrame(rows).sort_values(["silhouette"], ascending=False)
    print("\n=== ТОП-10 МОДЕЛЕЙ КЛАСТЕРИЗАЦИИ (активные клиенты) ===")
    print(metrics_df.head(10).to_string(index=False))

    # Автовыбор лучшего сбалансированного варианта: min_size >= 60 и max_share <= 45%
    balanced = metrics_df[(metrics_df["min_size"] >= 60) & (metrics_df["max_share_pct"] <= 45.0)]
    if balanced.empty:
        balanced = metrics_df[metrics_df["min_size"] >= 50]
    best_row = balanced.iloc[0]
    best_method, best_k = best_row["method"], int(best_row["k"])
    print(f"\n[SELECTED] {best_method}, k={best_k} (silhouette={best_row['silhouette']}, max_share={best_row['max_share_pct']}%)")

    # Нумерация активных сегментов с 1..best_k; сегмент 0 = неактивные
    active_df["segment_id"] = models_labels[(best_method, best_k)] + 1
    inactive_df["segment_id"] = 0

    full_df = pd.concat([active_df, inactive_df], ignore_index=True).sort_values("user_id")

    # 4. Подробный портрет сегментов + топ-3 категории трат каждого сегмента
    profile_cols = [
        "monthly_spend_mean", "tx_per_month", "avg_check",
        "income_rub_year", "spend_to_income", "age_at_window_end",
        "online_share", "basket_daily", "basket_dining",
        "basket_auto", "basket_health", "basket_lifestyle", "basket_travel",
    ]
    profile = full_df.groupby("segment_id").agg(
        users_count=("user_id", "count"),
        has_car_pct=("has_car", lambda s: round(s.mean() * 100, 1)),
        children_pct=("children_under18", lambda s: round((s > 0).mean() * 100, 1)),
        salary_pct=("is_salary_client", lambda s: round(s.mean() * 100, 1)),
        **{col: (col, "median") for col in profile_cols},
    ).reset_index()
    profile["share_pct"] = (profile["users_count"] / len(full_df) * 100).round(1)

    # Топ-3 доступные категории по средней доле в каждом сегменте
    eligible_ids = set(cats.loc[cats["eligible"] == 1, "category_id"])
    share_cols = [f"share_cat_{i}" for i in eligible_ids if f"share_cat_{i}" in full_df.columns]
    top_cats_list = []
    for seg_id, grp in full_df.groupby("segment_id"):
        if seg_id == 0:
            top_cats_list.append({"segment_id": 0, "top3_categories": "Нет трат в 2024"})
            continue
        means = grp[share_cols].mean().nlargest(3)
        desc = ", ".join(
            f"{cat_names.get(int(c.split('_')[-1]), c)} ({v*100:.1f}%)"
            for c, v in means.items()
        )
        top_cats_list.append({"segment_id": seg_id, "top3_categories": desc})

    profile = profile.merge(pd.DataFrame(top_cats_list), on="segment_id", how="left")

    # Сохраняем результаты
    full_df.to_parquet(OUT_DIR / "user_segments_v2.parquet", index=False)
    profile.to_csv(OUT_DIR / "segment_profile_v2.csv", sep=";", index=False)
    metrics_df.to_csv(OUT_DIR / "clustering_metrics_v2.csv", sep=";", index=False)

    # Компактный CSV (если захочешь скинуть в чат на проверку)
    keep_csv = ["user_id", "segment_id", "segment", "age_at_window_end", "income_rub_year",
                "has_car", "children_under18", "is_salary_client"] + cluster_features
    full_df[keep_csv].round(4).to_csv(OUT_DIR / "user_segments_v2_compact.csv", sep=";", index=False)

    print("\n=== ПОРТРЕТ СЕГМЕНТОВ V2 ===")
    show_cols = [
        "segment_id", "users_count", "share_pct", "monthly_spend_mean",
        "tx_per_month", "avg_check", "income_rub_year", "spend_to_income",
        "age_at_window_end", "online_share", "has_car_pct", "children_pct",
    ]
    print(profile[show_cols].round(2).to_string(index=False))
    print("\n=== ТОП-3 КАТЕГОРИИ ПО СЕГМЕНТАМ ===")
    print(profile[["segment_id", "users_count", "top3_categories"]].to_string(index=False))


if __name__ == "__main__":
    main()