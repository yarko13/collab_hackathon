from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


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

RANDOM_STATE = 42
N_ACTIVE_CLUSTERS = 5

SEGMENT_NAMES: dict[int, str] = {
    0: "Неактивные (спящие)",
    1: "Состоятельные семейные",
    2: "Эпизодические путешественники",
    3: "Цифровые автомобилисты",
    4: "Повседневные экономные (55+)",
    5: "Ресторанные гурманы (HoReCa)",
}

SEGMENT_STRATEGIES: dict[int, str] = {
    0: "Нет покупок в 2024. Бюджет не тратим (или проверяем активность в 2025).",
    1: "Высокий доход и крупный чек при низком spend_to_income — основной потенциал перетока оборота из других банков.",
    2: "Редкие покупки с высокой волатильностью и долей путешествий (высокая маржа категории m_c = 0.040).",
    3: "Максимальная доля онлайн-платежей и автотрат (платные дороги, АЗС, автосервис) при высокой частоте покупок.",
    4: "Основная карта для повседневных трат (дискаунтеры, супермаркеты, аптеки) — высокий риск переплаты за органику.",
    5: "Рестораны, бары и фастфуд формируют почти треть всех трат; высокая маржа категорий (m_c = 0.030–0.035).",
}

BASKET_GROUPS: dict[str, list[int]] = {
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

CLUSTER_FEATURES: list[str] = [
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

LOG_FEATURES: set[str] = {
    "monthly_spend_mean",
    "tx_per_month",
    "avg_check",
    "income_rub_year",
}


def read_csv_auto(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    sep = ";" if ";" in header else ","
    return pd.read_csv(path, sep=sep)


def first_existing(paths: list[Path], label: str) -> Path:
    for p in paths:
        if p.exists():
            return p
    checked = "\n  - ".join(str(p) for p in paths)
    raise FileNotFoundError(f"Не найден файл ({label}). Проверены пути:\n  - {checked}")


def load_history_window() -> tuple[str, str]:
    """Читает период без акций (2024-01..2024-12) из offer_rules.json."""
    rules_path = RAW_DIR / "offer_rules.json"
    if rules_path.exists():
        with open(rules_path, "r", encoding="utf-8") as f:
            rules = json.load(f)
        months = rules.get("months", {}).get("history_free")
        if months and len(months) == 2:
            return str(months[0]), str(months[1])
    return "2024-01", "2024-12"


def load_clean_users() -> pd.DataFrame:
    """Загружает data/clean/users.parquet (или чистит data/raw/users.csv как фолбэк)."""
    clean_path = CLEAN_DIR / "users.parquet"
    if clean_path.exists():
        df = pd.read_parquet(clean_path)
        print(f"[02_segment] Клиенты загружены из {clean_path.relative_to(BASE_DIR)} ({len(df)} строк)")
    else:
        raw_path = first_existing([RAW_DIR / "users.csv"], "users.csv")
        df = read_csv_auto(raw_path).drop_duplicates(subset=["user_id"], keep="first").copy()
        print(f"[02_segment] users.parquet не найден — читаем {raw_path.relative_to(BASE_DIR)} ({len(df)} строк)")

    # Гарантируем отсутствие пропусков в ключевых полях для фич
    df["user_id"] = df["user_id"].astype(int)
    if "segment" in df.columns:
        df["segment"] = df["segment"].astype(str).str.strip().str.lower()
    if "employment_type" in df.columns:
        df["employment_type"] = df["employment_type"].astype(str).str.strip().str.lower()

    df["income_rub_year"] = pd.to_numeric(df["income_rub_year"], errors="coerce")
    if df["income_rub_year"].isna().any():
        df["income_rub_year"] = df["income_rub_year"].fillna(
            df.groupby(["segment", "employment_type"])["income_rub_year"].transform("median")
        )
        df["income_rub_year"] = df["income_rub_year"].fillna(df["income_rub_year"].median())

    df["children_under18"] = pd.to_numeric(df["children_under18"], errors="coerce").fillna(0).astype(int)
    df["has_car"] = pd.to_numeric(df["has_car"], errors="coerce")
    if df["has_car"].isna().any():
        df["has_car"] = (
            df["has_car"]
            .fillna(df.groupby("segment")["has_car"].transform("median"))
            .fillna(0)
        )
    df["has_car"] = df["has_car"].astype(int)
    df["is_salary_client"] = pd.to_numeric(df["is_salary_client"], errors="coerce").fillna(0).astype(int)
    df["age_at_window_end"] = pd.to_numeric(df["age_at_window_end"], errors="coerce")
    if df["age_at_window_end"].isna().any() and "birth_year" in df.columns:
        df["age_at_window_end"] = df["age_at_window_end"].fillna(2025 - df["birth_year"])

    return df


def build_2024_behavioral_features(start_ym: str, end_ym: str) -> pd.DataFrame:
    """
    Строит поведенческие признаки клиентов строго по чистому периоду 2024 года
    (до запуска кешбэк-кампаний 2025 года, без утечки целевого периода).
    """
    tx_path = first_existing(
        [
            CLEAN_DIR / "transactions.parquet",
            PROCESSED_DIR / "transactions_clean.parquet",
            PROCESSED_DIR / "transactions_purchases.parquet",
        ],
        "очищенные транзакции",
    )

    import pyarrow.parquet as pq

    avail_cols = pq.read_schema(tx_path).names
    wanted = ["user_id", "ts", "amount_rub", "error", "channel", "category_id"]
    usecols = [c for c in wanted if c in avail_cols]
    print(f"[02_segment] Читаем транзакции из {tx_path.relative_to(BASE_DIR)} (колонки: {usecols})")

    tx = pd.read_parquet(tx_path, columns=usecols)

    if "error" in tx.columns:
        no_err = tx["error"].isna() | tx["error"].astype(str).str.strip().isin(["", "nan", "None"])
        tx = tx[no_err].copy()

    if not pd.api.types.is_datetime64_any_dtype(tx["ts"]):
        tx["ts"] = pd.to_datetime(tx["ts"], errors="coerce")

    tx = tx.dropna(subset=["ts", "amount_rub", "category_id"]).copy()
    tx["ym"] = tx["ts"].dt.strftime("%Y-%m")

    # Фильтр строго по органическому периоду 2024 года и положительным покупкам
    mask = (tx["ym"] >= start_ym) & (tx["ym"] <= end_ym) & (tx["amount_rub"] > 0)
    pos = tx.loc[mask].copy()
    pos["user_id"] = pos["user_id"].astype(int)
    pos["category_id"] = pos["category_id"].astype(int)

    pos["is_weekend"] = (pos["ts"].dt.dayofweek >= 5).astype(int)
    if "channel" in pos.columns:
        ch = pos["channel"].astype(str).str.strip().str.lower()
        pos["is_online"] = (ch == "online").astype(int)
        pos["is_nfc"] = (ch == "nfc").astype(int)
    else:
        pos["is_online"] = 0
        pos["is_nfc"] = 0

    print(
        f"[02_segment] Окно {start_ym}..{end_ym}: покупок={len(pos):,}, "
        f"активных клиентов={pos['user_id'].nunique():,}"
    )

    # Стабильность трат по месяцам (коэффициент вариации spend_cv)
    ym_df = pos.groupby(["user_id", "ym"], as_index=False)["amount_rub"].sum()
    ym_stats = ym_df.groupby("user_id", as_index=False).agg(
        active_months=("ym", "nunique"),
        monthly_std=("amount_rub", "std"),
        monthly_mean_active=("amount_rub", "mean"),
    )
    ym_stats["active_months_share"] = ym_stats["active_months"] / 12.0
    ym_stats["spend_cv"] = (
        ym_stats["monthly_std"].fillna(0.0) / ym_stats["monthly_mean_active"].clip(lower=1.0)
    )

    # Базовые RFM и канальные признаки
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

    # Доли категорий в кошельке клиента
    cat_df = pos.groupby(["user_id", "category_id"], as_index=False)["amount_rub"].sum()
    cat_shares = cat_df.merge(user_tx[["user_id", "total_spend_2024"]], on="user_id", how="left")
    cat_shares["cat_share"] = cat_shares["amount_rub"] / cat_shares["total_spend_2024"].clip(lower=1.0)

    top1_share = (
        cat_shares.groupby("user_id", as_index=False)["cat_share"]
        .max()
        .rename(columns={"cat_share": "top1_cat_share"})
    )
    cat_pivot = (
        cat_shares.pivot(index="user_id", columns="category_id", values="cat_share")
        .fillna(0.0)
    )
    cat_pivot.columns = [f"share_cat_{int(c)}" for c in cat_pivot.columns]
    cat_pivot = cat_pivot.reset_index()

    tx_feats = (
        user_tx.merge(ym_stats[["user_id", "active_months_share", "spend_cv"]], on="user_id", how="left")
        .merge(top1_share, on="user_id", how="left")
        .merge(cat_pivot, on="user_id", how="left")
    )

    # Агрегированные смысловые корзины трат
    for basket_name, cat_ids in BASKET_GROUPS.items():
        cols = [f"share_cat_{cid}" for cid in cat_ids if f"share_cat_{cid}" in tx_feats.columns]
        tx_feats[basket_name] = tx_feats[cols].sum(axis=1) if cols else 0.0

    return tx_feats


def fit_preprocessing(
    active_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, dict[str, tuple[float, float]], StandardScaler]:
    """Винзоризация (1%–99%), логарифмирование денежных метрик и StandardScaler."""
    clip_bounds: dict[str, tuple[float, float]] = {}
    X = active_df[feature_cols].copy()

    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)
        lo = float(X[col].quantile(0.01))
        hi = float(X[col].quantile(0.99))
        clip_bounds[col] = (lo, hi)
        X[col] = X[col].clip(lower=lo, upper=hi)
        if col in LOG_FEATURES:
            X[col] = np.log1p(X[col].clip(lower=0.0))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, clip_bounds, scaler


def benchmark_clustering_methods(X_scaled: np.ndarray, k_range=range(4, 9)) -> pd.DataFrame:
    """Сравнивает KMeans, Ward и GMM для обоснования выбора модели перед жюри."""
    rows: list[dict[str, Any]] = []
    n_samples = len(X_scaled)

    for k in k_range:
        for method in ("kmeans", "ward", "gmm"):
            if method == "kmeans":
                labels = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=40).fit_predict(X_scaled)
            elif method == "ward":
                labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_scaled)
            else:
                labels = GaussianMixture(n_components=k, random_state=RANDOM_STATE, n_init=8).fit_predict(X_scaled)

            vc = pd.Series(labels).value_counts()
            rows.append({
                "method": method,
                "k": int(k),
                "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, labels)), 1),
                "min_cluster_size": int(vc.min()),
                "max_cluster_share_pct": round(float(vc.max() / n_samples * 100.0), 1),
            })

    return pd.DataFrame(rows).sort_values("silhouette", ascending=False).reset_index(drop=True)


def map_clusters_to_canonical_ids(active_df: pd.DataFrame, raw_labels: np.ndarray) -> dict[int, int]:
    """
    Детерминированно сопоставляет сырые номера кластеров KMeans (0..4) с бизнес-ID 1..5
    по профилю центроидов, чтобы названия сегментов никогда не перепутались между запусками.
    """
    tmp = active_df.copy()
    tmp["_raw"] = raw_labels
    stats = tmp.groupby("_raw").agg(
        income=("income_rub_year", "median"),
        dining=("basket_dining", "mean"),
        online=("online_share", "mean"),
        auto=("basket_auto", "mean"),
        age=("age_at_window_end", "median"),
        avg_check=("avg_check", "median"),
    )

    remaining = set(stats.index.tolist())
    mapping: dict[int, int] = {}

    # 5 — Ресторанные гурманы (макс. доля общепита)
    c5 = max(remaining, key=lambda c: stats.loc[c, "dining"])
    mapping[int(c5)] = 5
    remaining.remove(c5)

    # 3 — Цифровые автомобилисты (макс. сумма online_share + basket_auto)
    c3 = max(remaining, key=lambda c: stats.loc[c, "online"] + stats.loc[c, "auto"])
    mapping[int(c3)] = 3
    remaining.remove(c3)

    # 1 — Состоятельные семейные (макс. медианный доход)
    c1 = max(remaining, key=lambda c: stats.loc[c, "income"])
    mapping[int(c1)] = 1
    remaining.remove(c1)

    # 4 — Повседневные экономные 55+ (из оставшихся двух: старше и ниже средний чек)
    c4 = max(remaining, key=lambda c: stats.loc[c, "age"] - stats.loc[c, "avg_check"] / 100.0)
    mapping[int(c4)] = 4
    remaining.remove(c4)

    # 2 — Эпизодические путешественники (оставшийся кластер)
    c2 = next(iter(remaining))
    mapping[int(c2)] = 2
    return mapping


def build_segments_profile(full_df: pd.DataFrame, categories_df: pd.DataFrame) -> pd.DataFrame:
    """Формирует сводный профиль каждого сегмента для дашборда и презентации."""
    cat_names = dict(zip(categories_df["category_id"], categories_df["name"]))
    eligible_ids = set(categories_df.loc[categories_df["eligible"] == 1, "category_id"])
    share_cols = [f"share_cat_{cid}" for cid in eligible_ids if f"share_cat_{cid}" in full_df.columns]

    profile = (
        full_df.groupby("segment_id", as_index=False)
        .agg(
            users_count=("user_id", "count"),
            income_rub_year_median=("income_rub_year", "median"),
            monthly_spend_median=("monthly_spend_mean", "median"),
            avg_check_median=("avg_check", "median"),
            spend_to_income_median=("spend_to_income", "median"),
            tx_per_month_median=("tx_per_month", "median"),
            spend_cv_median=("spend_cv", "median"),
            age_median=("age_at_window_end", "median"),
            online_share_median=("online_share", "median"),
            has_car_pct=("has_car", lambda s: round(float(s.mean() * 100.0), 1)),
            children_pct=("children_under18", lambda s: round(float((s > 0).mean() * 100.0), 1)),
            is_salary_pct=("is_salary_client", lambda s: round(float(s.mean() * 100.0), 1)),
        )
    )
    profile["users_share_pct"] = (profile["users_count"] / len(full_df) * 100.0).round(1)
    profile.insert(1, "segment_name", profile["segment_id"].map(SEGMENT_NAMES))

    # Топ-3 категории трат внутри каждого сегмента
    top_cats_rows = []
    for seg_id, grp in full_df.groupby("segment_id"):
        if int(seg_id) == 0:
            top_cats_rows.append({"segment_id": 0, "top3_categories": "Нет покупок в 2024"})
            continue
        means = grp[share_cols].mean().nlargest(3)
        desc = ", ".join(
            f"{cat_names.get(int(col.split('_')[-1]), col)} ({val * 100:.1f}%)"
            for col, val in means.items()
        )
        top_cats_rows.append({"segment_id": int(seg_id), "top3_categories": desc})

    profile = profile.merge(pd.DataFrame(top_cats_rows), on="segment_id", how="left")
    profile["strategy_note"] = profile["segment_id"].map(SEGMENT_STRATEGIES)

    round_cols = [
        "income_rub_year_median",
        "monthly_spend_median",
        "avg_check_median",
        "spend_to_income_median",
        "tx_per_month_median",
        "spend_cv_median",
        "age_median",
        "online_share_median",
    ]
    profile[round_cols] = profile[round_cols].round(2)

    ordered_cols = [
        "segment_id",
        "segment_name",
        "users_count",
        "users_share_pct",
        "income_rub_year_median",
        "monthly_spend_median",
        "avg_check_median",
        "spend_to_income_median",
        "tx_per_month_median",
        "spend_cv_median",
        "age_median",
        "online_share_median",
        "has_car_pct",
        "children_pct",
        "is_salary_pct",
        "top3_categories",
        "strategy_note",
    ]
    return profile[ordered_cols].sort_values("segment_id").reset_index(drop=True)


def run_segmentation() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    start_ym, end_ym = load_history_window()
    users_df = load_clean_users()
    cats_df = read_csv_auto(first_existing([RAW_DIR / "categories.csv"], "categories.csv"))
    cats_df["category_id"] = cats_df["category_id"].astype(int)
    cats_df["eligible"] = cats_df["eligible"].astype(int)

    tx_feats = build_2024_behavioral_features(start_ym, end_ym)

    # Объединяем анкету и транзакционные признаки 2024 года
    full_df = users_df.merge(tx_feats, on="user_id", how="left")
    tx_zero_cols = [c for c in tx_feats.columns if c != "user_id"]
    for col in tx_zero_cols:
        full_df[col] = full_df[col].fillna(0.0)

    full_df["spend_to_income"] = (
        (full_df["monthly_spend_mean"] * 12.0) / full_df["income_rub_year"].clip(lower=1.0)
    ).clip(upper=3.0)

    # 1. Выделяем неактивных клиентов (0 трат в 2024) в отдельный сегмент 0
    inactive_mask = full_df["total_spend_2024"] <= 0
    active_df = full_df[~inactive_mask].copy().reset_index(drop=True)
    inactive_df = full_df[inactive_mask].copy().reset_index(drop=True)
    print(f"[02_segment] Активных клиентов: {len(active_df)}, неактивных (segment_id=0): {len(inactive_df)}")

    # 2. Предобработка матрицы признаков и сравнение ML-методов
    X_scaled, clip_bounds, scaler = fit_preprocessing(active_df, CLUSTER_FEATURES)
    metrics_df = benchmark_clustering_methods(X_scaled, k_range=range(4, 9))

    # 3. Финальная ML-модель: KMeans (k=5) + канонический маппинг ID
    kmeans = KMeans(n_clusters=N_ACTIVE_CLUSTERS, random_state=RANDOM_STATE, n_init=40)
    raw_labels = kmeans.fit_predict(X_scaled)
    canonical_map = map_clusters_to_canonical_ids(active_df, raw_labels)

    active_df["segment_id"] = pd.Series(raw_labels).map(canonical_map).astype(int).values
    inactive_df["segment_id"] = 0

    segmented_df = (
        pd.concat([active_df, inactive_df], ignore_index=True)
        .sort_values("user_id")
        .reset_index(drop=True)
    )
    segmented_df["segment_name"] = segmented_df["segment_id"].map(SEGMENT_NAMES)

    # 4. Сохраняем артефакты строго по контракту в data/output/
    segments_csv = segmented_df[["user_id", "segment_id", "segment_name"]].copy()
    segments_csv.to_csv(OUTPUT_DIR / "segments.csv", index=False, encoding="utf-8-sig")

    profile_df = build_segments_profile(segmented_df, cats_df)
    profile_df.to_csv(OUTPUT_DIR / "segments_profile.csv", index=False, encoding="utf-8-sig")

    with open(OUTPUT_DIR / "segment_names.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in SEGMENT_NAMES.items()}, f, ensure_ascii=False, indent=2)

    metrics_df.to_csv(OUTPUT_DIR / "clustering_metrics.csv", index=False, encoding="utf-8-sig")

    # Сохраняем обученный ML-пайплайн для масштабирования/инференса на новых клиентах
    model_artifact = {
        "model_type": "KMeans",
        "n_active_clusters": N_ACTIVE_CLUSTERS,
        "feature_cols": CLUSTER_FEATURES,
        "log_features": sorted(LOG_FEATURES),
        "clip_bounds": clip_bounds,
        "scaler": scaler,
        "kmeans": kmeans,
        "canonical_map": canonical_map,
        "segment_names": SEGMENT_NAMES,
    }
    joblib.dump(model_artifact, OUTPUT_DIR / "segmentation_model.joblib")

    print("\n=== ТОП-5 МОДЕЛЕЙ КЛАСТЕРИЗАЦИИ (сравнение методов) ===")
    print(metrics_df.head(5).to_string(index=False))

    print("\n=== ИТОГОВЫЕ СЕГМЕНТЫ (data/output/segments_profile.csv) ===")
    preview_cols = [
        "segment_id",
        "segment_name",
        "users_count",
        "users_share_pct",
        "income_rub_year_median",
        "monthly_spend_median",
        "avg_check_median",
        "spend_to_income_median",
    ]
    print(profile_df[preview_cols].to_string(index=False))

    print("\n[02_segment] Готово! Сформированы файлы:")
    print(f"  - {OUTPUT_DIR / 'segments.csv'} ({len(segments_csv)} клиентов)")
    print(f"  - {OUTPUT_DIR / 'segments_profile.csv'}")
    print(f"  - {OUTPUT_DIR / 'segment_names.json'}")
    print(f"  - {OUTPUT_DIR / 'clustering_metrics.csv'}")
    print(f"  - {OUTPUT_DIR / 'segmentation_model.joblib'}")


if __name__ == "__main__":
    run_segmentation()
