import json
import re
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Оптимизация кешбэка", layout="wide")

TOTAL_BUDGET_LIMIT = 383128.15

PROFILE_COL_ALIASES = {
    "segment_id": "segment",
    "cluster": "segment",
    "monthly_spend_mean": "avg_monthly_spend",
    "monthly_spend_median": "avg_monthly_spend",
    "monthly_spend": "avg_monthly_spend",
    "avg_spend": "avg_monthly_spend",
    "mean_spend": "avg_monthly_spend",
    "avg_check_median": "avg_check",
    "avg_check_mean": "avg_check",
    "tx_per_month_median": "tx_per_month",
    "tx_per_month_mean": "tx_per_month",
    "top1_category": "top_category",
}

OFFERS_COL_ALIASES = {
    "segment_id": "segment",
    "cluster": "segment",
    "category_name": "category",
    "category_id": "category",
    "rate": "rate_pct",
    "cashback_rate": "rate_pct",
    "cashback_pct": "rate_pct",
    "cost": "budget_cost",
    "budget": "budget_cost",
    "cashback_cost": "budget_cost",
    "profit": "expected_profit",
    "net_profit": "expected_profit",
    "expected_uplift": "expected_profit",
}


def find_file(filename: str) -> Path | None:
    for candidate in (
        Path("data/output") / filename,
        Path("data") / filename,
        Path(filename),
    ):
        if candidate.exists():
            return candidate
    return None


def read_csv_smart(path: Path) -> pd.DataFrame:
    first_line = path.read_text(encoding="utf-8-sig").splitlines()[0]
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


def load_segment_names() -> tuple[dict[str, str], Path | None]:
    path = find_file("segment_names.json")
    if not path:
        return {}, None
    raw = json.loads(path.read_text(encoding="utf-8-sig"))

    if isinstance(raw, list):
        result = {}
        for item in raw:
            if isinstance(item, dict):
                k = item.get("segment_id", item.get("id", item.get("segment")))
                v = item.get("name", item.get("segment_name", item.get("title")))
                if k is not None and v:
                    result[str(k).strip()] = str(v)
        return result, path

    if isinstance(raw, dict):
        if len(raw) == 1 and isinstance(next(iter(raw.values())), dict):
            first_val = next(iter(raw.values()))
            if "name" not in first_val:
                raw = first_val

        result = {}
        for k, v in raw.items():
            name = (
                v.get("name", v.get("segment_name", v.get("title", str(v))))
                if isinstance(v, dict)
                else str(v)
            )
            k_str = str(k).strip()
            result[k_str] = name
            digits = re.search(r"\d+", k_str)
            if digits:
                result.setdefault(digits.group(0), name)
        return result, path

    return {}, path


def apply_segment_names(df: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    df = df.copy()
    df["segment"] = df["segment"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()

    def map_name(val: str) -> str:
        if val in names:
            return names[val]
        digits = re.search(r"\d+", val)
        if digits and digits.group(0) in names:
            return names[digits.group(0)]
        return f"Сегмент {val}" if val.isdigit() else val

    df["segment"] = df["segment"].map(map_name)
    return df


def rename_safe(df: pd.DataFrame, aliases: dict[str, str]) -> pd.DataFrame:
    rename_map = {k: v for k, v in aliases.items() if k in df.columns and v not in df.columns}
    return df.rename(columns=rename_map)


@st.cache_data
def load_profiles_data(path_str: str, file_mtime: float, names: dict[str, str]) -> pd.DataFrame:
    df = read_csv_smart(Path(path_str))
    for name_col in ("segment_name", "name", "cluster_name"):
        if name_col in df.columns and "segment" not in df.columns:
            df["segment"] = df[name_col].astype(str)
            break
    df = rename_safe(df, PROFILE_COL_ALIASES)

    if "avg_monthly_spend" not in df.columns and {"total_spend_2024_rub", "users_count"}.issubset(df.columns):
        df["avg_monthly_spend"] = df["total_spend_2024_rub"] / df["users_count"] / 12

    return apply_segment_names(df, names)


@st.cache_data
def load_dashboard_data(path_str: str, file_mtime: float, names: dict[str, str]) -> pd.DataFrame:
    df = read_csv_smart(Path(path_str))
    df = rename_safe(df, OFFERS_COL_ALIASES)
    return apply_segment_names(df, names)


def fmt_rub(val: float) -> str:
    return f"{val:,.0f} ₽".replace(",", " ")


# === ЗАГРУЗКА ДАННЫХ ===
segment_names, names_path = load_segment_names()
profiles_path = find_file("segments_profile.csv")
offers_path = find_file("dashboard_data.csv")

if not profiles_path or not offers_path:
    st.error(
        f"Не найдены файлы. Профили: `{profiles_path}` | Предложения: `{offers_path}`. "
        "Проверь папку `data/output/` и запускай streamlit из корня проекта."
    )
    st.stop()

df_profiles = load_profiles_data(str(profiles_path), profiles_path.stat().st_mtime, segment_names)
df_offers = load_dashboard_data(str(offers_path), offers_path.stat().st_mtime, segment_names)

# === ШАПКА ===
st.title("Дашборд программы кешбэка (Q4 2025)")
st.caption(
    f"Профили: **{profiles_path.name}** | Предложения: **{offers_path.name}** | "
    f"Названия сегментов: **{names_path.name if names_path else 'из CSV'}**"
)

# === САЙДБАР С ФИЛЬТРАМИ ===
st.sidebar.header("Фильтры")
all_segments = sorted(
    set(df_profiles["segment"].dropna().unique()) | set(df_offers["segment"].dropna().unique())
)
all_categories = sorted(df_offers["category"].dropna().unique().tolist()) if "category" in df_offers.columns else []

selected_segments = st.sidebar.multiselect("Сегменты", all_segments, default=all_segments)
selected_categories = st.sidebar.multiselect("Категории кешбэка", all_categories, default=all_categories)

filtered_offers = df_offers[df_offers["segment"].isin(selected_segments)]
if "category" in filtered_offers.columns:
    filtered_offers = filtered_offers[filtered_offers["category"].isin(selected_categories)]
filtered_profiles = df_profiles[df_profiles["segment"].isin(selected_segments)]

# === ВКЛАДКИ ===
tab1, tab2 = st.tabs(["Предложения и бюджет", "Портрет сегментов"])

with tab1:
    required_offers = {"segment", "category", "rate_pct", "budget_cost", "expected_profit"}
    missing_offers = required_offers - set(filtered_offers.columns)
    if missing_offers:
        st.error(f"В dashboard_data.csv не хватает колонок: {missing_offers}. Найдены: {list(filtered_offers.columns)}")
    elif filtered_offers.empty:
        st.warning("По выбранным фильтрам нет данных. Выберите хотя бы один сегмент и категорию.")
    else:
        total_cost = filtered_offers["budget_cost"].sum()
        total_profit = filtered_offers["expected_profit"].sum()
        budget_share = (total_cost / TOTAL_BUDGET_LIMIT) if TOTAL_BUDGET_LIMIT > 0 else 0
        roi = (total_profit / total_cost) if total_cost > 0 else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Затраты на кешбэк", fmt_rub(total_cost), f"{budget_share * 100:.1f}% от лимита")
        c2.metric("Лимит бюджета (0,25%)", fmt_rub(TOTAL_BUDGET_LIMIT), f"Остаток: {fmt_rub(TOTAL_BUDGET_LIMIT - total_cost)}")
        c3.metric("Ожидаемый прирост прибыли", fmt_rub(total_profit))
        c4.metric("ROI программы", f"{roi:.2f}x")

        st.progress(min(budget_share, 1.0), text=f"Использование бюджета: {budget_share * 100:.1f}%")
        if total_cost > TOTAL_BUDGET_LIMIT:
            st.error("Внимание: затраты превышают лимит бюджета 0,25%!")

        st.divider()

        col_left, col_right = st.columns(2)
        with col_left:
            fig_cost = px.bar(
                filtered_offers,
                x="segment",
                y="budget_cost",
                color="category",
                title="Распределение бюджета по сегментам и категориям",
                labels={"segment": "Сегмент", "budget_cost": "Бюджет (₽)", "category": "Категория"},
            )
            st.plotly_chart(fig_cost, use_container_width=True)

        with col_right:
            fig_profit = px.bar(
                filtered_offers,
                x="segment",
                y="expected_profit",
                color="category",
                title="Ожидаемая прибыль по сегментам",
                labels={"segment": "Сегмент", "expected_profit": "Прибыль (₽)", "category": "Категория"},
            )
            st.plotly_chart(fig_profit, use_container_width=True)

        st.subheader("Назначенные ставки по сегментам")
        st.dataframe(
            filtered_offers.rename(columns={
                "segment": "Сегмент",
                "category": "Категория",
                "rate_pct": "Ставка (%)",
                "budget_cost": "Бюджет (₽)",
                "expected_profit": "Ожидаемая прибыль (₽)",
            }),
            use_container_width=True,
            hide_index=True,
        )

with tab2:
    if filtered_profiles.empty:
        st.warning("Выберите хотя бы один сегмент в фильтрах слева.")
    else:
        required_prof = {"segment", "users_count", "avg_monthly_spend"}
        missing_prof = required_prof - set(filtered_profiles.columns)
        if missing_prof:
            st.error(
                f"В segments_profile.csv не хватает колонок: {missing_prof}. "
                f"Найдены: {list(filtered_profiles.columns)}"
            )
            st.stop()
        total_users = int(filtered_profiles["users_count"].sum())
        weighted_spend = (
            (filtered_profiles["avg_monthly_spend"] * filtered_profiles["users_count"]).sum() / total_users
            if total_users > 0 else 0
        )

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Клиентов в выборке", f"{total_users:,}".replace(",", " "))
        if "total_spend_2024_rub" in filtered_profiles.columns:
            p2.metric("Оборот 2024", fmt_rub(filtered_profiles["total_spend_2024_rub"].sum()))
        else:
            p2.metric("Сегментов выбрано", str(len(filtered_profiles)))
        p3.metric("Средние траты / мес", fmt_rub(weighted_spend))
        p4.metric("Медианный чек", fmt_rub(filtered_profiles["avg_check"].median()))

        st.divider()

        col_a, col_b = st.columns(2)
        with col_a:
            if {"users_share_pct", "spend_share_of_bank_pct"}.issubset(filtered_profiles.columns):
                share_df = filtered_profiles.melt(
                    id_vars="segment",
                    value_vars=["users_share_pct", "spend_share_of_bank_pct"],
                    var_name="Метрика",
                    value_name="Доля (%)",
                )
                share_df["Метрика"] = share_df["Метрика"].map({
                    "users_share_pct": "Доля клиентов (%)",
                    "spend_share_of_bank_pct": "Доля оборота банка (%)",
                })
                fig_shares = px.bar(
                    share_df,
                    x="segment",
                    y="Доля (%)",
                    color="Метрика",
                    barmode="group",
                    text_auto=".1f",
                    title="Доля клиентов vs Доля оборота банка",
                    labels={"segment": "Сегмент"},
                )
                st.plotly_chart(fig_shares, use_container_width=True)
            else:
                fig_users = px.pie(
                    filtered_profiles,
                    names="segment",
                    values="users_count",
                    title="Доля клиентов по сегментам",
                    hole=0.4,
                )
                st.plotly_chart(fig_users, use_container_width=True)

        with col_b:
            fig_spend = px.bar(
                filtered_profiles,
                x="segment",
                y="avg_monthly_spend",
                text_auto=".2s",
                title="Средние траты клиента в месяц (₽)",
                labels={"segment": "Сегмент", "avg_monthly_spend": "Траты / мес (₽)"},
                hover_data=[
                    c for c in ["monthly_spend_median", "avg_check", "top_category"]
                    if c in filtered_profiles.columns
                ],
            )
            st.plotly_chart(fig_spend, use_container_width=True)

        trait_cols = {
            "online_share_pct": "Онлайн (%)",
            "weekend_share_pct": "Выходные (%)",
            "has_car_pct": "Есть авто (%)",
            "has_children_pct": "Есть дети (%)",
            "has_credit_card_pct": "Кредитка (%)",
            "is_salary_client_pct": "Зарплатный (%)",
            "is_capital_pct": "Столица (%)",
        }
        available_traits = [c for c in trait_cols if c in filtered_profiles.columns]
        if available_traits:
            heat_df = filtered_profiles.set_index("segment")[available_traits].rename(columns=trait_cols)
            fig_heat = px.imshow(
                heat_df,
                text_auto=".0f",
                aspect="auto",
                color_continuous_scale="Blues",
                title="Профиль сегментов: поведение и соцдем (%)",
            )
            st.plotly_chart(fig_heat, use_container_width=True)

        st.subheader("Сводный портрет сегментов")
        summary_cols = {
            "segment": "Сегмент",
            "users_count": "Клиентов",
            "users_share_pct": "Доля клиентов (%)",
            "spend_share_of_bank_pct": "Доля оборота (%)",
            "avg_monthly_spend": "Траты / мес (₽)",
            "avg_check": "Чек медиана (₽)",
            "tx_per_month": "Покупок / мес",
            "age_median": "Возраст (мед.)",
            "top3_categories": "Топ-3 категории",
        }
        cols_to_show = [c for c in summary_cols if c in filtered_profiles.columns]
        st.dataframe(
            filtered_profiles[cols_to_show].rename(columns=summary_cols),
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("Показать все 27 метрик из segments_profile.csv"):
            st.dataframe(filtered_profiles, use_container_width=True, hide_index=True)