from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Оптимизация кешбэка", layout="wide")

TOTAL_BUDGET_LIMIT = 1_500_000  

OUTPUT_DIR = Path("data/output")
DASHBOARD_CSV = OUTPUT_DIR / "dashboard_data.csv"
PROFILES_CSV = OUTPUT_DIR / "segments_profile.csv"


@st.cache_data
def load_dashboard_data() -> tuple[pd.DataFrame, bool]:
    if DASHBOARD_CSV.exists():
        return pd.read_csv(DASHBOARD_CSV), True
    # Мок-данные до 13:00
    mock = pd.DataFrame([
        {"segment": "Премиум", "category": "Рестораны", "rate_pct": 5, "budget_cost": 320_000, "expected_profit": 890_000},
        {"segment": "Премиум", "category": "Путешествия", "rate_pct": 7, "budget_cost": 410_000, "expected_profit": 1_120_000},
        {"segment": "Автомобилисты", "category": "АЗС", "rate_pct": 5, "budget_cost": 280_000, "expected_profit": 640_000},
        {"segment": "Автомобилисты", "category": "Супермаркеты", "rate_pct": 2, "budget_cost": 190_000, "expected_profit": 410_000},
        {"segment": "Семейные", "category": "Супермаркеты", "rate_pct": 3, "budget_cost": 210_000, "expected_profit": 520_000},
        {"segment": "Экономные", "category": "Без предложения", "rate_pct": 0, "budget_cost": 0, "expected_profit": 0},
    ])
    return mock, False


@st.cache_data
def load_profiles_data() -> tuple[pd.DataFrame, bool]:
    if PROFILES_CSV.exists():
        return pd.read_csv(PROFILES_CSV), True
    # Мок-данные до 13:00
    mock = pd.DataFrame([
        {"segment": "Премиум", "users_count": 210, "avg_monthly_spend": 145_000, "avg_check": 4_200, "tx_per_month": 34, "top_category": "Рестораны"},
        {"segment": "Автомобилисты", "users_count": 380, "avg_monthly_spend": 68_000, "avg_check": 1_950, "tx_per_month": 35, "top_category": "АЗС"},
        {"segment": "Семейные", "users_count": 520, "avg_monthly_spend": 54_000, "avg_check": 1_300, "tx_per_month": 41, "top_category": "Супермаркеты"},
        {"segment": "Экономные", "users_count": 425, "avg_monthly_spend": 21_000, "avg_check": 650, "tx_per_month": 32, "top_category": "Супермаркеты"},
    ])
    return mock, False


def fmt_rub(val: float) -> str:
    return f"{val:,.0f} ₽".replace(",", " ")


df_offers, is_real_offers = load_dashboard_data()
df_profiles, is_real_profiles = load_profiles_data()

# === ШАПКА ===
st.title("Дашборд программы кешбэка (Q4 2025)")
if not is_real_offers or not is_real_profiles:
    st.caption("Режим черновика: часть данных тестовая. Реальные файлы подхватятся автоматически из data/output/.")

# === САЙДБАР С ФИЛЬТРАМИ ===
st.sidebar.header("Фильтры")
all_segments = sorted(df_offers["segment"].dropna().unique().tolist())
all_categories = sorted(df_offers["category"].dropna().unique().tolist())

selected_segments = st.sidebar.multiselect("Сегменты", all_segments, default=all_segments)
selected_categories = st.sidebar.multiselect("Категории", all_categories, default=all_categories)

filtered_offers = df_offers[
    df_offers["segment"].isin(selected_segments) &
    df_offers["category"].isin(selected_categories)
]
filtered_profiles = df_profiles[df_profiles["segment"].isin(selected_segments)]

# === ВКЛАДКИ ===
tab1, tab2 = st.tabs(["Предложения и бюджет", "Портрет сегментов"])

with tab1:
    if filtered_offers.empty:
        st.warning("По выбранным фильтрам нет данных. Выберите хотя бы один сегмент и категорию.")
    else:
        total_cost = filtered_offers["budget_cost"].sum()
        total_profit = filtered_offers["expected_profit"].sum()
        budget_share = (total_cost / TOTAL_BUDGET_LIMIT) if TOTAL_BUDGET_LIMIT > 0 else 0
        roi = (total_profit / total_cost) if total_cost > 0 else 0

        # KPI-карточки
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
        p1, p2, p3 = st.columns(3)
        p1.metric("Клиентов в выборке", f"{int(filtered_profiles['users_count'].sum()):,}".replace(",", " "))
        p2.metric("Средние траты / мес", fmt_rub(filtered_profiles["avg_monthly_spend"].mean()))
        p3.metric("Средний чек", fmt_rub(filtered_profiles["avg_check"].mean()))

        st.divider()

        col_a, col_b = st.columns(2)
        with col_a:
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
                labels={"segment": "Сегмент", "avg_monthly_spend": "Траты в месяц (₽)"},
            )
            st.plotly_chart(fig_spend, use_container_width=True)

        st.subheader("Сводный профиль сегментов")
        st.dataframe(
            filtered_profiles.rename(columns={
                "segment": "Сегмент",
                "users_count": "Клиентов",
                "avg_monthly_spend": "Траты / мес (₽)",
                "avg_check": "Средний чек (₽)",
                "tx_per_month": "Покупок / мес",
                "top_category": "Топ-категория",
            }),
            use_container_width=True,
            hide_index=True,
        )