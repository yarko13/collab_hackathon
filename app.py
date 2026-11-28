from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Персонализация кешбэка — Рост покупок и оборота",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "data" / "output"


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict | None, pd.DataFrame | None]:
    dash_path = OUT_DIR / "dashboard_data.csv"
    prof_path = OUT_DIR / "segments_profile.csv"
    val_path = OUT_DIR / "validation_report.json"
    cmp_path = OUT_DIR / "model_comparison.csv"

    if not dash_path.exists():
        st.error(f"Не найден файл {dash_path}. Сначала запустите python main.py")
        st.stop()

    dash = pd.read_csv(dash_path)
    prof = pd.read_csv(prof_path) if prof_path.exists() else pd.DataFrame()
    val = json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else None
    cmp_df = pd.read_csv(cmp_path) if cmp_path.exists() else None

    # Гарантируем расчёт всех метрик оборота и количества покупок
    rate_frac = (dash["rate_pct"] / 100.0).replace(0, np.nan)
    dash["base_spend_3m"] = (dash["budget_cost"] / rate_frac).fillna(0.0)

    if "delta_turnover" not in dash.columns:
        if "uplift_pct" in dash.columns:
            dash["delta_turnover"] = dash["base_spend_3m"] * (dash["uplift_pct"] / 100.0)
        else:
            dash["delta_turnover"] = 0.0

    dash["new_spend_3m"] = dash["base_spend_3m"] + dash["delta_turnover"]

    if "uplift_pct" not in dash.columns:
        dash["uplift_pct"] = np.where(
            dash["base_spend_3m"] > 0,
            (dash["delta_turnover"] / dash["base_spend_3m"]) * 100.0,
            0.0,
        )

    if "turnover_per_rub" not in dash.columns:
        dash["turnover_per_rub"] = np.where(
            dash["budget_cost"] > 0,
            dash["delta_turnover"] / dash["budget_cost"],
            0.0,
        )

    # Подтягиваем средний чек и число клиентов из профиля сегментов для оценки доп. покупок (транзакций)
    if not prof.empty and "segment_id" in prof.columns:
        merge_cols = [c for c in ("segment_id", "users_count", "avg_check_median", "tx_per_month_median") if c in prof.columns]
        dash = dash.merge(prof[merge_cols], on="segment_id", how="left")
        avg_chk = dash["avg_check_median"].replace(0, np.nan)
        dash["base_tx_3m"] = (dash["base_spend_3m"] / avg_chk).fillna(0.0)
        dash["extra_tx_3m"] = (dash["delta_turnover"] / avg_chk).fillna(0.0)
        dash["new_tx_3m"] = dash["base_tx_3m"] + dash["extra_tx_3m"]
    else:
        dash["users_count"] = 0
        dash["avg_check_median"] = 0.0
        dash["base_tx_3m"] = 0.0
        dash["extra_tx_3m"] = 0.0
        dash["new_tx_3m"] = 0.0

    return dash, prof, val, cmp_df


dash_df, prof_df, val_report, cmp_df = load_data()

# --- Сайдбар с фильтрами ---
st.sidebar.header("Фильтры дашборда")

all_segments = sorted(dash_df["segment"].dropna().unique().tolist())
selected_segments = st.sidebar.multiselect(
    "Сегменты клиентов",
    options=all_segments,
    default=all_segments,
)

all_categories = sorted(dash_df["category"].dropna().unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Категории покупок",
    options=all_categories,
    default=all_categories,
)

if not selected_segments or not selected_categories:
    st.warning("Выберите хотя бы один сегмент и одну категорию в фильтрах слева.")
    st.stop()

filtered = dash_df[
    dash_df["segment"].isin(selected_segments)
    & dash_df["category"].isin(selected_categories)
].copy()

if filtered.empty:
    st.warning("Для выбранной комбинации сегментов и категорий нет назначенных предложений.")
    st.stop()

# --- Заголовок ---
st.title("Персонализация кешбэка: рост покупок и оборота")
st.caption(
    "Оптимизация категорий и ставок по сегментам на 4 квартал 2025 (окт–дек) "
    "с фокусом на максимальный прирост количества покупок и оборота в рамках бюджета."
)

# --- Верхний ряд KPI ---
total_base_spend = float(filtered["base_spend_3m"].sum())
total_delta_turnover = float(filtered["delta_turnover"].sum())
total_new_spend = float(filtered["new_spend_3m"].sum())
total_budget = float(filtered["budget_cost"].sum())
total_extra_tx = float(filtered["extra_tx_3m"].sum())
total_base_tx = float(filtered["base_tx_3m"].sum())
weighted_uplift_pct = (total_delta_turnover / total_base_spend * 100.0) if total_base_spend > 0 else 0.0
turnover_per_rub = (total_delta_turnover / total_budget) if total_budget > 0 else 0.0

budget_limit = 383128.15
if val_report and "summary" in val_report:
    budget_limit = float(val_report["summary"].get("budget_limit_rub", budget_limit))
budget_util_pct = (total_budget / budget_limit * 100.0) if budget_limit > 0 else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Прирост оборота (3 мес.)",
    f"+{total_delta_turnover:,.0f} ₽",
    f"+{weighted_uplift_pct:.1f}% к базовому обороту",
)
k2.metric(
    "Доп. покупок (оценка)",
    f"+{total_extra_tx:,.0f} шт.",
    f"с {total_base_tx:,.0f} до {total_base_tx + total_extra_tx:,.0f} покупок",
)
k3.metric(
    "Отдача на 1 ₽ бюджета",
    f"{turnover_per_rub:.2f} ₽",
    "новых покупок на каждый 1 ₽ кешбэка",
)
k4.metric(
    "Бюджет (выборка / лимит)",
    f"{total_budget:,.0f} ₽",
    f"{budget_util_pct:.1f}% от лимита {budget_limit:,.0f} ₽",
)

st.divider()

# --- Вкладки ---
tab_growth, tab_matrix, tab_segments, tab_validation = st.tabs([
    "Рост покупок и оборота",
    "Ставки и бюджет",
    "Портреты сегментов",
    "Валидация и правила",
])

# === ВКЛАДКА 1: РОСТ ПОКУПОК И ОБОРОТА ===
with tab_growth:
    col1, col2 = st.columns(2)

    # График 1: До и После по обороту в разрезе сегментов
    with col1:
        seg_agg = (
            filtered.groupby("segment", as_index=False)
            .agg(
                base_spend_3m=("base_spend_3m", "sum"),
                new_spend_3m=("new_spend_3m", "sum"),
                delta_turnover=("delta_turnover", "sum"),
                extra_tx_3m=("extra_tx_3m", "sum"),
                base_tx_3m=("base_tx_3m", "sum"),
                budget_cost=("budget_cost", "sum"),
            )
            .sort_values("delta_turnover", ascending=False)
        )
        seg_agg["uplift_pct"] = np.where(
            seg_agg["base_spend_3m"] > 0,
            seg_agg["delta_turnover"] / seg_agg["base_spend_3m"] * 100.0,
            0.0,
        )

        fig_before_after = go.Figure()
        fig_before_after.add_trace(
            go.Bar(
                name="Базовый оборот (без кешбэка)",
                x=seg_agg["segment"],
                y=seg_agg["base_spend_3m"],
                marker_color="#94A3B8",
                text=seg_agg["base_spend_3m"].map(lambda v: f"{v/1e6:.2f}M"),
                textposition="auto",
            )
        )
        fig_before_after.add_trace(
            go.Bar(
                name="Оборот с кешбэком (прогноз)",
                x=seg_agg["segment"],
                y=seg_agg["new_spend_3m"],
                marker_color="#10B981",
                text=[
                    f"{v/1e6:.2f}M (+{u:.0f}%)"
                    for v, u in zip(seg_agg["new_spend_3m"], seg_agg["uplift_pct"])
                ],
                textposition="auto",
            )
        )
        fig_before_after.update_layout(
            title="Оборот покупок по сегментам: ДО и ПОСЛЕ кешбэка (3 мес.)",
            barmode="group",
            yaxis_title="Оборот, ₽",
            xaxis_title="",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=430,
        )
        st.plotly_chart(fig_before_after, use_container_width=True)

    # График 2: Доп. количество покупок (транзакций) по сегментам
    with col2:
        seg_tx = seg_agg.sort_values("extra_tx_3m", ascending=True)
        fig_tx = px.bar(
            seg_tx,
            x="extra_tx_3m",
            y="segment",
            orientation="h",
            color="extra_tx_3m",
            color_continuous_scale="Teal",
            text=seg_tx["extra_tx_3m"].map(lambda v: f"+{v:,.0f} покупок"),
            title="Оценка прироста количества покупок (транзакций за 3 мес.)",
            labels={"extra_tx_3m": "Дополнительные покупки, шт.", "segment": ""},
            height=430,
        )
        fig_tx.update_layout(coloraxis_showscale=False)
        fig_tx.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(fig_tx, use_container_width=True)

    col3, col4 = st.columns(2)

    # График 3: Прирост оборота по категориям
    with col3:
        cat_agg = (
            filtered.groupby("category", as_index=False)
            .agg(
                delta_turnover=("delta_turnover", "sum"),
                base_spend_3m=("base_spend_3m", "sum"),
                budget_cost=("budget_cost", "sum"),
                extra_tx_3m=("extra_tx_3m", "sum"),
            )
            .sort_values("delta_turnover", ascending=True)
        )
        cat_agg["uplift_pct"] = np.where(
            cat_agg["base_spend_3m"] > 0,
            cat_agg["delta_turnover"] / cat_agg["base_spend_3m"] * 100.0,
            0.0,
        )
        fig_cat = px.bar(
            cat_agg,
            x="delta_turnover",
            y="category",
            orientation="h",
            color="uplift_pct",
            color_continuous_scale="Viridis",
            text=[
                f"+{v/1e6:.2f}M ₽ (+{u:.0f}%)"
                for v, u in zip(cat_agg["delta_turnover"], cat_agg["uplift_pct"])
            ],
            title="Прирост оборота по категориям и средний Uplift (%)",
            labels={
                "delta_turnover": "Прирост оборота, ₽",
                "category": "",
                "uplift_pct": "Uplift, %",
            },
            height=430,
        )
        fig_cat.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(fig_cat, use_container_width=True)

    # График 4: Пузырьковая диаграмма эффективности (Бюджет vs Прирост покупок)
    with col4:
        fig_bubble = px.scatter(
            filtered,
            x="budget_cost",
            y="delta_turnover",
            size="uplift_pct",
            color="segment",
            hover_name="category",
            hover_data={
                "rate_pct": True,
                "uplift_pct": ":.1f",
                "turnover_per_rub": ":.2f",
                "extra_tx_3m": ":,.0f",
                "budget_cost": ":,.0f",
                "delta_turnover": ":,.0f",
            },
            title="Эффективность предложений: Бюджет vs Прирост оборота (размер = Uplift %)",
            labels={
                "budget_cost": "Расход бюджета, ₽",
                "delta_turnover": "Прирост оборота, ₽",
                "segment": "Сегмент",
                "rate_pct": "Ставка, %",
                "uplift_pct": "Uplift, %",
                "turnover_per_rub": "₽ оборота на 1 ₽ бюджета",
                "extra_tx_3m": "Доп. покупок, шт.",
            },
            height=430,
        )
        st.plotly_chart(fig_bubble, use_container_width=True)

# === ВКЛАДКА 2: СТАВКИ И БЮДЖЕТ ===
with tab_matrix:
    m1, m2 = st.columns([1.3, 1.0])

    with m1:
        pivot_rates = filtered.pivot_table(
            index="segment",
            columns="category",
            values="rate_pct",
            aggfunc="max",
            fill_value=0,
        )
        fig_heat = px.imshow(
            pivot_rates,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            title="Матрица назначенных ставок кешбэка (Сегмент x Категория, %)",
            labels=dict(x="Категория", y="Сегмент", color="Ставка, %"),
            height=400,
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    with m2:
        bud_seg = filtered.groupby("segment", as_index=False)["budget_cost"].sum()
        fig_pie = px.pie(
            bud_seg,
            names="segment",
            values="budget_cost",
            hole=0.45,
            title="Распределение расчётного бюджета по сегментам",
            height=400,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("Детальная таблица предложений")
    display_cols = [
        "segment_id",
        "segment",
        "category",
        "rate_pct",
        "budget_cost",
        "delta_turnover",
        "extra_tx_3m",
        "uplift_pct",
        "turnover_per_rub",
    ]
    display_cols = [c for c in display_cols if c in filtered.columns]
    table_df = filtered[display_cols].sort_values(["segment_id", "delta_turnover"], ascending=[True, False]).copy()
    st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "segment_id": "ID",
            "segment": "Сегмент",
            "category": "Категория",
            "rate_pct": st.column_config.NumberColumn("Ставка", format="%d%%"),
            "budget_cost": st.column_config.NumberColumn("Бюджет, ₽", format="%,.0f ₽"),
            "delta_turnover": st.column_config.NumberColumn("Прирост оборота, ₽", format="+%,.0f ₽"),
            "extra_tx_3m": st.column_config.NumberColumn("Доп. покупки", format="+%,.0f шт."),
            "uplift_pct": st.column_config.NumberColumn("Uplift", format="+%.1f%%"),
            "turnover_per_rub": st.column_config.NumberColumn("Оборот / 1 ₽", format="%.2f ₽"),
        },
    )

# === ВКЛАДКА 3: ПОРТРЕТЫ СЕГМЕНТОВ ===
with tab_segments:
    if prof_df.empty:
        st.info("Файл data/output/segments_profile.csv не найден.")
    else:
        prof_active = prof_df[prof_df["segment_id"] != 0].copy()
        p1, p2 = st.columns(2)
        with p1:
            fig_spend = px.bar(
                prof_active,
                x="segment_name",
                y="monthly_spend_median",
                color="avg_check_median",
                color_continuous_scale="Mint",
                text=prof_active["monthly_spend_median"].map(lambda v: f"{v:,.0f} ₽"),
                title="Медианные траты в месяц и средний чек по сегментам (2024)",
                labels={
                    "segment_name": "",
                    "monthly_spend_median": "Траты в месяц (медиана), ₽",
                    "avg_check_median": "Ср. чек, ₽",
                },
                height=400,
            )
            fig_spend.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(fig_spend, use_container_width=True)

        with p2:
            fig_freq = px.bar(
                prof_active,
                x="segment_name",
                y="tx_per_month_median",
                color="online_share_median",
                color_continuous_scale="Purples",
                text=prof_active["tx_per_month_median"].map(lambda v: f"{v:.1f} / мес"),
                title="Частота покупок в месяц и доля онлайн-платежей",
                labels={
                    "segment_name": "",
                    "tx_per_month_median": "Покупок в месяц (медиана)",
                    "online_share_median": "Доля онлайн",
                },
                height=400,
            )
            fig_freq.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(fig_freq, use_container_width=True)

        st.subheader("Полный профиль всех 6 сегментов (включая спящих)")
        st.dataframe(prof_df, use_container_width=True, hide_index=True)

# === ВКЛАДКА 4: ВАЛИДАЦИЯ И ПРАВИЛА ===
with tab_validation:
    if val_report is None:
        st.info("Файл data/output/validation_report.json не найден. Запустите src/04_validate.py.")
    else:
        summary = val_report.get("summary", {})
        is_valid = bool(val_report.get("valid", False))
        if is_valid:
            st.success("Все проверки offer_rules.json пройдены. Файл submission.csv готов к сдаче.")
        else:
            st.error("Обнаружены нарушения правил offer_rules.json.")

        v1, v2, v3 = st.columns(3)
        v1.metric("Строк в submission.csv", f"{summary.get('rows_count', 0):,}")
        v2.metric("Охвачено клиентов", f"{summary.get('unique_users', 0):,}")
        v3.metric(
            "Использование официального бюджета",
            f"{summary.get('budget_utilization_pct', 0):.2f}%",
            f"{summary.get('budget_used_rub', 0):,.2f} / {summary.get('budget_limit_rub', 0):,.2f} ₽",
        )

        checks_df = pd.DataFrame(val_report.get("checks", []))
        if not checks_df.empty:
            st.dataframe(checks_df, use_container_width=True, hide_index=True)
