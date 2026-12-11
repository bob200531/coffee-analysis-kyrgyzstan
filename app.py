
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import textwrap



# 1. НАСТРОЙКИ САЙТА


st.set_page_config(
    page_title="Анализ заведений Кыргызстана",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "final_dataset_readable.csv"


# ==========================================
# 2. ЗАГРУЗКА ДАННЫХ


@st.cache_data
def load_data():
    if not DATASET_PATH.exists():
        raise FileNotFoundError("Файл dataset.csv не найден!")

    try:
        return pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(DATASET_PATH, encoding="cp1251")


try:
    df = load_data()

except Exception as error:
    st.error(f"Ошибка загрузки данных: {error}")
    st.stop()



# 3. БОКОВОЕ МЕНЮ


st.sidebar.title("📊 Меню проекта")

def open_prediction_page():
    st.session_state["page_navigation"] = "Прогноз популярности"


page = st.sidebar.radio(
    "Выберите раздел:",
    [
        "Главная",
        "База данных",
        "Регрессия",
        "Классификация",
        "Кластеризация",
        "Прогноз популярности",
        "Результаты моделей",
        "Центр оценки моделей",
        "Проверка Train/Test",
        "Интерпретация результатов",
        "Вариант Coffee Analytics",
        "Анимация алгоритмов",
    ],
    key="page_navigation"
)



# ==========================================
# 4. ГЛАВНАЯ СТРАНИЦА


# ==========================================
# 4. ГЛАВНАЯ СТРАНИЦА
# ==========================================

import textwrap
import streamlit as st

if page == "Главная":

    # ======================================
    # ГЛАВНАЯ ОБЛОЖКА
    # ======================================

    st.markdown("""
    <style>
    .hero-coffee {
        background: linear-gradient(
            120deg,
            #211812 0%,
            #39271B 55%,
            #614126 100%
        );
        border: 1px solid #765333;
        border-radius: 22px;
        padding: 48px 42px;
        margin-bottom: 25px;
        animation: appear 0.8s ease-out;
    }

    .hero-label {
        color: #DDA15E;
        font-size: 14px;
        letter-spacing: 3px;
        text-transform: uppercase;
        margin-bottom: 18px;
    }

    .hero-title {
        color: #F4EBDD;
        font-size: 48px;
        font-weight: 800;
        margin-bottom: 12px;
    }

    .hero-description {
        color: #D8C8B5;
        font-size: 18px;
        line-height: 1.7;
        max-width: 750px;
    }

    .hero-tag {
        display: inline-block;
        background: #493126;
        color: #E5B477;
        padding: 8px 15px;
        border-radius: 20px;
        margin-top: 18px;
        margin-right: 8px;
        font-size: 13px;
    }

    @keyframes appear {
        from {
            opacity: 0;
            transform: translateY(18px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    </style>
    """, unsafe_allow_html=True)

    hero_html = textwrap.dedent("""
    <div class="hero-coffee">
        <div class="hero-label">COFFEE ANALYTICS · KYRGYZSTAN</div>
        <div class="hero-title">☕ Coffee Analytics</div>
        <div class="hero-description">
            Интеллектуальная аналитическая система для исследования кофеен Бишкека.<br><br>
            Изучайте рынок, сравнивайте заведения, анализируйте популярность и используйте машинное обучение для прогнозирования.
        </div>
        <div>
            <span class="hero-tag">Анализ данных</span>
            <span class="hero-tag">Machine Learning</span>
            <span class="hero-tag">Прогнозирование</span>
        </div>
    </div>
    """)

    st.markdown(hero_html, unsafe_allow_html=True)

    # ======================================
    # КНОПКА ПРОГНОЗА
    # ======================================

    st.button(
        "☕ Открыть прогноз популярности кофейни",
        on_click=open_prediction_page,
        use_container_width=True
    )

    st.divider()



    # ======================================
    # 1. ПОДГОТОВКА ДАННЫХ
    # ======================================

    home_df = df.copy()

    # Преобразуем числовые столбцы
    home_df["Рейтинг"] = pd.to_numeric(
        home_df["Рейтинг"],
        errors="coerce"
    )

    home_df["Количество отзывов"] = pd.to_numeric(
        home_df["Количество отзывов"],
        errors="coerce"
    )

    home_df["Широта"] = pd.to_numeric(
        home_df["Широта"],
        errors="coerce"
    )

    home_df["Долгота"] = pd.to_numeric(
        home_df["Долгота"],
        errors="coerce"
    )

    # ======================================
    # 2. ФИЛЬТРЫ
    # ======================================
    import textwrap
    import streamlit as st

    st.markdown("""
    <style>
    .filter-panel {
        background: linear-gradient(135deg, #211812 0%, #2F2017 100%);
        border: 1px solid #765333;
        border-radius: 18px;
        padding: 20px 24px 16px 24px;
        margin-top: 8px;
        margin-bottom: 18px;
    }

    .filter-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        margin-bottom: 14px;
    }

    .filter-title {
        color: #F4EBDD;
        font-size: 21px;
        font-weight: 700;
        margin: 0;
    }

    .filter-subtitle {
        color: #CBB79E;
        font-size: 13px;
        margin-top: 2px;
    }

    .filter-count-badge {
        background: #493126;
        border: 1px solid #8A603B;
        color: #E5B477;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 600;
        white-space: nowrap;
    }

    /* Акцентный цвет ползунка рейтинга в кофейно-золотой гамме */
    div[data-testid="stSlider"] [data-baseweb="slider"] > div > div:nth-child(2) {
        background-color: #DDA15E !important;
    }

    div[data-testid="stSlider"] [role="slider"] {
        background-color: #F4EBDD !important;
        border: 2px solid #DDA15E !important;
    }
    </style>
    """, unsafe_allow_html=True)

    # Инициализация ключей фильтров для удобного сброса
    for key, default_val in [
        ("filter_district", "Все районы"),
        ("filter_coffee_type", "Все типы"),
        ("filter_category", "Все категории"),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default_val

    filtered_df = home_df.copy()

    # Предварительный расчёт фильтрации, чтобы актуальное число сразу попало в шапку панели
    districts = sorted(home_df["Район"].dropna().unique().tolist())
    coffee_types = sorted(home_df["Тип кофейни"].dropna().unique().tolist())
    categories = sorted(home_df["Описание"].dropna().unique().tolist())

    rating_values = home_df["Рейтинг"].dropna()
    has_rating_slider = not rating_values.empty and float(rating_values.min()) < float(rating_values.max())

    if has_rating_slider:
        min_rating = round(float(rating_values.min()), 1)
        max_rating = round(float(rating_values.max()), 1)
        if "filter_rating" not in st.session_state:
            st.session_state["filter_rating"] = (min_rating, max_rating)

    # Применяем текущие значения фильтров
    curr_district = st.session_state["filter_district"]
    curr_type = st.session_state["filter_coffee_type"]
    curr_category = st.session_state["filter_category"]

    if curr_district != "Все районы":
        filtered_df = filtered_df[filtered_df["Район"] == curr_district]

    if curr_type != "Все типы":
        filtered_df = filtered_df[filtered_df["Тип кофейни"] == curr_type]

    if curr_category != "Все категории":
        filtered_df = filtered_df[filtered_df["Описание"] == curr_category]

    if has_rating_slider:
        r_min, r_max = st.session_state["filter_rating"]
        filtered_df = filtered_df[filtered_df["Рейтинг"].between(r_min, r_max)]

    # Шапка панели фильтрации
    panel_header_html = textwrap.dedent(f"""
    <div class="filter-panel">
        <div class="filter-header">
            <div>
                <div class="filter-title">🔎 Фильтрация заведений</div>
                <div class="filter-subtitle">Подберите кофейни Бишкека по локации, формату, категории и рейтингу</div>
            </div>
            <div class="filter-count-badge">
                Найдено: {len(filtered_df)} из {len(home_df)}
            </div>
        </div>
    </div>
    """)
    st.markdown(panel_header_html, unsafe_allow_html=True)

    # Ряд выпадающих фильтров
    filter_col1, filter_col2, filter_col3 = st.columns(3)

    with filter_col1:
        st.selectbox(
            "📍 Район",
            ["Все районы"] + districts,
            key="filter_district"
        )

    with filter_col2:
        st.selectbox(
            "☕ Тип кофейни",
            ["Все типы"] + coffee_types,
            key="filter_coffee_type"
        )

    with filter_col3:
        st.selectbox(
            "🏢 Категория",
            ["Все категории"] + categories,
            key="filter_category"
        )

    # Слайдер рейтинга + кнопка сброса в одной строке
    if has_rating_slider:
        slider_col, reset_col = st.columns([4, 1], vertical_alignment="bottom")

        with slider_col:
            st.slider(
                "⭐ Диапазон рейтинга",
                min_value=min_rating,
                max_value=max_rating,
                step=0.1,
                key="filter_rating"
            )

        with reset_col:
            def reset_filters():
                st.session_state["filter_district"] = "Все районы"
                st.session_state["filter_coffee_type"] = "Все типы"
                st.session_state["filter_category"] = "Все категории"
                st.session_state["filter_rating"] = (min_rating, max_rating)


            st.button(
                "↺ Сбросить",
                on_click=reset_filters,
                use_container_width=True
            )

    st.divider()


    # ======================================
    # 3. ОСНОВНЫЕ ПОКАЗАТЕЛИ
    # ======================================

    st.markdown("""
    <style>
    .kpi-section-header {
        margin-top: 6px;
        margin-bottom: 16px;
    }

    .kpi-section-title {
        color: #F4EBDD;
        font-size: 22px;
        font-weight: 700;
        margin: 0;
    }

    .kpi-section-subtitle {
        color: #CBB79E;
        font-size: 13px;
        margin-top: 3px;
    }

    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 16px;
        margin-bottom: 12px;
    }

    @media (max-width: 900px) {
        .kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    @media (max-width: 520px) {
        .kpi-grid {
            grid-template-columns: 1fr;
        }
    }

    .kpi-card {
        background: linear-gradient(145deg, #211812 0%, #312117 100%);
        border: 1px solid #765333;
        border-radius: 18px;
        padding: 20px 22px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }

    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: #DDA15E;
    }

    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
    }

    .kpi-label {
        color: #D8C8B5;
        font-size: 13px;
        font-weight: 500;
    }

    .kpi-icon {
        background: #493126;
        color: #E5B477;
        width: 32px;
        height: 32px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 15px;
    }

    .kpi-value {
        color: #F4EBDD;
        font-size: 32px;
        font-weight: 800;
        line-height: 1.15;
        margin-bottom: 8px;
    }

    .kpi-delta {
        color: #DDA15E;
        font-size: 12px;
        font-weight: 500;
    }

    .kpi-empty {
        background: #261B14;
        border: 1px dashed #8A603B;
        border-radius: 16px;
        padding: 22px;
        color: #E5B477;
        font-size: 15px;
        text-align: center;
        margin-bottom: 12px;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(textwrap.dedent("""
    <div class="kpi-section-header">
        <div class="kpi-section-title">📌 Основные показатели</div>
        <div class="kpi-section-subtitle">Ключевые метрики по выбранной выборке кофеен Бишкека</div>
    </div>
    """), unsafe_allow_html=True)

    if filtered_df.empty:
        st.markdown(textwrap.dedent("""
        <div class="kpi-empty">
            ☕ По выбранным фильтрам заведения не найдены. Попробуйте смягчить условия поиска.
        </div>
        """), unsafe_allow_html=True)
    else:
        total_count = len(filtered_df)
        all_count = len(home_df)
        share_pct = (total_count / all_count * 100) if all_count > 0 else 0

        unique_names = filtered_df["Наименование"].nunique()
        chains_hint = f"Сетей и брендов ({unique_names / total_count * 100:.0f}% уникальности)" if total_count > 0 else ""

        average_rating = filtered_df["Рейтинг"].mean()
        overall_rating = home_df["Рейтинг"].mean()
        if pd.notna(average_rating):
            rating_str = f"{average_rating:.2f}"
            diff_rating = average_rating - overall_rating
            rating_hint = f"{diff_rating:+.2f} к среднему по базе ({overall_rating:.2f})"
        else:
            rating_str = "Нет данных"
            rating_hint = "Оценки отсутствуют"

        average_reviews = filtered_df["Количество отзывов"].mean()
        overall_reviews = home_df["Количество отзывов"].mean()
        if pd.notna(average_reviews):
            reviews_str = f"{average_reviews:.0f}"
            diff_reviews = average_reviews - overall_reviews
            reviews_hint = f"{diff_reviews:+.0f} к среднему по базе ({overall_reviews:.0f})"
        else:
            reviews_str = "Нет данных"
            reviews_hint = "Отзывы отсутствуют"

        kpi_cards_html = textwrap.dedent(f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Всего заведений</span>
                    <span class="kpi-icon">🏪</span>
                </div>
                <div class="kpi-value">{total_count}</div>
                <div class="kpi-delta">{share_pct:.1f}% от всех {all_count} точек</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Уникальных названий</span>
                    <span class="kpi-icon">🏷️</span>
                </div>
                <div class="kpi-value">{unique_names}</div>
                <div class="kpi-delta">{chains_hint}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Средний рейтинг</span>
                    <span class="kpi-icon">⭐</span>
                </div>
                <div class="kpi-value">{rating_str}</div>
                <div class="kpi-delta">{rating_hint}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Среднее число отзывов</span>
                    <span class="kpi-icon">💬</span>
                </div>
                <div class="kpi-value">{reviews_str}</div>
                <div class="kpi-delta">{reviews_hint}</div>
            </div>
        </div>
        """)

        st.markdown(kpi_cards_html, unsafe_allow_html=True)

    st.divider()

    # ======================================
    # 4. АНАЛИТИЧЕСКИЕ ГРАФИКИ
    # ======================================

    # Единая кофейно-золотая палитра для графиков
    COFFEE_PALETTE = [
        "#DDA15E",
        "#E5B477",
        "#BC6C25",
        "#A47148",
        "#8A5A44",
        "#D4A373",
        "#C08552",
        "#9C6644",
        "#E6CCB2",
        "#7F5539",
    ]


    def style_coffee_chart(fig, is_pie: bool = False):
        """Применяет единую тёмную кофейную тему к графикам Plotly."""
        fig.update_layout(
            paper_bgcolor="rgba(0, 0, 0, 0)",
            plot_bgcolor="rgba(33, 24, 18, 0.55)",
            font=dict(color="#F4EBDD", size=13),
            title=dict(
                font=dict(color="#F4EBDD", size=17),
                x=0.01,
                xanchor="left",
            ),
            margin=dict(t=52, b=36, l=20, r=20),
            legend=dict(
                bgcolor="rgba(33, 24, 18, 0.75)",
                bordercolor="#765333",
                borderwidth=1,
                font=dict(color="#E5D6C3", size=12),
            ),
        )

        if not is_pie:
            fig.update_xaxes(
                showgrid=True,
                gridcolor="rgba(118, 83, 51, 0.25)",
                linecolor="#765333",
                tickfont=dict(color="#D8C8B5"),
                title_font=dict(color="#E5B477"),
            )
            fig.update_yaxes(
                showgrid=True,
                gridcolor="rgba(118, 83, 51, 0.25)",
                linecolor="#765333",
                tickfont=dict(color="#D8C8B5"),
                title_font=dict(color="#E5B477"),
            )
        return fig


    st.markdown("""
    <style>
    /* Стилизация вкладок */
    div[data-baseweb="tab-list"] {
        gap: 10px;
        background-color: #211812;
        padding: 8px;
        border-radius: 16px;
        border: 1px solid #765333;
        margin-bottom: 18px;
    }

    button[data-baseweb="tab"] {
        border-radius: 11px !important;
        padding: 8px 18px !important;
        color: #D8C8B5 !important;
        font-weight: 600 !important;
        background-color: transparent !important;
        border: none !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #493126 0%, #614126 100%) !important;
        color: #F4EBDD !important;
        border: 1px solid #DDA15E !important;
    }

    div[data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Заголовки аналитических блоков и карточки графиков */
    .analytics-block-header {
        margin-top: 6px;
        margin-bottom: 12px;
    }

    .analytics-block-title {
        color: #F4EBDD;
        font-size: 20px;
        font-weight: 700;
        margin: 0;
    }

    .analytics-block-subtitle {
        color: #CBB79E;
        font-size: 13px;
        margin-top: 2px;
    }

    .analytics-note {
        background: linear-gradient(135deg, #211812 0%, #312117 100%);
        border-left: 4px solid #DDA15E;
        border-top: 1px solid #765333;
        border-right: 1px solid #765333;
        border-bottom: 1px solid #765333;
        border-radius: 14px;
        padding: 16px 20px;
        color: #E5D6C3;
        font-size: 14px;
        line-height: 1.6;
        margin-top: 10px;
        margin-bottom: 16px;
    }

    .analytics-empty {
        background: #261B14;
        border: 1px dashed #8A603B;
        border-radius: 16px;
        padding: 24px;
        color: #E5B477;
        text-align: center;
        font-size: 15px;
    }
    </style>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs([
        "📊 Аналитика",
        "🗺️ Карта",
        "📋 Качество данных"
    ])

    # ======================================
    # ВКЛАДКА 1. АНАЛИТИКА
    # ======================================

    with tab1:
        if filtered_df.empty:
            st.markdown(textwrap.dedent("""
            <div class="analytics-empty">
                ☕ Нет данных для построения графиков по текущим фильтрам.
            </div>
            """), unsafe_allow_html=True)
        else:
            # 1. Распределение по районам
            st.markdown(textwrap.dedent("""
            <div class="analytics-block-header">
                <div class="analytics-block-title">📍 Распределение по районам</div>
                <div class="analytics-block-subtitle">Плотность кофейных точек в разных районах города</div>
            </div>
            """), unsafe_allow_html=True)

            district_data = (
                filtered_df["Район"]
                .value_counts()
                .reset_index()
            )
            district_data.columns = ["Район", "Количество"]

            fig_district = px.bar(
                district_data,
                x="Район",
                y="Количество",
                text="Количество",
                color="Район",
                color_discrete_sequence=COFFEE_PALETTE,
                title="Количество кофеен по районам"
            )
            fig_district.update_traces(
                textposition="outside",
                marker_line_color="#765333",
                marker_line_width=1
            )
            fig_district.update_layout(showlegend=False)
            style_coffee_chart(fig_district)

            st.plotly_chart(fig_district, use_container_width=True)

            st.divider()

            # 2. Типы кофеен и популярные категории
            st.markdown(textwrap.dedent("""
            <div class="analytics-block-header">
                <div class="analytics-block-title">☕ Типы кофеен и категории</div>
                <div class="analytics-block-subtitle">Соотношение сетевых и независимых заведений и топ описаний</div>
            </div>
            """), unsafe_allow_html=True)

            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                type_data = (
                    filtered_df["Тип кофейни"]
                    .value_counts()
                    .reset_index()
                )
                type_data.columns = ["Тип", "Количество"]

                fig_type = px.pie(
                    type_data,
                    names="Тип",
                    values="Количество",
                    color_discrete_sequence=COFFEE_PALETTE,
                    title="Сетевые и независимые кофейни",
                    hole=0.45
                )
                fig_type.update_traces(
                    textposition="inside",
                    textinfo="percent+label",
                    marker=dict(line=dict(color="#211812", width=2))
                )
                style_coffee_chart(fig_type, is_pie=True)

                st.plotly_chart(fig_type, use_container_width=True)

            with chart_col2:
                category_data = (
                    filtered_df["Описание"]
                    .value_counts()
                    .head(10)
                    .reset_index()
                )
                category_data.columns = ["Категория", "Количество"]

                fig_category = px.bar(
                    category_data,
                    x="Количество",
                    y="Категория",
                    orientation="h",
                    color_discrete_sequence=["#DDA15E"],
                    title="Популярные категории",
                    text="Количество"
                )
                fig_category.update_traces(
                    textposition="outside",
                    marker_line_color="#765333",
                    marker_line_width=1
                )
                fig_category.update_layout(
                    yaxis={"categoryorder": "total ascending"},
                    showlegend=False
                )
                style_coffee_chart(fig_category)

                st.plotly_chart(fig_category, use_container_width=True)

            st.divider()

            # 3. Распределение рейтингов
            st.markdown(textwrap.dedent("""
            <div class="analytics-block-header">
                <div class="analytics-block-title">⭐ Распределение рейтингов</div>
                <div class="analytics-block-subtitle">Как распределены пользовательские оценки выбранных заведений</div>
            </div>
            """), unsafe_allow_html=True)

            rating_data = filtered_df[["Рейтинг"]].dropna()

            if not rating_data.empty:
                fig_rating = px.histogram(
                    rating_data,
                    x="Рейтинг",
                    nbins=15,
                    color_discrete_sequence=["#E5B477"],
                    title="Распределение оценок заведений"
                )
                fig_rating.update_traces(
                    marker_line_color="#493126",
                    marker_line_width=1.2
                )
                fig_rating.update_layout(
                    xaxis_title="Рейтинг",
                    yaxis_title="Количество заведений",
                    bargap=0.08
                )
                style_coffee_chart(fig_rating)

                st.plotly_chart(fig_rating, use_container_width=True)

            st.divider()

            # 4. Рейтинг и отзывы
            st.markdown(textwrap.dedent("""
            <div class="analytics-block-header">
                <div class="analytics-block-title">📈 Рейтинг и количество отзывов</div>
                <div class="analytics-block-subtitle">Сопоставление популярности по отзывам и средней оценки</div>
            </div>
            """), unsafe_allow_html=True)

            scatter_data = filtered_df.dropna(
                subset=["Рейтинг", "Количество отзывов"]
            )

            if not scatter_data.empty:
                fig_scatter = px.scatter(
                    scatter_data,
                    x="Количество отзывов",
                    y="Рейтинг",
                    color="Тип кофейни",
                    color_discrete_sequence=COFFEE_PALETTE,
                    hover_name="Наименование",
                    hover_data=["Район"],
                    title="Связь рейтинга и количества отзывов"
                )
                fig_scatter.update_traces(
                    marker=dict(
                        size=9,
                        opacity=0.85,
                        line=dict(width=1, color="#211812")
                    )
                )
                style_coffee_chart(fig_scatter)

                st.plotly_chart(fig_scatter, use_container_width=True)

            st.markdown(textwrap.dedent("""
            <div class="analytics-note">
                💡 <strong>Примечание к графику:</strong> диаграмма показывает распределение рейтингов в зависимости от количества отзывов. Она помогает заметить выбросы и особенности отдельных заведений, но сама по себе не доказывает причинную связь.
            </div>
            """), unsafe_allow_html=True)

            st.divider()

            # ==================================
            # 5. АВТОМАТИЧЕСКИЕ ВЫВОДЫ
            # ==================================

            st.subheader("💡 Краткие выводы")

            insight_col1, insight_col2 = st.columns(2)

            with insight_col1:

                district_counts = (
                    filtered_df["Район"].value_counts()
                )

                if not district_counts.empty:

                    st.info(
                        f"Больше всего заведений находится "
                        f"в районе **{district_counts.index[0]}**: "
                        f"{district_counts.iloc[0]}."
                    )

                coffee_counts = (
                    filtered_df["Тип кофейни"].value_counts()
                )

                if not coffee_counts.empty:

                    st.info(
                        f"Наиболее распространённый тип: "
                        f"**{coffee_counts.index[0]}**."
                    )

            with insight_col2:

                if not rating_data.empty:

                    st.info(
                        f"Максимальный рейтинг: "
                        f"**{rating_data['Рейтинг'].max():.2f}**."
                    )

                reviews = filtered_df[
                    "Количество отзывов"
                ].dropna()

                if not reviews.empty:

                    st.info(
                        f"Максимальное количество отзывов: "
                        f"**{reviews.max():.0f}**."
                    )

    # ======================================
    # ВКЛАДКА 2. КАРТА
    # ======================================
    st.markdown("""
    <style>
    .map-header-panel {
        background: linear-gradient(135deg, #211812 0%, #2F2017 100%);
        border: 1px solid #765333;
        border-radius: 18px;
        padding: 18px 24px;
        margin-top: 6px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }

    .map-header-title {
        color: #F4EBDD;
        font-size: 20px;
        font-weight: 700;
        margin: 0;
    }

    .map-header-subtitle {
        color: #CBB79E;
        font-size: 13px;
        margin-top: 3px;
    }

    .map-badge {
        background: #493126;
        border: 1px solid #8A603B;
        color: #E5B477;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 600;
        white-space: nowrap;
    }

    .map-empty {
        background: #261B14;
        border: 1px dashed #8A603B;
        border-radius: 16px;
        padding: 24px;
        color: #E5B477;
        text-align: center;
        font-size: 15px;
        margin-top: 8px;
    }
    </style>
    """, unsafe_allow_html=True)

    # ======================================
    # ВКЛАДКА 2. КАРТА
    # ======================================

    with tab2:
        map_data = filtered_df.dropna(
            subset=["Широта", "Долгота"]
        ).copy()

        # Ограничиваем карту координатами Кыргызстана
        map_data = map_data[
            map_data["Широта"].between(39, 44)
            & map_data["Долгота"].between(69, 81)
            ]

        map_header_html = textwrap.dedent(f"""
        <div class="map-header-panel">
            <div>
                <div class="map-header-title">🗺️ Расположение кофеен Бишкека</div>
                <div class="map-header-subtitle">География заведений, плотность точек по районам и популярность</div>
            </div>
            <div class="map-badge">
                📍 На карте: {len(map_data)} из {len(filtered_df)}
            </div>
        </div>
        """)
        st.markdown(map_header_html, unsafe_allow_html=True)

        if not map_data.empty:
            map_ctrl1, map_ctrl2 = st.columns([2, 2])

            with map_ctrl1:
                selected_map_style = st.selectbox(
                    "🎨 Стиль карты",
                    options=["carto-darkmatter", "open-street-map", "carto-positron"],
                    format_func=lambda x: {
                        "carto-darkmatter": "Тёмная тема (в стиль интерфейса)",
                        "open-street-map": "Стандартная (OpenStreetMap)",
                        "carto-positron": "Светлая минималистичная",
                    }[x],
                    key="bishkek_map_style",
                )

            with map_ctrl2:
                scale_by_reviews = st.checkbox(
                    "📊 Масштабировать размер точек по количеству отзывов",
                    value=True,
                    key="bishkek_map_scale",
                )

            scatter_kwargs = dict(
                data_frame=map_data,
                lat="Широта",
                lon="Долгота",
                color="Тип кофейни",
                color_discrete_sequence=COFFEE_PALETTE,
                hover_name="Наименование",
                hover_data={
                    "Район": True,
                    "Рейтинг": ":.2f",
                    "Количество отзывов": True,
                    "Широта": False,
                    "Долгота": False,
                },
                center={
                    "lat": float(map_data["Широта"].mean()),
                    "lon": float(map_data["Долгота"].mean()),
                },
                zoom=11.5,
                height=620,
                map_style=selected_map_style,
            )

            if scale_by_reviews and "Количество отзывов" in map_data.columns:
                map_data["_marker_size"] = map_data["Количество отзывов"].fillna(0).clip(lower=5)
                scatter_kwargs["size"] = "_marker_size"
                scatter_kwargs["size_max"] = 22
                scatter_kwargs["hover_data"]["_marker_size"] = False

            fig_map = px.scatter_map(**scatter_kwargs)

            if not scale_by_reviews:
                fig_map.update_traces(marker=dict(size=10, opacity=0.88))
            else:
                fig_map.update_traces(marker=dict(opacity=0.85))

            fig_map.update_layout(
                paper_bgcolor="rgba(0, 0, 0, 0)",
                font=dict(color="#F4EBDD", size=13),
                margin={"r": 0, "t": 10, "l": 0, "b": 0},
                legend=dict(
                    title_text="Тип кофейни",
                    bgcolor="rgba(33, 24, 18, 0.88)",
                    bordercolor="#765333",
                    borderwidth=1,
                    font=dict(color="#F4EBDD", size=12),
                    yanchor="top",
                    y=0.98,
                    xanchor="left",
                    x=0.01,
                ),
            )

            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.markdown(textwrap.dedent("""
            <div class="map-empty">
                🗺️ Нет заведений с корректными координатами для отображения на карте.
            </div>
            """), unsafe_allow_html=True)

    # ======================================
    # ВКЛАДКА 3. КАЧЕСТВО ДАННЫХ
    # ======================================

    with tab3:
        # 1. Информация о датасете
        st.markdown(textwrap.dedent("""
        <div class="quality-section-header">
            <div class="quality-section-title">📋 Информация о датасете</div>
            <div class="quality-section-subtitle">Объём текущей выборки и число признаков</div>
        </div>
        """), unsafe_allow_html=True)

        rows_count = len(filtered_df)
        cols_count = len(filtered_df.columns)
        total_cells = rows_count * cols_count

        st.markdown(textwrap.dedent(f"""
        <div class="kpi-grid" style="grid-template-columns: repeat(2, minmax(0, 1fr));">
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Количество записей</span>
                    <span class="kpi-icon">📄</span>
                </div>
                <div class="kpi-value">{rows_count}</div>
                <div class="kpi-delta">Строк в текущей выборке</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Количество столбцов</span>
                    <span class="kpi-icon">🧱</span>
                </div>
                <div class="kpi-value">{cols_count}</div>
                <div class="kpi-delta">Всего ячеек: {total_cells:,}</div>
            </div>
        </div>
        """), unsafe_allow_html=True)

        st.divider()

        # 2. Пропущенные значения
        st.markdown(textwrap.dedent("""
        <div class="quality-section-header">
            <div class="quality-section-title">🔍 Пропущенные значения</div>
            <div class="quality-section-subtitle">Полнота заполнения полей в выбранных записях</div>
        </div>
        """), unsafe_allow_html=True)

        total_missing = int(filtered_df.isna().sum().sum())
        missing_pct = (total_missing / total_cells * 100) if total_cells > 0 else 0.0

        missing_data = (
            filtered_df.isna()
            .sum()
            .reset_index()
        )
        missing_data.columns = ["Столбец", "Пропущено"]
        missing_data["Доля, %"] = (
            (missing_data["Пропущено"] / rows_count * 100).round(1)
            if rows_count > 0
            else 0.0
        )
        missing_data = missing_data[missing_data["Пропущено"] > 0].sort_values(
            by="Пропущено", ascending=False
        )

        st.markdown(textwrap.dedent(f"""
        <div class="kpi-grid" style="grid-template-columns: repeat(2, minmax(0, 1fr));">
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Всего пропусков</span>
                    <span class="kpi-icon">🕳️</span>
                </div>
                <div class="kpi-value">{total_missing}</div>
                <div class="kpi-delta">{missing_pct:.2f}% от всех ячеек выборки</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Столбцов с пропусками</span>
                    <span class="kpi-icon">📌</span>
                </div>
                <div class="kpi-value">{len(missing_data)}</div>
                <div class="kpi-delta">Из {cols_count} доступных столбцов</div>
            </div>
        </div>
        """), unsafe_allow_html=True)

        if not missing_data.empty:
            st.dataframe(
                missing_data,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.markdown(textwrap.dedent("""
            <div class="quality-ok">
                ✅ Пропущенных значений нет — все поля заполнены.
            </div>
            """), unsafe_allow_html=True)

        st.divider()

        # 3. Повторяющиеся названия и проверка рейтингов
        st.markdown(textwrap.dedent("""
        <div class="quality-section-header">
            <div class="quality-section-title">🔁 Повторы и аномалии рейтингов</div>
            <div class="quality-section-subtitle">Проверка дублей названий и нулевых оценок перед обучением моделей</div>
        </div>
        """), unsafe_allow_html=True)

        duplicate_count = (
            int(filtered_df["Наименование"].duplicated().sum())
            if "Наименование" in filtered_df.columns
            else 0
        )
        zero_ratings = (
            int((filtered_df["Рейтинг"] == 0).sum())
            if "Рейтинг" in filtered_df.columns
            else 0
        )
        zero_pct = (zero_ratings / rows_count * 100) if rows_count > 0 else 0.0

        st.markdown(textwrap.dedent(f"""
        <div class="kpi-grid" style="grid-template-columns: repeat(2, minmax(0, 1fr));">
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Повторных названий</span>
                    <span class="kpi-icon">🏷️</span>
                </div>
                <div class="kpi-value">{duplicate_count}</div>
                <div class="kpi-delta">После первой записи в выборке</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Записей с рейтингом 0</span>
                    <span class="kpi-icon">⭐</span>
                </div>
                <div class="kpi-value">{zero_ratings}</div>
                <div class="kpi-delta">{zero_pct:.1f}% от выбранных заведений</div>
            </div>
        </div>
        """), unsafe_allow_html=True)

        st.markdown(textwrap.dedent("""
        <div class="quality-note">
            💡 <strong>О повторяющихся названиях:</strong> повтор названия не обязательно означает ошибку — это могут быть разные филиалы одной кофейной сети.
        </div>
        """), unsafe_allow_html=True)

        if zero_ratings > 0:
            st.markdown(textwrap.dedent("""
            <div class="quality-warn">
                ⚠️ <strong>Обратите внимание:</strong> нулевой рейтинг может означать отсутствие полноценной оценки или недостаток отзывов. Такие записи стоит отдельно проверить перед обучением моделей.
            </div>
            """), unsafe_allow_html=True)

        st.divider()

        # 4. Просмотр записей
        st.markdown(textwrap.dedent("""
        <div class="quality-section-header">
            <div class="quality-section-title">📄 Просмотр записей</div>
            <div class="quality-section-subtitle">Итоговая таблица с учётом активных фильтров</div>
        </div>
        """), unsafe_allow_html=True)

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True,
        )


# ==========================================
# 5. БАЗА ДАННЫХ

st.markdown("""
<style>
.db-hero {
    background: linear-gradient(120deg, #211812 0%, #39271B 55%, #614126 100%);
    border: 1px solid #765333;
    border-radius: 20px;
    padding: 28px 32px;
    margin-top: 6px;
    margin-bottom: 20px;
}

.db-hero-label {
    color: #DDA15E;
    font-size: 12px;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.db-hero-title {
    color: #F4EBDD;
    font-size: 34px;
    font-weight: 800;
    margin: 0 0 8px 0;
}

.db-hero-desc {
    color: #D8C8B5;
    font-size: 15px;
    line-height: 1.55;
    max-width: 760px;
    margin: 0;
}

.db-section-header {
    margin-top: 6px;
    margin-bottom: 14px;
}

.db-section-title {
    color: #F4EBDD;
    font-size: 20px;
    font-weight: 700;
    margin: 0;
}

.db-section-subtitle {
    color: #CBB79E;
    font-size: 13px;
    margin-top: 2px;
}

.db-empty {
    background: #261B14;
    border: 1px dashed #8A603B;
    border-radius: 16px;
    padding: 20px;
    color: #E5B477;
    text-align: center;
    font-size: 14px;
    margin-bottom: 14px;
}

/* Стилизация кнопки скачивания CSV под кофейную тему */
div[data-testid="stDownloadButton"] > button {
    background: linear-gradient(135deg, #493126 0%, #614126 100%);
    color: #F4EBDD;
    border: 1px solid #DDA15E;
    border-radius: 12px;
    padding: 10px 20px;
    font-weight: 600;
    transition: transform 0.15s ease, border-color 0.15s ease;
}

div[data-testid="stDownloadButton"] > button:hover {
    border-color: #F4EBDD;
    color: #FFFFFF;
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)

if page == "База данных":
    st.markdown(textwrap.dedent("""
    <div class="db-hero">
        <div class="db-hero-label">DATABASE · EXPLORER</div>
        <div class="db-hero-title">🗄️ База данных заведений</div>
        <div class="db-hero-desc">
            Просматривайте, ищите и фильтруйте записи из исходного датасета, а также выгружайте нужную выборку в формате CSV.
        </div>
    </div>
    """), unsafe_allow_html=True)

    filtered_df = df.copy()

    # Инициализация ключей фильтров
    for k, v in [
        ("db_search", ""),
        ("db_city", "Все города"),
        ("db_district", "Все районы"),
        ("db_type", "Все типы"),
    ]:
        if k not in st.session_state:
            st.session_state[k] = v

    st.markdown(textwrap.dedent("""
    <div class="db-section-header">
        <div class="db-section-title">🔎 Поиск и фильтрация</div>
        <div class="db-section-subtitle">Уточните запрос по текстовым полям, локации, типу заведения и рейтингу</div>
    </div>
    """), unsafe_allow_html=True)

    # # Поиск по всем текстовым столбцам
    # search = st.text_input(
    #     "🔎 Поиск по названию или текстовым полям",
    #     placeholder="Например: Espresso, Кофейня, Аламединский...",
    #     key="db_search",
    # )
    #
    # if search:
    #     text_columns = [
    #         column for column in filtered_df.columns
    #         if filtered_df[column].dtype == "object"
    #     ]
    #     if text_columns:
    #         mask = filtered_df[text_columns].apply(
    #             lambda column: column.astype(str).str.contains(
    #                 search,
    #                 case=False,
    #                 na=False
    #             )
    #         ).any(axis=1)
    #         filtered_df = filtered_df[mask]

    search = st.text_input(
        "🔎 Поиск по названию или текстовым полям",
        placeholder="Введите слово и нажмите Enter (например: Бишкек, кофейня, Sierra)",
        key="db_search",
    )

    query = search.strip().lower()

    if query:
        text_columns = [
            col for col in filtered_df.columns
            if filtered_df[col].dtype == "object"
               or pd.api.types.is_string_dtype(filtered_df[col].dtype)
               or isinstance(filtered_df[col].dtype, pd.CategoricalDtype)
        ]

        if text_columns:
            row_matches = pd.Series(False, index=filtered_df.index)
            for col in text_columns:
                s = filtered_df[col].dropna().astype(str).str.lower()
                matched_idx = s.index[s.str.contains(query, regex=False)]
                row_matches.loc[matched_idx] = True

            filtered_df = filtered_df[row_matches]

    # Выпадающие фильтры в 3 колонки
    dropdown_specs = []
    if "Город" in filtered_df.columns:
        cities = sorted(filtered_df["Город"].dropna().unique().tolist())
        dropdown_specs.append(("🏙️ Выберите город", ["Все города"] + cities, "db_city", "Город"))

    if "Район" in filtered_df.columns:
        districts = sorted(filtered_df["Район"].dropna().unique().tolist())
        dropdown_specs.append(("📍 Выберите район", ["Все районы"] + districts, "db_district", "Район"))

    if "Тип" in filtered_df.columns:
        types = sorted(filtered_df["Тип"].dropna().unique().tolist())
        dropdown_specs.append(("🏢 Тип заведения", ["Все типы"] + types, "db_type", "Тип"))

    if dropdown_specs:
        cols = st.columns(len(dropdown_specs))
        for col, (label, options, state_key, col_name) in zip(cols, dropdown_specs):
            with col:
                if st.session_state[state_key] not in options:
                    st.session_state[state_key] = options[0]
                selected_val = st.selectbox(label, options, key=state_key)
                if selected_val != options[0]:
                    filtered_df = filtered_df[filtered_df[col_name] == selected_val]

    # Фильтр по рейтингу + кнопка сброса
    has_rating = "Рейтинг" in filtered_df.columns
    numeric_rating = (
        pd.to_numeric(filtered_df["Рейтинг"], errors="coerce")
        if has_rating
        else pd.Series(dtype="float64")
    )
    rating_values = numeric_rating.dropna()
    has_rating_slider = not rating_values.empty and float(rating_values.min()) < float(rating_values.max())

    if has_rating_slider:
        min_rating = round(float(rating_values.min()), 2)
        max_rating = round(float(rating_values.max()), 2)
        if "db_rating" not in st.session_state:
            st.session_state["db_rating"] = (min_rating, max_rating)

        curr_min, curr_max = st.session_state["db_rating"]
        clamped_min = max(min_rating, min(curr_min, max_rating))
        clamped_max = max(clamped_min, min(curr_max, max_rating))
        if (clamped_min, clamped_max) != (curr_min, curr_max):
            st.session_state["db_rating"] = (clamped_min, clamped_max)

        slider_col, reset_col = st.columns([4, 1], vertical_alignment="bottom")

        with slider_col:
            rating_range = st.slider(
                "⭐ Диапазон рейтинга",
                min_value=min_rating,
                max_value=max_rating,
                key="db_rating",
            )
            filtered_df = filtered_df[
                numeric_rating.between(rating_range[0], rating_range[1])
            ]

        with reset_col:
            def reset_db_filters():
                st.session_state["db_search"] = ""
                st.session_state["db_city"] = "Все города"
                st.session_state["db_district"] = "Все районы"
                st.session_state["db_type"] = "Все типы"
                st.session_state["db_rating"] = (min_rating, max_rating)

            st.button(
                "↺ Сбросить",
                on_click=reset_db_filters,
                use_container_width=True,
            )

    st.divider()

    # Результаты поиска
    st.markdown("""
    <style>
    .db-results-header {
        margin-top: 4px;
        margin-bottom: 14px;
    }

    .db-results-title {
        color: #F4EBDD;
        font-size: 21px;
        font-weight: 700;
        margin: 0;
    }

    .db-results-subtitle {
        color: #CBB79E;
        font-size: 13px;
        margin-top: 2px;
    }

    /* Оформление bordered-контейнеров в кофейном стиле */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, #211812 0%, #312117 100%) !important;
        border: 1px solid #765333 !important;
        border-radius: 18px !important;
        padding: 6px 10px !important;
    }

    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: #DDA15E !important;
    }

    .res-card-label {
        color: #D8C8B5;
        font-size: 13px;
        font-weight: 600;
        margin-bottom: 6px;
    }

    .res-card-value {
        color: #F4EBDD;
        font-size: 32px;
        font-weight: 800;
        line-height: 1.15;
        margin-bottom: 6px;
    }

    .res-card-sub {
        color: #DDA15E;
        font-size: 12px;
        font-weight: 500;
    }

    .res-empty-box {
        background: #261B14;
        border: 1px dashed #8A603B;
        border-radius: 16px;
        padding: 20px;
        color: #E5B477;
        text-align: center;
        font-size: 14px;
        margin-bottom: 14px;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="db-results-header">'
        '<div class="db-results-title">📊 Результаты поиска</div>'
        '<div class="db-results-subtitle">Отфильтрованные записи и выгрузка данных</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    found_count = len(filtered_df)
    total_db_count = len(df)
    found_pct = (found_count / total_db_count * 100) if total_db_count > 0 else 0.0
    cols_total = len(filtered_df.columns)

    res_col1, res_col2 = st.columns(2, gap="medium")

    with res_col1:
        with st.container(border=True):
            st.markdown(
                f'<div class="res-card-label">☕ Найдено заведений</div>'
                f'<div class="res-card-value">{found_count}</div>'
                f'<div class="res-card-sub">{found_pct:.1f}% от всех {total_db_count} записей в датасете</div>',
                unsafe_allow_html=True,
            )

    with res_col2:
        with st.container(border=True):
            st.markdown(
                f'<div class="res-card-label">📑 Столбцов в выгрузке</div>'
                f'<div class="res-card-value">{cols_total}</div>'
                f'<div class="res-card-sub">Готово для просмотра и скачивания в CSV</div>',
                unsafe_allow_html=True,
            )

    st.write("")

    if filtered_df.empty:
        st.markdown(
            '<div class="res-empty-box">'
            '🔎 По заданным условиям записи не найдены. Измените поисковый запрос или нажмите «Сбросить».'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        st.dataframe(
            filtered_df,
            use_container_width=True,
            height=500,
        )

    csv_data = filtered_df.to_csv(
        index=False,
        encoding="utf-8-sig",
    )

    st.download_button(
        label="📥 Скачать результаты в CSV",
        data=csv_data,
        file_name="filtered_dataset.csv",
        mime="text/csv",
    )



# 6. РЕГРЕССИОННЫЙ АНАЛИЗ
elif page == "Регрессия":

    st.markdown("""
    <style>
    @keyframes regSlide {
        from { transform: translateY(14px); }
        to { transform: translateY(0); }
    }
    @keyframes regPulse {
        0%, 100% { box-shadow: 0 0 0 0 rgba(221, 161, 94, 0.35); }
        50% { box-shadow: 0 0 18px 3px rgba(221, 161, 94, 0.22); }
    }
    @keyframes regDot {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.35); opacity: 0.65; }
    }
    .reg-hero {
        background: linear-gradient(120deg, #211812 0%, #39271B 55%, #614126 100%);
        border: 1px solid #765333;
        border-radius: 22px;
        padding: 30px 36px;
        margin-top: 6px;
        margin-bottom: 22px;
        animation: regSlide 0.65s ease-out both;
    }
    .reg-hero-label {
        color: #DDA15E;
        font-size: 12px;
        letter-spacing: 2.8px;
        text-transform: uppercase;
        font-weight: 700;
        margin-bottom: 10px;
    }
    .reg-hero-title {
        color: #F4EBDD;
        font-size: 36px;
        font-weight: 800;
        margin: 0 0 10px 0;
    }
    .reg-hero-desc {
        color: #D8C8B5;
        font-size: 16px;
        line-height: 1.6;
        margin: 0;
    }
    .reg-winner-card {
        background: linear-gradient(145deg, #211812 0%, #312117 100%);
        border: 1px solid #8A603B;
        border-left: 5px solid #DDA15E;
        border-radius: 20px;
        padding: 24px 28px;
        margin: 10px 0 18px 0;
        animation: regSlide 0.8s ease-out 0.1s both, regPulse 3.2s ease-in-out 1s infinite;
        transition: transform 0.25s ease, border-color 0.25s ease;
    }
    .reg-winner-card:hover {
        transform: translateY(-3px);
        border-color: #E5B477;
    }
    .reg-winner-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        margin-bottom: 12px;
    }
    .reg-winner-heading {
        color: #F4EBDD;
        font-size: 20px;
        font-weight: 700;
    }
    .reg-winner-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: #493126;
        border: 1px solid #DDA15E;
        color: #F4EBDD;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 700;
        font-family: monospace;
    }
    .reg-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #DDA15E;
        display: inline-block;
        animation: regDot 1.8s ease-in-out infinite;
    }
    .reg-winner-desc {
        color: #D8C8B5;
        font-size: 14px;
        line-height: 1.6;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="reg-hero">'
        '<div class="reg-hero-label">MACHINE LEARNING · RATING PREDICTION</div>'
        '<div class="reg-hero-title">📈 Регрессионный анализ</div>'
        '<div class="reg-hero-desc">Прогнозирование рейтинга заведений с использованием алгоритмов машинного обучения.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    RESULTS_DIR = BASE_DIR / "results"

    # Название лучшей модели
    st.markdown(
        '<div class="reg-winner-card">'
        '<div class="reg-winner-top">'
        '<div class="reg-winner-heading">🏆 Лучшая модель</div>'
        '<div class="reg-winner-pill"><span class="reg-dot"></span>GradientBoostingRegressor</div>'
        '</div>'
        '<div class="reg-winner-desc">Эта модель показала наименьшую среднюю абсолютную ошибку при кросс-валидации.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Результаты сравнения моделей
    st.subheader("📊 Сравнение алгоритмов")

    results_file = RESULTS_DIR / "regression_cv_results.csv"

    if results_file.exists():

        results_df = pd.read_csv(results_file)

        st.dataframe(
            results_df,
            width="stretch"
        )

        fig = px.bar(
            results_df,
            x="Модель",
            y="CV MAE",
            color="Модель",
            color_discrete_sequence=["#DDA15E", "#E5B477", "#BC6C25", "#A47148", "#8A5A44"],
            title="Сравнение моделей регрессии",
            text_auto=".4f",
            labels={
                "Модель": "Алгоритм",
                "CV MAE": "Средняя ошибка MAE"
            }
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(33, 24, 18, 0.55)",
            font=dict(color="#F4EBDD"),
            showlegend=False,
            yaxis_title="Средняя ошибка",
            xaxis_title="Модель"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    else:
        st.warning(
            "Файл regression_cv_results.csv не найден. "
            "Сначала запустите models.py."
        )

    st.divider()


    # # Результаты сравнения моделей
    st.markdown("""
    <style>
    .reg-comp-header {
        margin-top: 8px;
        margin-bottom: 14px;
        animation: regSlide 0.7s ease-out 0.15s both;
    }
    .reg-comp-title {
        color: #F4EBDD;
        font-size: 21px;
        font-weight: 700;
        margin: 0;
    }
    .reg-comp-subtitle {
        color: #CBB79E;
        font-size: 13px;
        margin-top: 3px;
    }
    .reg-comp-warn {
        background: linear-gradient(135deg, #2B1D12 0%, #3D2716 100%);
        border-left: 4px solid #E09F3E;
        border-top: 1px solid #8A603B;
        border-right: 1px solid #8A603B;
        border-bottom: 1px solid #8A603B;
        border-radius: 14px;
        padding: 16px 20px;
        color: #F4EBDD;
        font-size: 14px;
        line-height: 1.55;
        margin-top: 10px;
        margin-bottom: 16px;
    }
    </style>
    """, unsafe_allow_html=True)


    # st.subheader("📊 Сравнение алгоритмов")
    #
    # results_file = RESULTS_DIR / "regression_cv_results.csv"
    #
    # if results_file.exists():
    #
    #     results_df = pd.read_csv(results_file)
    #
    #     st.dataframe(
    #         results_df,
    #         use_container_width=True
    #     )
    #
    #     fig = px.bar(
    #         results_df,
    #         x="Модель",
    #         y="CV MAE",
    #         title="Сравнение моделей регрессии",
    #         text_auto=".4f",
    #         labels={
    #             "Модель": "Алгоритм",
    #             "CV MAE": "Средняя ошибка MAE"
    #         }
    #     )
    #
    #     fig.update_layout(
    #         yaxis_title="Средняя ошибка",
    #         xaxis_title="Модель"
    #     )
    #
    #     st.plotly_chart(
    #         fig,
    #         use_container_width=True
    #     )
    #
    # else:
    #     st.warning(
    #         "Файл regression_cv_results.csv не найден. "
    #         "Сначала запустите models.py."
    #     )
    #
    # st.divider()
    st.markdown("""
    <style>
    @keyframes regPredFadeUp {
        from {
            transform: translateY(14px);
        }
        to {
            transform: translateY(0);
        }
    }

    @keyframes regPredGlow {
        0%, 100% {
            box-shadow: 0 0 0 0 rgba(221, 161, 94, 0.25);
        }
        50% {
            box-shadow: 0 0 20px 3px rgba(221, 161, 94, 0.16);
        }
    }

    .reg-pred-header {
        margin-top: 8px;
        margin-bottom: 14px;
        animation: regPredFadeUp 0.7s ease-out 0.15s both;
    }

    .reg-pred-title {
        color: #F4EBDD;
        font-size: 21px;
        font-weight: 700;
        margin: 0;
    }

    .reg-pred-subtitle {
        color: #CBB79E;
        font-size: 13px;
        margin-top: 3px;
    }

    .reg-pred-warn {
        background: linear-gradient(135deg, #2B1D12 0%, #3D2716 100%);
        border-left: 4px solid #E09F3E;
        border-top: 1px solid #8A603B;
        border-right: 1px solid #8A603B;
        border-bottom: 1px solid #8A603B;
        border-radius: 14px;
        padding: 16px 20px;
        color: #F4EBDD;
        font-size: 14px;
        line-height: 1.55;
        margin-top: 10px;
        margin-bottom: 16px;
        animation: regPredFadeUp 0.7s ease-out 0.2s both;
    }

    /* Рамка и анимация вокруг изображения графика прогнозов */
    div[data-testid="stImage"] {
        background: linear-gradient(145deg, #211812 0%, #2F2017 100%);
        border: 1px solid #765333;
        border-radius: 18px;
        padding: 14px;
        animation: regPredFadeUp 0.8s ease-out 0.2s both,
                   regPredGlow 3.6s ease-in-out 1s infinite;
        transition: transform 0.25s ease, border-color 0.25s ease;
    }

    div[data-testid="stImage"]:hover {
        transform: translateY(-2px);
        border-color: #DDA15E;
    }

    div[data-testid="stImage"] img {
        border-radius: 12px;
    }

    @media (prefers-reduced-motion: reduce) {
        .reg-pred-header,
        .reg-pred-warn,
        div[data-testid="stImage"] {
            animation: none !important;
            transition: none !important;
        }
    }
    </style>
    """, unsafe_allow_html=True)

    # Фактические и предсказанные значения
    st.markdown(
        '<div class="reg-pred-header">'
        '<div class="reg-pred-title">🎯 Фактические и предсказанные рейтинги</div>'
        '<div class="reg-pred-subtitle">Насколько близко модель предсказывает реальные оценки заведений</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    prediction_image = RESULTS_DIR / "regression_predictions.png"

    if prediction_image.exists():

        st.image(
            str(prediction_image),
            caption="Сравнение реальных и предсказанных рейтингов",
            width="stretch"
        )

    else:
        st.markdown(
            '<div class="reg-pred-warn">'
            '⚠️ <strong>График прогнозов пока не создан:</strong> файл <code>regression_predictions.png</code> не найден.'
            '</div>',
            unsafe_allow_html=True,
        )

    st.divider()



    # Пояснение метрик
    st.markdown("""
    <style>
    @keyframes regEvalFadeUp {
        from {
            transform: translateY(14px);
        }
        to {
            transform: translateY(0);
        }
    }

    @keyframes regEvalAccent {
        0%, 100% {
            box-shadow: 0 0 0 0 rgba(221, 161, 94, 0.25);
        }
        50% {
            box-shadow: 0 0 18px 2px rgba(221, 161, 94, 0.16);
        }
    }

    .reg-eval-header {
        margin-top: 8px;
        margin-bottom: 14px;
        animation: regEvalFadeUp 0.7s ease-out 0.15s both;
    }

    .reg-eval-title {
        color: #F4EBDD;
        font-size: 21px;
        font-weight: 700;
        margin: 0;
    }

    .reg-eval-subtitle {
        color: #CBB79E;
        font-size: 13px;
        margin-top: 3px;
    }

    .reg-eval-note {
        background: linear-gradient(135deg, #211812 0%, #362419 100%);
        border-left: 4px solid #DDA15E;
        border-top: 1px solid #765333;
        border-right: 1px solid #765333;
        border-bottom: 1px solid #765333;
        border-radius: 16px;
        padding: 16px 20px;
        color: #F4EBDD;
        font-size: 14px;
        line-height: 1.6;
        margin-top: 14px;
        margin-bottom: 16px;
        animation: regEvalFadeUp 0.8s ease-out 0.22s both,
                   regEvalAccent 3.4s ease-in-out 1s infinite;
        transition: transform 0.25s ease, border-color 0.25s ease;
    }

    .reg-eval-note:hover {
        transform: translateY(-2px);
        border-color: #E5B477;
    }

    .reg-eval-badge {
        color: #DDA15E;
        font-weight: 700;
    }

    @media (prefers-reduced-motion: reduce) {
        .reg-eval-header,
        .reg-eval-note {
            animation: none !important;
            transition: none !important;
        }
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="reg-eval-header">'
        '<div class="reg-eval-title">📚 Оценка качества модели</div>'
        '<div class="reg-eval-subtitle">Справочник метрик регрессии и интерпретация результатов на тесте</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    metrics = pd.DataFrame({
        "Метрика": ["MAE", "MSE", "RMSE", "R²"],
        "Описание": [
            "Средняя абсолютная ошибка прогноза",
            "Средняя квадратичная ошибка",
            "Корень из средней квадратичной ошибки",
            "Коэффициент детерминации"
        ]
    })

    st.dataframe(
        metrics,
        width="stretch",
        hide_index=True
    )

    st.markdown(
        '<div class="reg-eval-note">'
        '<span class="reg-eval-badge">💡 Важно:</span> отрицательное значение <code>R²</code> '
        'на тестовой выборке означает, что модель пока уступает простому прогнозу '
        'средним значением рейтинга.'
        '</div>',
        unsafe_allow_html=True,
    )

elif page == "Классификация":

    st.markdown("""
<style>
@keyframes clsFadeUp {
    from {
        transform: translateY(14px);
    }
    to {
        transform: translateY(0);
    }
}

@keyframes clsPulse {
    0%, 100% {
        box-shadow: 0 0 0 0 rgba(221, 161, 94, 0.32);
    }
    50% {
        box-shadow: 0 0 18px 3px rgba(221, 161, 94, 0.18);
    }
}

@keyframes clsDot {
    0%, 100% {
        transform: scale(1);
        opacity: 1;
    }
    50% {
        transform: scale(1.35);
        opacity: 0.65;
    }
}

.cls-hero {
    background: linear-gradient(120deg, #211812 0%, #39271B 55%, #614126 100%);
    border: 1px solid #765333;
    border-radius: 22px;
    padding: 30px 36px;
    margin-top: 6px;
    margin-bottom: 22px;
    animation: clsFadeUp 0.65s ease-out both;
}

.cls-hero-label {
    color: #DDA15E;
    font-size: 12px;
    letter-spacing: 2.8px;
    text-transform: uppercase;
    font-weight: 700;
    margin-bottom: 10px;
}

.cls-hero-title {
    color: #F4EBDD;
    font-size: 36px;
    font-weight: 800;
    margin: 0 0 10px 0;
}

.cls-hero-desc {
    color: #D8C8B5;
    font-size: 16px;
    line-height: 1.6;
    margin: 0;
}

.cls-section-header {
    margin-top: 8px;
    margin-bottom: 14px;
    animation: clsFadeUp 0.7s ease-out 0.12s both;
}

.cls-section-title {
    color: #F4EBDD;
    font-size: 21px;
    font-weight: 700;
    margin: 0;
}

.cls-section-subtitle {
    color: #CBB79E;
    font-size: 13px;
    margin-top: 3px;
}

.cls-best-card {
    background: linear-gradient(145deg, #211812 0%, #312117 100%);
    border: 1px solid #8A603B;
    border-left: 5px solid #DDA15E;
    border-radius: 18px;
    padding: 18px 24px;
    margin-top: 14px;
    margin-bottom: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    animation: clsFadeUp 0.75s ease-out 0.18s both,
               clsPulse 3.2s ease-in-out 1s infinite;
    transition: transform 0.25s ease, border-color 0.25s ease;
}

.cls-best-card:hover {
    transform: translateY(-2px);
    border-color: #E5B477;
}

.cls-best-label {
    color: #D8C8B5;
    font-size: 14px;
    font-weight: 600;
}

.cls-best-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #493126;
    border: 1px solid #DDA15E;
    color: #F4EBDD;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 700;
    font-family: monospace;
}

.cls-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #DDA15E;
    display: inline-block;
    animation: clsDot 1.8s ease-in-out infinite;
}

.cls-warn-box {
    background: linear-gradient(135deg, #2B1D12 0%, #3D2716 100%);
    border-left: 4px solid #E09F3E;
    border-top: 1px solid #8A603B;
    border-right: 1px solid #8A603B;
    border-bottom: 1px solid #8A603B;
    border-radius: 14px;
    padding: 16px 20px;
    color: #F4EBDD;
    font-size: 14px;
    line-height: 1.55;
    margin-top: 10px;
    margin-bottom: 16px;
}

.cls-info-card {
    background: linear-gradient(145deg, #211812 0%, #312117 100%);
    border: 1px solid #765333;
    border-radius: 20px;
    padding: 24px 28px;
    margin-top: 8px;
    margin-bottom: 16px;
    color: #F4EBDD;
    font-size: 14px;
    line-height: 1.65;
    animation: clsFadeUp 0.8s ease-out 0.2s both;
    transition: transform 0.25s ease, border-color 0.25s ease;
}

.cls-info-card:hover {
    transform: translateY(-2px);
    border-color: #DDA15E;
}

.cls-info-card ul {
    margin: 10px 0 14px 0;
    padding-left: 20px;
}

.cls-info-card li {
    margin-bottom: 6px;
    color: #E8DCCB;
}

.cls-summary-callout {
    background: linear-gradient(135deg, #261B14 0%, #3B281C 100%);
    border-left: 4px solid #DDA15E;
    border-top: 1px solid #8A603B;
    border-right: 1px solid #8A603B;
    border-bottom: 1px solid #8A603B;
    border-radius: 16px;
    padding: 18px 22px;
    color: #F4EBDD;
    font-size: 14px;
    line-height: 1.65;
    margin-top: 14px;
    animation: clsFadeUp 0.85s ease-out 0.26s both,
               clsPulse 3.6s ease-in-out 1.2s infinite;
}

.cls-accent {
    color: #DDA15E;
    font-weight: 700;
}

div[data-testid="stImage"] {
    background: linear-gradient(145deg, #211812 0%, #2F2017 100%);
    border: 1px solid #765333;
    border-radius: 18px;
    padding: 14px;
    animation: clsFadeUp 0.8s ease-out 0.18s both,
               clsPulse 3.6s ease-in-out 1s infinite;
    transition: transform 0.25s ease, border-color 0.25s ease;
}

div[data-testid="stImage"]:hover {
    transform: translateY(-2px);
    border-color: #DDA15E;
}

div[data-testid="stImage"] img {
    border-radius: 12px;
}

@media (prefers-reduced-motion: reduce) {
    .cls-hero,
    .cls-section-header,
    .cls-best-card,
    .cls-dot,
    .cls-info-card,
    .cls-summary-callout,
    div[data-testid="stImage"] {
        animation: none !important;
        transition: none !important;
    }
}
</style>
""", unsafe_allow_html=True)

    st.markdown(
        '<div class="cls-hero">'
        '<div class="cls-hero-label">MACHINE LEARNING · POPULARITY CLASSIFICATION</div>'
        '<div class="cls-hero-title">🎯 Классификация заведений</div>'
        '<div class="cls-hero-desc">'
        'Определение популярности заведений с помощью алгоритмов машинного обучения.'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    RESULTS_DIR = BASE_DIR / "results"

    # Сравнение алгоритмов
    st.markdown(
        '<div class="cls-section-header">'
        '<div class="cls-section-title">📊 Сравнение алгоритмов</div>'
        '<div class="cls-section-subtitle">Оценка качества на кросс-валидации по метрике F1-macro (чем выше, тем лучше)</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    results_file = RESULTS_DIR / "classification_cv_results.csv"

    if results_file.exists():

        results_df = pd.read_csv(results_file)

        if "CV F1-macro" in results_df.columns:
            results_df = results_df.sort_values("CV F1-macro", ascending=False).reset_index(drop=True)

        st.dataframe(
            results_df,
            width="stretch",
            hide_index=True
        )

        # График сравнения
        fig = px.bar(
            results_df,
            x="Модель",
            y="CV F1-macro",
            color="Модель",
            color_discrete_sequence=["#DDA15E", "#E5B477", "#BC6C25", "#A47148", "#8A5A44"],
            title="Сравнение моделей классификации",
            text_auto=".4f",
            labels={
                "Модель": "Алгоритм",
                "CV F1-macro": "Оценка F1"
            }
        )

        fig.update_traces(
            textposition="outside",
            marker_line_color="#765333",
            marker_line_width=1,
        )

        fig.update_layout(
            paper_bgcolor="rgba(0, 0, 0, 0)",
            plot_bgcolor="rgba(33, 24, 18, 0.55)",
            font=dict(color="#F4EBDD", size=13),
            title=dict(font=dict(color="#F4EBDD", size=17), x=0.01, xanchor="left"),
            showlegend=False,
            xaxis_title="Модель",
            yaxis_title="Оценка F1",
            margin=dict(t=52, b=36, l=20, r=20),
        )

        fig.update_xaxes(
            showgrid=False,
            linecolor="#765333",
            tickfont=dict(color="#D8C8B5"),
            title_font=dict(color="#E5B477"),
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="rgba(118, 83, 51, 0.25)",
            linecolor="#765333",
            tickfont=dict(color="#D8C8B5"),
            title_font=dict(color="#E5B477"),
        )

        st.plotly_chart(fig, width="stretch")

        # Лучшая модель по результатам CV
        best_model = results_df.loc[
            results_df["CV F1-macro"].idxmax()
        ]

        st.markdown(
            '<div class="cls-best-card">'
            '<div class="cls-best-label">🏆 Лучшая модель по кросс-валидации</div>'
            f'<div class="cls-best-pill"><span class="cls-dot"></span>{best_model["Модель"]}</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    else:

        st.markdown(
            '<div class="cls-warn-box">'
            '⚠️ <strong>Файл не найден:</strong> <code>classification_cv_results.csv</code> отсутствует. '
            'Сначала запустите <code>models.py</code>.'
            '</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # Матрица ошибок
    st.markdown(
        '<div class="cls-section-header">'
        '<div class="cls-section-title">🔍 Матрица ошибок</div>'
        '<div class="cls-section-subtitle">Сопоставление фактических и предсказанных классов популярности</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    confusion_image = (
        RESULTS_DIR / "classification_confusion_matrix.png"
    )

    if confusion_image.exists():

        st.image(
            str(confusion_image),
            caption="Матрица ошибок классификации",
            width="stretch"
        )

    else:

        st.markdown(
            '<div class="cls-warn-box">'
            '⚠️ Матрица ошибок пока не создана.'
            '</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # Объяснение результата
    st.markdown(
        '<div class="cls-section-header">'
        '<div class="cls-section-title">📚 Что показывает классификация?</div>'
        '<div class="cls-section-subtitle">Классы популярности, метрика F1-macro и итоги эксперимента</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="cls-info-card">'
        '<div>Модель распределяет заведения на три класса:</div>'
        '<ul>'
        '<li><strong>Низкая популярность</strong> — небольшое количество отзывов.</li>'
        '<li><strong>Средняя популярность</strong> — среднее количество отзывов.</li>'
        '<li><strong>Высокая популярность</strong> — большое количество отзывов.</li>'
        '</ul>'
        '<div>Для сравнения алгоритмов используется метрика <strong>F1-macro</strong>. '
        'Чем выше значение, тем лучше модель распознаёт классы '
        'с учётом качества определения каждого класса.</div>'
        '<div class="cls-summary-callout">'
        '<div style="margin-bottom: 8px;">'
        '<span class="cls-accent">✦ Итог анализа:</span> по результатам проведённого анализа '
        'лучшей моделью стала <code>RandomForestClassifier</code>. '
        'Её оценка <code>F1-macro</code> на тестовой выборке составила примерно <strong>0.56</strong>.'
        '</div>'
        '<div>Модель классификации определяет популярность заведений по количеству отзывов. '
        '<code>F1-macro</code> показывает, насколько хорошо алгоритм распознаёт все три класса. '
        'Чем ближе значение к 1, тем лучше результат.</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )



# 7. КЛАССИФИКАЦИЯ


elif page == "Классификация":

    st.title("🎯 Классификация заведений")

    st.write(
        "Определение популярности заведений "
        "с помощью алгоритмов машинного обучения."
    )

    st.divider()

    RESULTS_DIR = BASE_DIR / "results"

    # Сравнение алгоритмов
    st.subheader("📊 Сравнение алгоритмов")

    results_file = RESULTS_DIR / "classification_cv_results.csv"

    if results_file.exists():

        results_df = pd.read_csv(results_file)

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        # График сравнения
        fig = px.bar(
            results_df,
            x="Модель",
            y="CV F1-macro",
            title="Сравнение моделей классификации",
            text_auto=".4f",
            labels={
                "Модель": "Алгоритм",
                "CV F1-macro": "Оценка F1"
            }
        )

        fig.update_layout(
            xaxis_title="Модель",
            yaxis_title="Оценка F1"
        )

        st.plotly_chart(fig, use_container_width=True)

        # Лучшая модель по результатам CV
        best_model = results_df.loc[
            results_df["CV F1-macro"].idxmax()
        ]

        st.success(
            f"Лучшая модель: {best_model['Модель']}"
        )

    else:

        st.warning(
            "Файл classification_cv_results.csv не найден. "
            "Сначала запустите models.py."
        )

    st.divider()

    # Матрица ошибок
    st.subheader("🔍 Матрица ошибок")

    confusion_image = (
        RESULTS_DIR / "classification_confusion_matrix.png"
    )

    if confusion_image.exists():

        st.image(
            str(confusion_image),
            caption="Матрица ошибок классификации",
            use_container_width=True
        )

    else:

        st.warning("Матрица ошибок пока не создана.")

    st.divider()

    # Объяснение результата
    st.subheader("📚 Что показывает классификация?")

    st.write(
        """
        Модель распределяет заведения на три класса:

        - **Низкая популярность** — небольшое количество отзывов.
        - **Средняя популярность** — среднее количество отзывов.
        - **Высокая популярность** — большое количество отзывов.

        Для сравнения алгоритмов используется метрика F1-macro.
        Чем выше значение, тем лучше модель распознаёт классы
        с учётом качества определения каждого класса.
        """
    )

    st.info(
        "По результатам проведённого анализа "
        "лучшей моделью стала RandomForestClassifier. "
        "Её оценка F1-macro на тестовой выборке составила "
        "примерно 0.56."
    )



elif page == "Кластеризация":

    st.markdown("""
<style>
@keyframes cluFadeUp {
    from {
        transform: translateY(14px);
    }
    to {
        transform: translateY(0);
    }
}

@keyframes cluPulse {
    0%, 100% {
        box-shadow: 0 0 0 0 rgba(221, 161, 94, 0.30);
    }
    50% {
        box-shadow: 0 0 18px 3px rgba(221, 161, 94, 0.16);
    }
}

.clu-hero {
    background: linear-gradient(120deg, #211812 0%, #39271B 55%, #614126 100%);
    border: 1px solid #765333;
    border-radius: 22px;
    padding: 30px 36px;
    margin-top: 6px;
    margin-bottom: 22px;
    animation: cluFadeUp 0.65s ease-out both;
}

.clu-hero-label {
    color: #DDA15E;
    font-size: 12px;
    letter-spacing: 2.8px;
    text-transform: uppercase;
    font-weight: 700;
    margin-bottom: 10px;
}

.clu-hero-title {
    color: #F4EBDD;
    font-size: 36px;
    font-weight: 800;
    margin: 0 0 10px 0;
}

.clu-hero-desc {
    color: #D8C8B5;
    font-size: 16px;
    line-height: 1.6;
    margin: 0;
}

.clu-section-header {
    margin-top: 8px;
    margin-bottom: 14px;
    animation: cluFadeUp 0.7s ease-out 0.12s both;
}

.clu-section-title {
    color: #F4EBDD;
    font-size: 21px;
    font-weight: 700;
    margin: 0;
}

.clu-section-subtitle {
    color: #CBB79E;
    font-size: 13px;
    margin-top: 3px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, #211812 0%, #312117 100%) !important;
    border: 1px solid #765333 !important;
    border-radius: 18px !important;
    padding: 8px 12px !important;
    animation: cluFadeUp 0.75s ease-out 0.14s both;
    transition: transform 0.25s ease, border-color 0.25s ease !important;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translateY(-2px);
    border-color: #DDA15E !important;
}

.clu-kpi-label {
    color: #D8C8B5;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 6px;
}

.clu-kpi-value {
    color: #F4EBDD;
    font-size: 32px;
    font-weight: 800;
    line-height: 1.15;
    margin-bottom: 4px;
}

.clu-kpi-sub {
    color: #DDA15E;
    font-size: 12px;
    font-weight: 500;
}

.clu-profile-card {
    background: linear-gradient(145deg, #211812 0%, #312117 100%);
    border: 1px solid #765333;
    border-left: 4px solid #DDA15E;
    border-radius: 18px;
    padding: 20px 24px;
    margin-bottom: 14px;
    color: #F4EBDD;
    animation: cluFadeUp 0.75s ease-out 0.18s both;
    transition: transform 0.25s ease, border-color 0.25s ease;
}

.clu-profile-card:hover {
    transform: translateY(-2px);
    border-color: #E5B477;
}

.clu-profile-title {
    color: #F4EBDD;
    font-size: 17px;
    font-weight: 700;
    margin-bottom: 10px;
}

.clu-profile-role {
    color: #DDA15E;
    font-weight: 600;
}

.clu-profile-metrics {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    color: #E8DCCB;
    font-size: 14px;
}

.clu-warn-box {
    background: linear-gradient(135deg, #2B1D12 0%, #3D2716 100%);
    border-left: 4px solid #E09F3E;
    border-top: 1px solid #8A603B;
    border-right: 1px solid #8A603B;
    border-bottom: 1px solid #8A603B;
    border-radius: 14px;
    padding: 16px 20px;
    color: #F4EBDD;
    font-size: 14px;
    line-height: 1.55;
    margin-top: 10px;
    margin-bottom: 16px;
}

.clu-error-box {
    background: linear-gradient(135deg, #331814 0%, #4A211B 100%);
    border-left: 4px solid #E06D53;
    border-top: 1px solid #8E4332;
    border-right: 1px solid #8E4332;
    border-bottom: 1px solid #8E4332;
    border-radius: 14px;
    padding: 16px 20px;
    color: #F4EBDD;
    font-size: 14px;
    line-height: 1.55;
    margin-top: 10px;
    margin-bottom: 16px;
}

.clu-info-card {
    background: linear-gradient(135deg, #211812 0%, #362419 100%);
    border-left: 4px solid #DDA15E;
    border-top: 1px solid #765333;
    border-right: 1px solid #765333;
    border-bottom: 1px solid #765333;
    border-radius: 18px;
    padding: 20px 24px;
    color: #F4EBDD;
    font-size: 14px;
    line-height: 1.65;
    margin-top: 14px;
    margin-bottom: 16px;
    animation: cluFadeUp 0.8s ease-out 0.2s both,
               cluPulse 3.6s ease-in-out 1s infinite;
}

div[data-testid="stImage"] {
    background: linear-gradient(145deg, #211812 0%, #2F2017 100%);
    border: 1px solid #765333;
    border-radius: 18px;
    padding: 14px;
    animation: cluFadeUp 0.8s ease-out 0.18s both;
    transition: transform 0.25s ease, border-color 0.25s ease;
}

div[data-testid="stImage"]:hover {
    transform: translateY(-2px);
    border-color: #DDA15E;
}

div[data-testid="stImage"] img {
    border-radius: 12px;
}

@media (prefers-reduced-motion: reduce) {
    .clu-hero,
    .clu-section-header,
    .clu-profile-card,
    .clu-info-card,
    div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stImage"] {
        animation: none !important;
        transition: none !important;
    }
}
</style>
""", unsafe_allow_html=True)

    st.markdown(
        '<div class="clu-hero">'
        '<div class="clu-hero-label">MACHINE LEARNING · K-MEANS SEGMENTATION</div>'
        '<div class="clu-hero-title">🧩 Кластеризация заведений</div>'
        '<div class="clu-hero-desc">'
        'Группировка заведений Кыргызстана по похожим характеристикам '
        'с использованием алгоритма K-Means.'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    RESULTS_DIR = BASE_DIR / "results"

    # Загружаем результаты кластеризации
    clusters_file = RESULTS_DIR / "clustering_results.csv"

    if clusters_file.exists():

        clusters_df = pd.read_csv(clusters_file)

        # Проверяем необходимые столбцы
        if "Наименование" not in clusters_df.columns or "Кластер" not in clusters_df.columns:

            st.markdown(
                '<div class="clu-error-box">'
                '❌ В файле <code>clustering_results.csv</code> отсутствуют '
                'столбцы <strong>«Наименование»</strong> или <strong>«Кластер»</strong>.'
                '</div>',
                unsafe_allow_html=True,
            )

        else:

            # Объединяем названия заведений с исходными данными
            cluster_data = clusters_df.merge(
                df,
                on="Наименование",
                how="left"
            )

            # Основные показатели
            cluster_count = clusters_df["Кластер"].nunique()
            establishment_count = len(clusters_df)

            col1, col2 = st.columns(2, gap="medium")

            with col1:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="clu-kpi-label">🧩 Количество кластеров</div>'
                        f'<div class="clu-kpi-value">{cluster_count}</div>'
                        f'<div class="clu-kpi-sub">Сегментов выделено алгоритмом K-Means</div>',
                        unsafe_allow_html=True,
                    )

            with col2:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="clu-kpi-label">☕ Заведений распределено</div>'
                        f'<div class="clu-kpi-value">{establishment_count}</div>'
                        f'<div class="clu-kpi-sub">Записей из результатов кластеризации</div>',
                        unsafe_allow_html=True,
                    )

            st.divider()

            # Распределение заведений
            st.markdown(
                '<div class="clu-section-header">'
                '<div class="clu-section-title">📊 Распределение по кластерам</div>'
                '<div class="clu-section-subtitle">Количество заведений в каждом сегменте</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            cluster_counts = (
                clusters_df["Кластер"]
                .value_counts()
                .sort_index()
                .reset_index()
            )

            cluster_counts.columns = ["Кластер", "Количество"]

            cluster_counts["Доля, %"] = (
                    cluster_counts["Количество"] / establishment_count * 100
            ).round(1)

            fig = px.bar(
                cluster_counts,
                x="Кластер",
                y="Количество",
                color="Кластер",
                color_discrete_sequence=["#DDA15E", "#E5B477", "#BC6C25", "#A47148", "#8A5A44"],
                title="Количество заведений в каждом кластере",
                text="Количество"
            )

            fig.update_traces(
                textposition="outside",
                marker_line_color="#765333",
                marker_line_width=1,
            )

            fig.update_layout(
                paper_bgcolor="rgba(0, 0, 0, 0)",
                plot_bgcolor="rgba(33, 24, 18, 0.55)",
                font=dict(color="#F4EBDD", size=13),
                title=dict(font=dict(color="#F4EBDD", size=17), x=0.01, xanchor="left"),
                showlegend=False,
                margin=dict(t=52, b=36, l=20, r=20),
            )

            fig.update_xaxes(
                showgrid=False,
                linecolor="#765333",
                tickfont=dict(color="#D8C8B5"),
                title_font=dict(color="#E5B477"),
            )
            fig.update_yaxes(
                showgrid=True,
                gridcolor="rgba(118, 83, 51, 0.25)",
                linecolor="#765333",
                tickfont=dict(color="#D8C8B5"),
                title_font=dict(color="#E5B477"),
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            st.dataframe(
                cluster_counts,
                width="stretch",
                hide_index=True
            )

            st.divider()

            # Выбор конкретного кластера
            st.markdown(
                '<div class="clu-section-header">'
                '<div class="clu-section-title">🔎 Просмотр заведений по группам</div>'
                '<div class="clu-section-subtitle">Выберите кластер, чтобы изучить входящие в него заведения</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            selected_cluster = st.selectbox(
                "Выберите кластер:",
                sorted(clusters_df["Кластер"].unique())
            )

            selected_data = cluster_data[
                cluster_data["Кластер"] == selected_cluster
            ]

            st.markdown(
                f'<div class="clu-kpi-sub" style="font-size: 14px; margin-bottom: 10px;">'
                f'В выбранном кластере: <strong>{len(selected_data)}</strong> заведений.'
                f'</div>',
                unsafe_allow_html=True,
            )

            # # Показываем только существующие столбцы
            # display_columns = [
            #     "Наименование",
            #     "Город",
            #     "Район",
            #     "Тип",
            #     "Средний чек, сом",
            #     "Рейтинг",
            #     "Количество отзывов",
            #     "Кластер"
            # ]
            display_columns = [
                "Наименование",
                "Город",
                "Район",
                "Тип кофейни",
                "Средний чек, сом",
                "Рейтинг",
                "Количество отзывов",
                "Кластер"
            ]

            display_columns = [
                column for column in display_columns
                if column in selected_data.columns
            ]

            st.dataframe(
                selected_data[display_columns],
                width="stretch",
                hide_index=True
            )

            st.divider()

            # Средние характеристики кластеров
            st.markdown(
                '<div class="clu-section-header">'
                '<div class="clu-section-title">📈 Характеристики групп</div>'
                '<div class="clu-section-subtitle">Средние значения числовых показателей по каждому кластеру</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            numeric_columns = [
                "Средний чек, сом",
                "Часов работы в сутки",
                "Рейтинг",
                "Количество отзывов"
            ]

            available_columns = [
                column for column in numeric_columns
                if column in cluster_data.columns
            ]

            if available_columns:

                profiles = (
                    cluster_data
                    .groupby("Кластер")[available_columns]
                    .mean()
                    .round(2)
                )

                st.dataframe(
                    profiles,
                    width="stretch"
                )

                # Автоматическое описание кластеров
                st.markdown(
                    '<div class="clu-section-header">'
                    '<div class="clu-section-title">💡 Что означают полученные группы?</div>'
                    '<div class="clu-section-subtitle">Автоматическая интерпретация кластеров по активности отзывов</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )

                if "Количество отзывов" in profiles.columns:

                    # Сортируем кластеры по среднему количеству отзывов
                    sorted_clusters = (
                        profiles["Количество отзывов"]
                        .sort_values(ascending=False)
                        .index.tolist()
                    )

                    descriptions = {}

                    for position, cluster_id in enumerate(sorted_clusters):

                        if position == 0:
                            descriptions[cluster_id] = "Наиболее популярные заведения"

                        elif position == len(sorted_clusters) - 1:
                            descriptions[cluster_id] = "Заведения с меньшим количеством отзывов"

                        else:
                            descriptions[cluster_id] = "Заведения со средним количеством отзывов"

                    for cluster_id in sorted_clusters:

                        metric_items = []
                        if "Средний чек, сом" in profiles.columns:
                            metric_items.append(
                                f"<span>Средний чек: <strong>{profiles.loc[cluster_id, 'Средний чек, сом']:.2f} сом</strong></span>"
                            )
                        if "Рейтинг" in profiles.columns:
                            metric_items.append(
                                f"<span>Средний рейтинг: <strong>{profiles.loc[cluster_id, 'Рейтинг']:.2f}</strong></span>"
                            )
                        metric_items.append(
                            f"<span>Среднее количество отзывов: <strong>{profiles.loc[cluster_id, 'Количество отзывов']:.2f}</strong></span>"
                        )

                        st.markdown(
                            '<div class="clu-profile-card">'
                            f'<div class="clu-profile-title">Кластер {cluster_id} — '
                            f'<span class="clu-profile-role">{descriptions[cluster_id]}</span></div>'
                            f'<div class="clu-profile-metrics">{" · ".join(metric_items)}</div>'
                            '</div>',
                            unsafe_allow_html=True,
                        )

                else:
                    st.markdown(
                        '<div class="clu-info-card">'
                        'Нет данных о количестве отзывов для описания кластеров.'
                        '</div>',
                        unsafe_allow_html=True,
                    )

            else:

                st.markdown(
                    '<div class="clu-warn-box">'
                    '⚠️ В исходной таблице не найдены числовые '
                    'характеристики для анализа групп.'
                    '</div>',
                    unsafe_allow_html=True,
                )

            st.divider()

            # График PCA
            st.markdown(
                '<div class="clu-section-header">'
                '<div class="clu-section-title">🗺️ Визуализация кластеров</div>'
                '<div class="clu-section-subtitle">Проекция признаков на плоскость с помощью метода главных компонент (PCA)</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            pca_image = RESULTS_DIR / "kmeans_clusters_pca.png"

            if pca_image.exists():

                st.image(
                    str(pca_image),
                    caption="Распределение заведений по кластерам с помощью PCA",
                    width="stretch"
                )

            else:

                st.markdown(
                    '<div class="clu-warn-box">⚠️ График PCA пока не создан.</div>',
                    unsafe_allow_html=True,
                )

            st.divider()

            # Метод локтя
            st.markdown(
                '<div class="clu-section-header">'
                '<div class="clu-section-title">📐 Метод Elbow</div>'
                '<div class="clu-section-subtitle">Оценка внутрикластерной суммы квадратов при разном числе кластеров</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            elbow_image = RESULTS_DIR / "kmeans_elbow.png"

            if elbow_image.exists():

                st.image(
                    str(elbow_image),
                    caption="Выбор количества кластеров",
                    width="stretch"
                )

            else:

                st.markdown(
                    '<div class="clu-warn-box">⚠️ График Elbow пока не создан.</div>',
                    unsafe_allow_html=True,
                )

            st.divider()

            # Silhouette Score
            st.markdown(
                '<div class="clu-section-header">'
                '<div class="clu-section-title">📏 Оценка качества кластеризации</div>'
                '<div class="clu-section-subtitle">Сравнение силуэтного коэффициента при разных значениях K</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            silhouette_image = RESULTS_DIR / "kmeans_silhouette.png"

            if silhouette_image.exists():

                st.image(
                    str(silhouette_image),
                    caption="Сравнение качества кластеризации при разных K",
                    width="stretch"
                )

            else:

                st.markdown(
                    '<div class="clu-warn-box">⚠️ График Silhouette пока не создан.</div>',
                    unsafe_allow_html=True,
                )

            st.markdown(
                '<div class="clu-info-card">'
                '<strong>💡 Как читать результаты:</strong> K-Means объединяет заведения с похожими характеристиками. '
                'PCA используется для отображения многомерных данных '
                'на двумерном графике. Чем ближе точки, тем более похожими '
                'могут быть соответствующие объекты в этом представлении.'
                '</div>',
                unsafe_allow_html=True,
            )

    else:

        st.markdown(
            '<div class="clu-warn-box">'
            '⚠️ <strong>Файл не найден:</strong> <code>clustering_results.csv</code> отсутствует. '
            'Сначала запустите <code>models.py</code>.'
            '</div>',
            unsafe_allow_html=True,
        )
# ==========================================
# 9. ПРОГНОЗ ПОПУЛЯРНОСТИ КОФЕЙНИ
# ==========================================

elif page == "Прогноз популярности":

    import sys
    import importlib

    if "prediction" in sys.modules:
        importlib.reload(sys.modules["prediction"])
    else:
        import prediction



# ==========================================
# РЕЗУЛЬТАТЫ МАШИННОГО ОБУЧЕНИЯ
# ==========================================

elif page == "Результаты моделей":

    st.title("📊 Результаты машинного обучения")

    st.write(
        "Сравнение моделей регрессии, классификации "
        "и результаты кластеризации."
    )

    RESULTS_DIR = BASE_DIR / "results"

    if not RESULTS_DIR.exists():
        st.error(
            "Папка results не найдена. "
            "Сначала запустите python models.py"
        )
        st.stop()

    # ======================================
    # 1. РЕГРЕССИЯ
    # ======================================

    st.header("1. Регрессия — прогноз рейтинга")

    regression_file = RESULTS_DIR / "regression_model_comparison.csv"

    if regression_file.exists():

        regression_df = pd.read_csv(regression_file)

        st.dataframe(
            regression_df.round(4),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("Таблица регрессии не найдена.")

    regression_images = [
        ("regression_models_comparison.png",
         "Сравнение моделей регрессии"),
        ("regression_predictions.png",
         "Фактический и предсказанный рейтинг")
    ]

    for filename, caption in regression_images:
        image_path = RESULTS_DIR / filename

        if image_path.exists():
            st.image(str(image_path), caption=caption)

    # ======================================
    # 2. КЛАССИФИКАЦИЯ
    # ======================================

    st.divider()
    st.header("2. Классификация — популярность кофеен")

    classification_file = RESULTS_DIR / "classification_cv_results.csv"

    if classification_file.exists():

        classification_df = pd.read_csv(classification_file)

        st.dataframe(
            classification_df.round(4),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("Таблица классификации не найдена.")

    classification_images = [
        ("classification_models_comparison.png",
         "Сравнение моделей классификации"),
        ("classification_confusion_matrix.png",
         "Матрица ошибок классификации")
    ]

    for filename, caption in classification_images:
        image_path = RESULTS_DIR / filename

        if image_path.exists():
            st.image(str(image_path), caption=caption)

    # ======================================
    # 3. КЛАСТЕРИЗАЦИЯ
    # ======================================

    st.divider()
    st.header("3. Кластеризация — группы кофеен")

    cluster_file = RESULTS_DIR / "cluster_profiles.csv"

    if cluster_file.exists():

        cluster_df = pd.read_csv(cluster_file)

        st.subheader("Характеристики кластеров")

        st.dataframe(
            cluster_df.round(2),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("Таблица кластеров не найдена.")

    cluster_images = [
        ("clustering_distribution.png",
         "Количество кофеен в каждом кластере"),
        ("kmeans_elbow.png",
         "Метод локтя"),
        ("kmeans_silhouette.png",
         "Оценка качества кластеризации"),
        ("kmeans_clusters_pca.png",
         "Распределение кластеров на плоскости")
    ]

    for filename, caption in cluster_images:
        image_path = RESULTS_DIR / filename

        if image_path.exists():
            st.image(str(image_path), caption=caption)

    # ======================================
    # 4. ПАРАМЕТРЫ И ВЕРСИИ МОДЕЛЕЙ
    # ======================================

    st.divider()
    st.header("4. Параметры и версии библиотек")

    metadata_file = RESULTS_DIR / "model_metadata.json"

    if metadata_file.exists():

        import json

        with open(metadata_file, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        st.json(metadata)

    else:
        st.warning("Файл параметров моделей не найден.")

# ОЦЕНКА МОДЕЛЕЙ
# ==========================================
elif page == "Центр оценки моделей":
    from evaluate import show_evaluation_page
    show_evaluation_page()

elif page == "Проверка Train/Test":
    from split_evaluation import show_split_evaluation_page
    show_split_evaluation_page()

elif page == "Интерпретация результатов":
    from interpretation import show_interpretation_page
    show_interpretation_page()

elif page == "Вариант Coffee Analytics":

    import runpy

    # Временно отключаем повторную настройку страницы
    # Старый файл содержит собственный st.set_page_config()
    original_set_page_config = st.set_page_config
    st.set_page_config = lambda **kwargs: None

    try:
        runpy.run_path(
            str(BASE_DIR / "coffee_forecast.py")
        )

    finally:
        st.set_page_config = original_set_page_config

elif page == "Анимация алгоритмов":

    import runpy

    original_set_page_config = st.set_page_config

    st.set_page_config = lambda **kwargs: None

    try:
        runpy.run_path(
            str(BASE_DIR / "algorithm_animation.py")
        )
    finally:
        st.set_page_config = original_set_page_config