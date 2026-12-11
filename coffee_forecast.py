
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone


# -------------------------------
# 1. Настройки приложения
# -------------------------------

st.set_page_config(
    page_title="Coffee Analytics",
    page_icon="☕",
    layout="wide"
)

# -------------------------------
# Дизайн приложения
# -------------------------------

st.markdown("""
<style>

/* Основной фон */
.stApp {
    background-color: #171411;
    color: #F4EBDD;
}

/* Основная область */
.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* Боковая панель */
[data-testid="stSidebar"] {
    background-color: #211B17;
    border-right: 1px solid #403126;
}

/* Заголовки */
h1, h2, h3 {
    color: #F4EBDD !important;
    font-family: sans-serif;
}

/* Обычный текст */
p, label, span {
    color: #D8C8B5;
}

/* Карточки показателей */
[data-testid="stMetric"] {
    background-color: #29211B;
    border: 1px solid #49372A;
    padding: 22px;
    border-radius: 14px;
}

/* Значения показателей */
[data-testid="stMetricValue"] {
    color: #DDA15E;
    font-size: 32px;
    font-weight: bold;
}

/* Подписи показателей */
[data-testid="stMetricLabel"] {
    color: #CBB9A5;
}

/* Разделители */
hr {
    border-color: #49372A;
}

/* Выпадающие списки */
[data-baseweb="select"] > div {
    background-color: #29211B;
    border-color: #594333;
    color: #F4EBDD;
}

/* Радиокнопки и элементы боковой панели */
.stRadio label {
    color: #F4EBDD !important;
}

/* Таблицы */
[data-testid="stDataFrame"] {
    border: 1px solid #49372A;
    border-radius: 10px;
}

/* Кнопки */
.stButton button {
    background-color: #B8793F;
    color: white;
    border: none;
    border-radius: 8px;
}

.stButton button:hover {
    background-color: #D09150;
    color: white;
}

/* Убираем верхнюю полосу */
header[data-testid="stHeader"] {
    background-color: transparent;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# 2. Загрузка данных
# -------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv("final_dataset_readable.csv")
    return df


try:
    df = load_data()

except Exception as e:
    st.error("Не удалось загрузить датасет.")
    st.write("Проверь, находится ли CSV-файл в папке проекта.")
    st.stop()


# -------------------------------
# 3. Заголовок
# -------------------------------

st.title("☕ Coffee Analytics")
st.subheader("Аналитика и прогнозирование кофеен Бишкека")

st.markdown(
    """
    Интерактивная система анализа кофеен Кыргызстана.
    Исследование рейтингов, популярности, районов и перспектив
    развития кофейного бизнеса.
    """
)

st.divider()


# -------------------------------
# 4. Боковая панель
# -------------------------------

st.sidebar.title("Навигация")

page = st.sidebar.radio(
    "Выберите раздел:",
    [
        "Обзор кофеен",
        "Анализ районов",
        "Прогноз популярности",
        "Выбор места для бизнеса"
    ]
)

# -------------------------------
# Оформление графиков
# -------------------------------

def coffee_chart(fig):

    fig.update_layout(
        template="plotly_dark",

        paper_bgcolor="#171411",
        plot_bgcolor="#29211B",

        font=dict(
            family="Arial",
            color="#F4EBDD",
            size=13
        ),

        title=dict(
            font=dict(
                size=20,
                color="#DDA15E"
            )
        ),

        margin=dict(
            l=20,
            r=20,
            t=60,
            b=40
        ),

        xaxis=dict(
            showgrid=False,
            zeroline=False,
            linecolor="#594333"
        ),

        yaxis=dict(
            showgrid=True,
            gridcolor="#403126",
            zeroline=False
        )
    )

    return fig


# -------------------------------
# 5. Подготовка данных
# -------------------------------

df["Рейтинг"] = pd.to_numeric(
    df["Рейтинг"],
    errors="coerce"
)

df["Количество отзывов"] = pd.to_numeric(
    df["Количество отзывов"],
    errors="coerce"
)

# Удаляем строки без основных данных
data = df.dropna(
    subset=["Наименование", "Рейтинг", "Количество отзывов"]
).copy()


# -------------------------------
# 6. Страница: Обзор кофеен
# -------------------------------

if page == "Обзор кофеен":

    st.header("Общая статистика")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Всего кофеен",
        len(df)
    )

    col2.metric(
        "Средний рейтинг",
        round(data["Рейтинг"].mean(), 2)
    )

    col3.metric(
        "Среднее количество отзывов",
        round(data["Количество отзывов"].mean(), 1)
    )

    col4.metric(
        "Районов",
        df["Район"].nunique()
    )

    st.divider()

    # Фильтр по районам
    st.subheader("Фильтрация кофеен")

    districts = sorted(
        df["Район"].dropna().unique().tolist()
    )

    selected_district = st.selectbox(
        "Выберите район:",
        ["Все районы"] + districts
    )

    filtered_data = df.copy()

    if selected_district != "Все районы":
        filtered_data = filtered_data[
            filtered_data["Район"] == selected_district
        ]

    st.write(
        f"Найдено кофеен: **{len(filtered_data)}**"
    )

    st.dataframe(
        filtered_data[
            [
                "Наименование",
                "Район",
                "Рейтинг",
                "Количество отзывов",
                "Тип кофейни"
            ]
        ],
        width="stretch",
        hide_index=True
    )

    st.divider()

    # График рейтингов
    st.subheader("Распределение рейтингов")

    rating_chart = px.histogram(
        data,
        x="Рейтинг",
        nbins=10,
        title="Распределение рейтингов кофеен",
        labels={"Рейтинг": "Рейтинг"},
        color_discrete_sequence=["#DDA15E"]
    )

    rating_chart = coffee_chart(rating_chart)

    st.plotly_chart(
        rating_chart,
        width="stretch"
    )

    # Количество кофеен по районам
    st.subheader("Количество кофеен по районам")

    district_counts = (
        df["Район"]
        .value_counts()
        .reset_index()
    )

    district_counts.columns = [
        "Район",
        "Количество"
    ]

    district_chart = px.bar(
        district_counts,
        x="Район",
        y="Количество",
        title="Количество кофеен по районам",
        labels={
            "Район": "Район",
            "Количество": "Количество кофеен"
        },
        color="Количество",
        color_continuous_scale=[
            "#493126",
            "#A66A3F",
            "#DDA15E"
        ]
    )

    district_chart = coffee_chart(district_chart)

    st.plotly_chart(
        district_chart,
        width="stretch"
    )



# -------------------------------
# 7. Остальные страницы
# -------------------------------

elif page == "Анализ районов":

    st.header("Аналитика районов Бишкека")

    st.markdown(
        "Сравнение районов по количеству кофеен, рейтингам "
        "и структуре кофейного бизнеса."
    )

    st.divider()

    # Подготовка данных
    district_data = df.copy()

    district_data["Рейтинг"] = pd.to_numeric(
        district_data["Рейтинг"],
        errors="coerce"
    )

    district_data["Количество отзывов"] = pd.to_numeric(
        district_data["Количество отзывов"],
        errors="coerce"
    )

    # Нулевой рейтинг не учитываем при расчёте среднего
    district_data.loc[
        district_data["Рейтинг"] <= 0,
        "Рейтинг"
    ] = None

    # Статистика по районам
    district_stats = (
        district_data.groupby("Район")
        .agg(
            Количество=("Наименование", "count"),
            Средний_рейтинг=("Рейтинг", "mean"),
            Среднее_отзывов=("Количество отзывов", "mean")
        )
        .reset_index()
    )

    district_stats = district_stats.sort_values(
        "Количество",
        ascending=False
    )

    # Общие показатели
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Количество районов",
        district_stats["Район"].nunique()
    )

    col2.metric(
        "Всего кофеен",
        int(district_stats["Количество"].sum())
    )

    col3.metric(
        "Средний рейтинг",
        round(district_data["Рейтинг"].mean(), 2)
    )

    st.divider()

    # График 1. Количество кофеен
    st.subheader("1. Распределение кофеен по районам")

    fig_count = px.bar(
        district_stats,
        x="Район",
        y="Количество",
        text="Количество",
        color="Количество",
        color_continuous_scale=[
            "#493126",
            "#A66A3F",
            "#DDA15E"
        ],
        title="Количество заведений в каждом районе"
    )

    fig_count.update_traces(
        textposition="outside"
    )

    fig_count = coffee_chart(fig_count)

    st.plotly_chart(
        fig_count,
        width="stretch"
    )

    st.divider()

    # График 2. Средний рейтинг
    st.subheader("2. Средний рейтинг кофеен")

    fig_rating = px.bar(
        district_stats.sort_values(
            "Средний_рейтинг",
            ascending=True
        ),
        x="Средний_рейтинг",
        y="Район",
        orientation="h",
        text="Средний_рейтинг",
        color="Средний_рейтинг",
        color_continuous_scale=[
            "#493126",
            "#A66A3F",
            "#DDA15E"
        ],
        title="Сравнение среднего рейтинга"
    )

    fig_rating.update_traces(
        texttemplate="%{x:.2f}",
        textposition="outside"
    )

    fig_rating = coffee_chart(fig_rating)

    st.plotly_chart(
        fig_rating,
        width="stretch"
    )

    st.divider()

    # График 3. Сетевые и независимые кофейни
    st.subheader("3. Структура кофейного бизнеса")

    type_stats = (
        district_data.groupby(
            ["Район", "Тип кофейни"]
        )
        .size()
        .reset_index(name="Количество")
    )

    fig_type = px.bar(
        type_stats,
        x="Район",
        y="Количество",
        color="Тип кофейни",
        barmode="stack",
        text="Количество",
        color_discrete_map={
            "Независимая": "#DDA15E",
            "Сетевая": "#80604A"
        },
        title="Сетевые и независимые кофейни по районам"
    )

    fig_type = coffee_chart(fig_type)

    st.plotly_chart(
        fig_type,
        width="stretch"
    )

    st.divider()

    # Итоговая таблица
    st.subheader("4. Сводная статистика районов")

    display_stats = district_stats.copy()

    display_stats["Средний_рейтинг"] = (
        display_stats["Средний_рейтинг"].round(2)
    )

    display_stats["Среднее_отзывов"] = (
        display_stats["Среднее_отзывов"].round(1)
    )

    display_stats.columns = [
        "Район",
        "Количество кофеен",
        "Средний рейтинг",
        "Среднее количество отзывов"
    ]

    st.dataframe(
        display_stats,
        width="stretch",
        hide_index=True
    )




elif page == "Прогноз популярности":

    import re
    import numpy as np

    from sklearn.model_selection import train_test_split
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        roc_curve,
        roc_auc_score
    )

    st.header("Прогноз популярности кофеен")

    st.markdown(
        "Расширенная модель машинного обучения учитывает "
        "местоположение, тип заведения, рейтинг, категории, "
        "социальные сети и график работы."
    )

    st.divider()

    # 1. Подготовка исходных данных

    model_data = df.copy()

    # Преобразуем числовые столбцы
    numeric_columns = [
        "Рейтинг",
        "Количество отзывов",
        "Широта",
        "Долгота"
    ]

    for column in numeric_columns:
        model_data[column] = pd.to_numeric(
            model_data[column],
            errors="coerce"
        )

    # 2. Создание дополнительных признаков

    # Наличие социальных сетей и сайта
    social_columns = [
        "Instagram",
        "Facebook",
        "Twitter"
    ]

    for column in social_columns:
        model_data["Есть_" + column] = (
            model_data[column]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
            .astype(int)
        )

    model_data["Есть_сайт"] = (
        model_data["Веб-сайт"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .astype(int)
    )

    # Общее количество социальных сетей
    model_data["Количество_соцсетей"] = (
        model_data[
            [
                "Есть_Instagram",
                "Есть_Facebook",
                "Есть_Twitter"
            ]
        ].sum(axis=1)
    )

    # 3. Извлечение времени работы

    hours = model_data["Часы работы"].fillna("").astype(str)

    time_pattern = r"(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})"

    extracted = hours.str.extract(time_pattern)

    open_hour = (
        pd.to_numeric(extracted[0], errors="coerce")
        + pd.to_numeric(extracted[1], errors="coerce") / 60
    )

    close_hour = (
        pd.to_numeric(extracted[2], errors="coerce")
        + pd.to_numeric(extracted[3], errors="coerce") / 60
    )

    model_data["Час_открытия"] = open_hour
    model_data["Час_закрытия"] = close_hour

    # Продолжительность работы с учётом перехода через полночь
    model_data["Часы_работы_в_день"] = (
        (close_hour - open_hour) % 24
    )

    # 4. Формируем целевой признак

    model_data = model_data.dropna(
        subset=["Количество отзывов"]
    ).copy()

    popularity_threshold = (
        model_data["Количество отзывов"].median()
    )

    model_data["Популярность"] = (
        model_data["Количество отзывов"]
        > popularity_threshold
    ).astype(int)

    st.subheader("Критерий популярности")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Всего кофеен",
        len(model_data)
    )

    col2.metric(
        "Медиана отзывов",
        f"{popularity_threshold:.0f}"
    )

    col3.metric(
        "Признаков модели",
        15
    )

    st.caption(
        "Высокая популярность определяется количеством отзывов "
        "выше медианного значения."
    )

    st.divider()

    # 5. Выбираем признаки

    categorical_features = [
        "Район",
        "Микрорайон",
        "Описание",
        "Рубрики",
        "Тип",
        "Тип кофейни"
    ]

    numeric_features = [
        "Рейтинг",
        "Широта",
        "Долгота",
        "Есть_Instagram",
        "Есть_Facebook",
        "Есть_Twitter",
        "Есть_сайт",
        "Количество_соцсетей",
        "Час_открытия",
        "Час_закрытия",
        "Часы_работы_в_день"
    ]

    features = categorical_features + numeric_features

    X = model_data[features]
    y = model_data["Популярность"]

    # 6. Обработка признаков

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore")
                    )
                ]),
                categorical_features
            ),
            (
                "num",
                SimpleImputer(strategy="median"),
                numeric_features
            )
        ]
    )

    # 7. Создание модели

    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                min_samples_leaf=3,
                random_state=42,
                class_weight="balanced"
            )
        )
    ])

    # 8. Разделение данных 80/20

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 9. Обучение

    model.fit(X_train, y_train)

    # Сохраняем модель для использования на других страницах
    st.session_state["popularity_model"] = model
    st.session_state["popularity_features"] = features
    st.session_state["popularity_categories"] = categorical_features
    st.session_state["popularity_numeric"] = numeric_features

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    st.subheader("Качество модели")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy:.1%}")
    col2.metric("Precision", f"{precision:.1%}")
    col3.metric("Recall", f"{recall:.1%}")
    col4.metric("F1-score", f"{f1:.1%}")

    st.caption(
        "Показатели рассчитаны на тестовой выборке, "
        "не использованной при обучении."
    )

    # 10. Матрица ошибок

    st.subheader("Матрица ошибок")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    cm_fig = px.imshow(
        cm,
        text_auto=True,
        x=["Обычная", "Высокая"],
        y=["Обычная", "Высокая"],
        color_continuous_scale=[
            "#493126",
            "#A66A3F",
            "#DDA15E"
        ],
        title="Результаты классификации"
    )

    cm_fig = coffee_chart(cm_fig)


    st.plotly_chart(
        cm_fig,
        width="stretch"
    )

    # 11. ROC-кривая и AUC

    st.divider()

    st.subheader("ROC-кривая и AUC")

    st.write(
        "ROC-кривая показывает, насколько хорошо модель "
        "отличает высокопопулярные кофейни от обычных."
    )

    # Получаем вероятность высокой популярности
    probabilities = model.predict_proba(X_test)[:, 1]

    # Рассчитываем точки ROC-кривой
    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    # Рассчитываем площадь под кривой
    auc_value = roc_auc_score(
        y_test,
        probabilities
    )

    # Отображаем AUC
    st.metric(
        "AUC",
        f"{auc_value:.3f}"
    )

    # Создаём график
    roc_fig = px.line(
        x=fpr,
        y=tpr,
        title="ROC-кривая",
        labels={
            "x": "False Positive Rate",
            "y": "True Positive Rate"
        }
    )

    # Линия случайной модели
    roc_fig.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Случайная модель",
        line=dict(
            dash="dash",
            color="#0875C1"
        )
    )

    # Подпись основной кривой
    roc_fig.data[0].name = (
        f"ROC-кривая (AUC = {auc_value:.3f})"
    )

    roc_fig.update_layout(
        height=450,
        xaxis_range=[0, 1],
        yaxis_range=[0, 1],
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate"
    )

    roc_fig = coffee_chart(roc_fig)

    st.plotly_chart(
        roc_fig,
        width="stretch"
    )

    # Интерпретация результата
    if auc_value >= 0.9:
        st.success("Отличное разделение классов.")

    elif auc_value >= 0.8:
        st.success("Хорошее разделение классов.")

    elif auc_value >= 0.7:
        st.info("Удовлетворительное разделение классов.")

    else:
        st.warning(
            "Качество разделения классов невысокое. "
            "Модель нуждается в улучшении."
        )


    st.divider()

    # 11. Важность признаков модели

    st.subheader("Какие характеристики влияют на прогноз?")

    st.write(
        "График показывает относительную важность признаков, "
        "которые использует алгоритм Random Forest."
    )

    # Получаем названия признаков после обработки
    feature_names = model.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    # Получаем важность каждого признака
    importances = model.named_steps[
        "classifier"
    ].feature_importances_

    importance_df = pd.DataFrame({
        "Признак": feature_names,
        "Важность": importances
    })

    # Оставляем 15 наиболее важных признаков
    importance_df = importance_df.sort_values(
        "Важность",
        ascending=False
    ).head(15)

    importance_df["Важность, %"] = (
        importance_df["Важность"] * 100
    )

    # Строим график
    importance_fig = px.bar(
        importance_df.sort_values(
            "Важность, %",
            ascending=True
        ),
        x="Важность, %",
        y="Признак",
        orientation="h",
        color="Важность, %",
        color_continuous_scale=[
            "#493126",
            "#A66A3F",
            "#DDA15E"
        ],
        title="15 наиболее важных признаков"
    )

    importance_fig = coffee_chart(
        importance_fig
    )

    importance_fig.update_layout(
        height=600,
        yaxis_title="Характеристика",
        xaxis_title="Относительная важность, %"
    )

    st.plotly_chart(
        importance_fig,
        width="stretch"
    )

    st.caption(
        "Важность показывает вклад признаков в работу модели, "
        "но не доказывает причинно-следственную связь."
    )

    # 12. Сравнение алгоритмов

    st.subheader("Сравнение алгоритмов машинного обучения")

    st.write(
        "Сравним Random Forest и Logistic Regression "
        "на одинаковых обучающих и тестовых данных."
    )

    # Создаём вторую модель
    comparison_model = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # Обучаем Logistic Regression
    comparison_model.fit(X_train, y_train)

    # Получаем прогнозы
    rf_predictions = model.predict(X_test)
    lr_predictions = comparison_model.predict(X_test)

    # Рассчитываем метрики
    comparison_df = pd.DataFrame({
        "Модель": [
            "Random Forest",
            "Logistic Regression"
        ],
        "Accuracy": [
            accuracy_score(y_test, rf_predictions),
            accuracy_score(y_test, lr_predictions)
        ],
        "Precision": [
            precision_score(y_test, rf_predictions, zero_division=0),
            precision_score(y_test, lr_predictions, zero_division=0)
        ],
        "Recall": [
            recall_score(y_test, rf_predictions, zero_division=0),
            recall_score(y_test, lr_predictions, zero_division=0)
        ],
        "F1-score": [
            f1_score(y_test, rf_predictions, zero_division=0),
            f1_score(y_test, lr_predictions, zero_division=0)
        ]
    })

    st.dataframe(
        comparison_df.round(3),
        width="stretch",
        hide_index=True
    )

    # График сравнения
    comparison_long = comparison_df.melt(
        id_vars="Модель",
        var_name="Метрика",
        value_name="Значение"
    )

    comparison_fig = px.bar(
        comparison_long,
        x="Метрика",
        y="Значение",
        color="Модель",
        barmode="group",
        title="Сравнение качества двух моделей",
        color_discrete_sequence=[
            "#DDA15E",
            "#8C6245"
        ]
    )

    comparison_fig = coffee_chart(comparison_fig)

    comparison_fig.update_layout(
        yaxis_title="Значение метрики",
        xaxis_title="Метрика",
        yaxis_range=[0, 1]
    )

    st.plotly_chart(
        comparison_fig,
        width="stretch"
    )

    # Определяем лучшую модель по F1-score
    best_model_name = comparison_df.loc[
        comparison_df["F1-score"].idxmax(),
        "Модель"
    ]

    st.success(
        f"По метрике F1-score лучший результат показала модель: "
        f"{best_model_name}"
    )

    # Аналитический вывод
    st.subheader("Аналитический вывод")

    best_row = comparison_df[
        comparison_df["Модель"] == best_model_name
        ].iloc[0]

    st.write(
        f"Для прогнозирования популярности кофеен "
        f"лучше показала себя модель **{best_model_name}**."
    )

    st.write(
        f"Её Accuracy составляет "
        f"**{best_row['Accuracy']:.2%}**, "
        f"Precision — **{best_row['Precision']:.2%}**, "
        f"Recall — **{best_row['Recall']:.2%}**, "
        f"F1-score — **{best_row['F1-score']:.2%}**."
    )

    st.info(
        "В этом исследовании популярной считается кофейня, "
        "у которой количество отзывов выше медианного значения "
        "по исследуемому набору данных."
    )

    st.caption(
        "Результаты отражают качество моделей на тестовой выборке. "
        "Они не гарантируют такую же точность на новых данных."
    )

    st.divider()

    # 13. Форма прогноза

    st.divider()

    # 12. Форма прогноза


    # 11. Форма прогноза

    st.subheader("Прогноз для новой кофейни")

    st.write(
        "Укажи характеристики заведения. "
        "Модель рассчитает вероятность высокой популярности."
    )

    col1, col2 = st.columns(2)

    with col1:

        district = st.selectbox(
            "Район",
            sorted(model_data["Район"].dropna().unique())
        )

        microdistrict = st.selectbox(
            "Микрорайон",
            sorted(model_data["Микрорайон"].dropna().unique())
        )

        cafe_type = st.selectbox(
            "Тип кофейни",
            sorted(model_data["Тип кофейни"].dropna().unique())
        )

        description = st.selectbox(
            "Описание",
            sorted(model_data["Описание"].dropna().unique())
        )

        rubrics = st.selectbox(
            "Рубрики",
            sorted(model_data["Рубрики"].dropna().unique())
        )

        rating = st.slider(
            "Предполагаемый рейтинг",
            1.0,
            5.0,
            4.7,
            0.1
        )

    with col2:

        latitude = st.number_input(
            "Широта",
            value=42.8746,
            format="%.6f"
        )

        longitude = st.number_input(
            "Долгота",
            value=74.5698,
            format="%.6f"
        )

        instagram = st.checkbox("Есть Instagram")
        facebook = st.checkbox("Есть Facebook")
        twitter = st.checkbox("Есть Twitter")
        website = st.checkbox("Есть веб-сайт")

        opening = st.slider(
            "Час открытия",
            0, 23, 8
        )

        closing = st.slider(
            "Час закрытия",
            1, 24, 22
        )

    # 12. Вычисление признаков новой кофейни

    if st.button(
        "Рассчитать популярность",
        width="stretch"
    ):

        st.write("### Выбранные характеристики")

        st.write({
            "Instagram": instagram,
            "Facebook": facebook,
            "Twitter": twitter,
            "Веб-сайт": website,
            "Количество социальных сетей":
                int(instagram) + int(facebook) + int(twitter)
        })

        hours_per_day = (closing - opening) % 24

        new_cafe = pd.DataFrame({
            "Район": [district],
            "Микрорайон": [microdistrict],
            "Описание": [description],
            "Рубрики": [rubrics],
            "Тип": ["branch"],
            "Тип кофейни": [cafe_type],

            "Рейтинг": [rating],
            "Широта": [latitude],
            "Долгота": [longitude],

            "Есть_Instagram": [int(instagram)],
            "Есть_Facebook": [int(facebook)],
            "Есть_Twitter": [int(twitter)],
            "Есть_сайт": [int(website)],

            "Количество_соцсетей": [
                int(instagram) + int(facebook) + int(twitter)
            ],

            "Час_открытия": [opening],
            "Час_закрытия": [closing],
            "Часы_работы_в_день": [hours_per_day]
        })

        probability = model.predict_proba(
            new_cafe[features]
        )[0][1]

        prediction = model.predict(
            new_cafe[features]
        )[0]

        st.divider()

        st.subheader("Результат прогноза")

        col1, col2 = st.columns(2)

        col1.metric(
            "Вероятность высокой популярности",
            f"{probability:.1%}"
        )

        if prediction == 1:
            col2.success("Высокая популярность")
        else:
            col2.warning("Обычная популярность")

        probability_fig = px.bar(
            x=["Высокая популярность"],
            y=[probability * 100],
            text=[f"{probability:.1%}"],
            title="Вероятность высокой популярности",
            labels={
                "x": "",
                "y": "Вероятность, %"
            }
        )

        probability_fig.update_traces(
            marker_color="#DDA15E",
            textposition="outside"
        )

        probability_fig.update_yaxes(
            range=[0, 110]
        )

        probability_fig = coffee_chart(
            probability_fig
        )

        st.plotly_chart(
            probability_fig,
            width="stretch"
        )


        # 13. Сравнение влияния социальных сетей

        st.divider()

        st.subheader("Влияние социальных сетей")

        st.write(
            "Сравним прогноз для одной кофейни "
            "при разных вариантах присутствия в социальных сетях."
        )

        # Создаём четыре одинаковых варианта кофейни
        # Меняем только Instagram и Facebook

        scenarios = [
            {
                "Вариант": "Без Instagram и Facebook",
                "Instagram": 0,
                "Facebook": 0
            },
            {
                "Вариант": "Только Instagram",
                "Instagram": 1,
                "Facebook": 0
            },
            {
                "Вариант": "Только Facebook",
                "Instagram": 0,
                "Facebook": 1
            },
            {
                "Вариант": "Instagram + Facebook",
                "Instagram": 1,
                "Facebook": 1
            }
        ]

        comparison_results = []

        for scenario in scenarios:

            scenario_cafe = new_cafe.copy()

            scenario_cafe["Есть_Instagram"] = (
                scenario["Instagram"]
            )

            scenario_cafe["Есть_Facebook"] = (
                scenario["Facebook"]
            )

            scenario_cafe["Количество_соцсетей"] = (
                scenario["Instagram"]
                + scenario["Facebook"]
                + int(twitter)
            )

            scenario_probability = model.predict_proba(
                scenario_cafe[features]
            )[0][1]

            comparison_results.append({
                "Вариант": scenario["Вариант"],
                "Вероятность": scenario_probability * 100
            })

        comparison_df = pd.DataFrame(
            comparison_results
        )

        # График сравнения

        comparison_fig = px.bar(
            comparison_df,
            x="Вариант",
            y="Вероятность",
            text=comparison_df["Вероятность"].apply(
                lambda value: f"{value:.1f}%"
            ),
            color="Вероятность",
            color_continuous_scale=[
                "#493126",
                "#A66A3F",
                "#DDA15E"
            ],
            title="Сравнение вероятности популярности"
        )

        comparison_fig.update_traces(
            textposition="outside"
        )

        comparison_fig.update_yaxes(
            range=[0, 110],
            title="Вероятность высокой популярности, %"
        )

        comparison_fig = coffee_chart(
            comparison_fig
        )

        st.plotly_chart(
            comparison_fig,
            width="stretch"
        )

        st.dataframe(
            comparison_df,
            width="stretch",
            hide_index=True
        )

        st.info(
            "Это сравнение показывает реакцию обученной модели "
            "на изменение признаков. Оно не доказывает, "
            "что социальные сети сами по себе вызывают рост популярности."
        )


        st.caption(
            "Прогноз является статистической оценкой модели, "
            "а не гарантией коммерческого успеха."
        )




elif page == "Выбор места для бизнеса":

    st.title("Прогноз перспективности новой кофейни")

    st.write(
        "Укажите характеристики будущей кофейни. "
        "Модель Random Forest оценит вероятность высокой популярности."
    )

    # Проверяем, обучена ли модель
    if "popularity_model" not in st.session_state:

        st.warning(
            "Сначала откройте страницу «Прогноз популярности», "
            "чтобы обучить модель."
        )

    else:

        model = st.session_state["popularity_model"]

        st.subheader("1. Расположение кофейни")

        # Получаем список районов из датасета
        districts = sorted(
            df["Район"].dropna().astype(str).unique().tolist()
        )

        district = st.selectbox(
            "Выберите район",
            districts
        )

        # Получаем данные выбранного района
        district_data = df[
            df["Район"].astype(str) == district
        ]

        # Выбор микрорайона
        microdistrict_options = sorted(
            district_data["Микрорайон"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        if microdistrict_options:
            microdistrict = st.selectbox(
                "Микрорайон",
                microdistrict_options
            )
        else:
            microdistrict = "Не указано"


        # Координаты района
        latitude = pd.to_numeric(
            district_data["Широта"],
            errors="coerce"
        ).median()

        longitude = pd.to_numeric(
            district_data["Долгота"],
            errors="coerce"
        ).median()

        st.caption(
            "Координаты автоматически определяются "
            "по существующим кофейням выбранного района."
        )

        st.divider()

        st.subheader("2. Характеристики кофейни")

        col1, col2 = st.columns(2)

        with col1:

            cafe_type = st.selectbox(
                "Тип кофейни",
                sorted(
                    df["Тип кофейни"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )

            object_types = sorted(
                df["Тип"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            object_type = st.selectbox(
                "Тип объекта",
                object_types
            )

            cafe_rating = st.slider(
                "Предполагаемый рейтинг",
                min_value=1.0,
                max_value=5.0,
                value=4.5,
                step=0.1
            )

            has_instagram = st.checkbox(
                "Есть Instagram",
                value=True
            )

            has_facebook = st.checkbox(
                "Есть Facebook"
            )

        with col2:

            cafe_description = st.selectbox(
                "Описание",
                sorted(
                    df["Описание"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )

            cafe_rubrics = st.selectbox(
                "Категория",
                sorted(
                    df["Рубрики"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )

            has_twitter = st.checkbox(
                "Есть Twitter"
            )

            has_website = st.checkbox(
                "Есть веб-сайт"
            )

        # Дополнительные характеристики
        st.divider()

        st.subheader("3. Режим работы")

        col1, col2 = st.columns(2)

        with col1:
            opening_hour = st.slider(
                "Час открытия",
                0, 23, 8
            )

        with col2:
            closing_hour = st.slider(
                "Час закрытия",
                0, 23, 22
            )

        # Рассчитываем продолжительность работы
        working_hours = (
            closing_hour - opening_hour
        ) % 24

        st.write(
            f"Продолжительность работы: {working_hours} часов"
        )

        # Формируем данные для модели
        new_cafe = pd.DataFrame([{
            "Район": district,
            "Микрорайон": microdistrict,
            "Описание": cafe_description,
            "Рубрики": cafe_rubrics,
            "Тип": object_type,
            "Тип кофейни": cafe_type,

            "Рейтинг": cafe_rating,
            "Широта": latitude,
            "Долгота": longitude,

            "Есть_Instagram": int(has_instagram),
            "Есть_Facebook": int(has_facebook),
            "Есть_Twitter": int(has_twitter),
            "Есть_сайт": int(has_website),

            "Количество_соцсетей": (
                int(has_instagram)
                + int(has_facebook)
                + int(has_twitter)
            ),

            "Час_открытия": opening_hour,
            "Час_закрытия": closing_hour,
            "Часы_работы_в_день": working_hours
        }])

        required_features = st.session_state["popularity_features"]
        new_cafe = new_cafe.reindex(columns=required_features)

        st.divider()

        # Кнопка прогноза
        if st.button(
            "Рассчитать прогноз",
            type="primary",
            width="stretch"
        ):

            probability = model.predict_proba(
                new_cafe
            )[0][1]

            st.session_state["business_probability"] = probability
            st.session_state["business_district"] = district

        # Отображаем результат
        if "business_probability" in st.session_state:

            probability = st.session_state[
                "business_probability"
            ]

            st.subheader("Результат прогнозирования")

            st.metric(
                "Вероятность высокой популярности",
                f"{probability * 100:.1f}%"
            )

            st.progress(float(probability))

            if probability >= 0.7:

                st.success(
                    "Модель оценивает вероятность высокой "
                    "популярности как повышенную."
                )

            elif probability >= 0.4:

                st.warning(
                    "Модель показывает умеренную вероятность "
                    "высокой популярности."
                )

            else:

                st.error(
                    "Модель показывает низкую вероятность "
                    "высокой популярности."
                )

            st.caption(
                "Это прогноз класса популярности, основанный "
                "на существующих данных. Он не является "
                "прогнозом прибыли или гарантией успеха бизнеса."
            )


            st.divider()

            # Анализ конкурентов
            st.subheader("Анализ конкурентов в выбранном районе")

            selected_district = st.session_state[
                "business_district"
            ]

            competitors = df[
                df["Район"].astype(str) == selected_district
            ].copy()

            competitors["Рейтинг"] = pd.to_numeric(
                competitors["Рейтинг"],
                errors="coerce"
            )

            competitors["Количество отзывов"] = pd.to_numeric(
                competitors["Количество отзывов"],
                errors="coerce"
            )

            cafe_count = len(competitors)

            average_rating = competitors[
                "Рейтинг"
            ].mean()

            average_reviews = competitors[
                "Количество отзывов"
            ].mean()

            total_reviews = competitors[
                "Количество отзывов"
            ].sum()

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Кофеен в районе",
                    cafe_count
                )

            with col2:
                st.metric(
                    "Средний рейтинг",
                    f"{average_rating:.2f}"
                    if pd.notna(average_rating)
                    else "Нет данных"
                )

            with col3:
                st.metric(
                    "Среднее количество отзывов",
                    f"{average_reviews:.1f}"
                    if pd.notna(average_reviews)
                    else "Нет данных"
                )

            st.write(
                f"Всего отзывов у заведений района: "
                f"**{total_reviews:.0f}**"
            )

            # Диаграмма конкурентов
            if not competitors.empty:

                competitors_chart = (
                    competitors.groupby("Наименование")
                    ["Количество отзывов"]
                    .sum()
                    .sort_values(ascending=False)
                    .head(10)
                    .reset_index()
                )

                competitors_fig = px.bar(
                    competitors_chart,
                    x="Количество отзывов",
                    y="Наименование",
                    orientation="h",
                    title="Топ-10 кофеен района по количеству отзывов",
                    color="Количество отзывов",
                    color_continuous_scale=[
                        "#493126",
                        "#A66A3F",
                        "#DDA15E"
                    ]
                )

                competitors_fig = coffee_chart(
                    competitors_fig
                )

                competitors_fig.update_layout(
                    height=450,
                    yaxis_title="Кофейня",
                    xaxis_title="Количество отзывов",
                    yaxis={"categoryorder": "total ascending"}
                )

                st.plotly_chart(
                    competitors_fig,
                    width="stretch"
                )

            st.caption(
                "Количество отзывов используется как приблизительный "
                "показатель популярности существующих заведений, "
                "а не как точное количество клиентов."
            )


            st.divider()

            # Сравнение районов
            st.subheader("Сравнение с другими районами")

            comparison_data = df.copy()

            comparison_data["Рейтинг"] = pd.to_numeric(
                comparison_data["Рейтинг"],
                errors="coerce"
            )

            comparison_data["Количество отзывов"] = pd.to_numeric(
                comparison_data["Количество отзывов"],
                errors="coerce"
            )

            # Группировка по районам
            district_comparison = comparison_data.groupby(
                "Район"
            ).agg(
                Количество_кофеен=("Наименование", "count"),
                Средний_рейтинг=("Рейтинг", "mean"),
                Среднее_отзывов=("Количество отзывов", "mean"),
                Всего_отзывов=("Количество отзывов", "sum")
            ).reset_index()

            # Отмечаем выбранный район
            district_comparison["Статус"] = (
                district_comparison["Район"]
                .astype(str)
                .apply(
                    lambda x: (
                        "Выбранный район"
                        if x == selected_district
                        else "Другие районы"
                    )
                )
            )

            # График количества кофеен
            st.write(
                "Количество действующих кофеен по районам"
            )

            district_fig = px.bar(
                district_comparison.sort_values(
                    "Количество_кофеен",
                    ascending=True
                ),
                x="Количество_кофеен",
                y="Район",
                orientation="h",
                color="Статус",
                color_discrete_map={
                    "Выбранный район": "#DDA15E",
                    "Другие районы": "#8C6245"
                },
                title="Конкуренция по районам"
            )

            district_fig = coffee_chart(district_fig)

            district_fig.update_layout(
                height=450,
                xaxis_title="Количество кофеен",
                yaxis_title="Район"
            )

            st.plotly_chart(
                district_fig,
                width="stretch"
            )

            # Таблица сравнения
            st.write("Сводная таблица районов")

            district_comparison = district_comparison.sort_values(
                "Количество_кофеен",
                ascending=False
            )

            st.dataframe(
                district_comparison[
                    [
                        "Район",
                        "Количество_кофеен",
                        "Средний_рейтинг",
                        "Среднее_отзывов",
                        "Статус"
                    ]
                ].round(2),
                width="stretch",
                hide_index=True
            )

            # КАРТА КОФЕЕН ПО РАЙОНАМ



            st.divider()

            st.subheader("Карта расположения кофеен")

            # Копируем данные
            map_data = df.copy()

            # Преобразуем координаты в числа
            map_data["Широта"] = pd.to_numeric(
                map_data["Широта"],
                errors="coerce"
            )

            map_data["Долгота"] = pd.to_numeric(
                map_data["Долгота"],
                errors="coerce"
            )

            # Убираем строки без координат и района
            map_data = map_data.dropna(
                subset=["Широта", "Долгота", "Район"]
            )

            # Создаём карту
            fig_map = px.scatter_map(
                map_data,
                lat="Широта",
                lon="Долгота",
                color="Район",
                hover_name="Наименование",
                hover_data=[
                    "Рейтинг",
                    "Количество отзывов",
                    "Тип кофейни"
                ],
                zoom=11,
                height=600,
                map_style="open-street-map"
            )

            st.plotly_chart(
                fig_map,
                width="stretch"
            )

            st.divider()

            st.subheader("Популярность кофеен по районам")

            # Преобразуем количество отзывов в числа
            district_map_data = map_data.copy()

            district_map_data["Количество отзывов"] = pd.to_numeric(
                district_map_data["Количество отзывов"],
                errors="coerce"
            )

            # Собираем статистику по каждому району
            popularity_map = district_map_data.groupby(
                "Район"
            ).agg(
                Широта=("Широта", "median"),
                Долгота=("Долгота", "median"),
                Среднее_количество_отзывов=(
                    "Количество отзывов", "mean"
                ),
                Количество_кофеен=("Наименование", "count")
            ).reset_index()

            # Убираем районы без координат и данных о популярности
            popularity_map = popularity_map.dropna(
                subset=[
                    "Широта",
                    "Долгота",
                    "Среднее_количество_отзывов"
                ]
            )

            # Строим карту популярности
            popularity_fig = px.scatter_map(
                popularity_map,
                lat="Широта",
                lon="Долгота",
                color="Среднее_количество_отзывов",
                size="Количество_кофеен",
                hover_name="Район",
                hover_data={
                    "Среднее_количество_отзывов": ":.1f",
                    "Количество_кофеен": True
                },
                color_continuous_scale=[
                    "#2E8B57",
                    "#F4C542",
                    "#E76F51"
                ],
                zoom=10,
                height=550,
                map_style="open-street-map",
                title="Среднее количество отзывов по районам"
            )

            popularity_fig.update_layout(
                coloraxis_colorbar_title="Среднее число отзывов"
            )

            st.plotly_chart(
                popularity_fig,
                width="stretch"
            )

            st.caption(
                "Размер маркера показывает количество кофеен, "
                "а цвет — среднее количество отзывов на одну кофейню. "
                "Это оценка популярности по имеющимся данным."
            )

            # Положение выбранного района
            selected_row = district_comparison[
                district_comparison["Район"].astype(str)
                == selected_district
            ]

            if not selected_row.empty:

                selected_count = int(
                    selected_row.iloc[0]["Количество_кофеен"]
                )

                all_counts = district_comparison[
                    "Количество_кофеен"
                ]

                position = (
                    all_counts > selected_count
                ).sum() + 1

                st.info(
                    f"В выбранном районе {selected_count} кофеен. "
                    f"По количеству заведений он занимает "
                    f"{position}-е место среди "
                    f"{len(district_comparison)} районов."
                )

                st.divider()

                # Итоговая рекомендация
                st.subheader("Итоговая оценка выбранного места")

                average_competition = district_comparison[
                    "Количество_кофеен"
                ].median()

                if selected_count > average_competition:
                    competition_level = "Высокая"
                    competition_text = (
                        "В районе работает больше кофеен, "
                        "чем в типичном районе выборки."
                    )
                else:
                    competition_level = "Умеренная или низкая"
                    competition_text = (
                        "Количество кофеен не превышает "
                        "медианное значение по районам."
                    )

                st.write(
                    f"**Вероятность высокой популярности:** "
                    f"{probability * 100:.1f}%"
                )

                st.write(
                    f"**Уровень конкуренции:** {competition_level}"
                )

                st.write(competition_text)

                # Формируем рекомендацию
                if probability >= 0.7 and selected_count <= average_competition:

                    st.success(
                        "Перспективный вариант для дальнейшего изучения. "
                        "Модель показывает высокую вероятность популярности, "
                        "а количество конкурентов относительно небольшое."
                    )

                elif probability >= 0.7 and selected_count > average_competition:

                    st.warning(
                        "Потенциал популярности высокий, но конкуренция "
                        "выше медианного уровня. Необходимо дополнительно "
                        "изучить расположение конкурентов."
                    )

                elif probability >= 0.4:

                    st.warning(
                        "Результат неоднозначный. Перед открытием кофейни "
                        "рекомендуется сравнить несколько районов "
                        "и изучить спрос."
                    )

                else:

                    st.error(
                        "По текущим характеристикам вероятность высокой "
                        "популярности невысокая. Стоит рассмотреть "
                        "изменение характеристик кофейни или другой район."
                    )

                st.caption(
                    "Рекомендация является результатом аналитической "
                    "оценки, а не гарантией коммерческого успеха. "
                    "В модели не учитываются аренда, зарплаты, "
                    "проходимость и расходы."
                )



