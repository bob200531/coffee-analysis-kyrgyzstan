
# -*- coding: utf-8 -*-

"""
Интерактивная демонстрация алгоритма K-Means.
Запуск: streamlit run algorithm_animation.py
"""

from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.metrics import pairwise_distances_argmin
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.cluster import kmeans_plusplus


# =====================================================
# 1. НАСТРОЙКИ
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "final_dataset_readable.csv"

RANDOM_STATE = 42
N_CLUSTERS = 4

NUMERIC_FEATURES = ["Широта", "Долгота"]

CATEGORICAL_FEATURES = [
    "Описание",
    "Рубрики",
    "Район",
    "Тип кофейни",
    "Есть Instagram",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# =====================================================
# 2. ОФОРМЛЕНИЕ СТРАНИЦЫ
# =====================================================

st.set_page_config(
    page_title="Анимация K-Means",
    page_icon="☕",
    layout="wide",
)

st.markdown("""
<style>
.stApp {
    background-color: #17110e;
    color: #f5e6d3;
}

h1, h2, h3 {
    color: #dda15e !important;
}

div[data-testid="stMetric"] {
    background: #2b211b;
    border: 1px solid #684a32;
    padding: 15px;
    border-radius: 12px;
}

div[data-testid="stMetric"] label {
    color: #d9b58b !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #dda15e !important;
}

.stButton button {
    background-color: #a66a36;
    color: white;
    border-radius: 8px;
    border: none;
}

.stButton button:hover {
    background-color: #c78b50;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# =====================================================

@st.cache_data
def load_data():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "Не найден final_dataset_readable.csv. "
            "Положите его рядом с algorithm_animation.py."
        )

    df = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")

    required_columns = [
        "Наименование",
        "Широта",
        "Долгота",
        "Описание",
        "Рубрики",
        "Район",
        "Тип кофейни",
        "Instagram",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "В датасете отсутствуют столбцы: "
            + ", ".join(missing)
        )

    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df["Есть Instagram"] = df["Instagram"].apply(
        lambda value: (
            "Да"
            if pd.notna(value) and str(value).strip()
            else "Нет"
        )
    )

    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].apply(
            lambda value: (
                value.strip()
                if isinstance(value, str)
                else value
            )
        )

        df[column] = df[column].replace("", np.nan)

    return df



@st.cache_resource
def prepare_algorithm():

    df = load_data()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    X = df[FEATURES].copy()
    X_prepared = preprocessor.fit_transform(X)

    if hasattr(X_prepared, "toarray"):
        X_prepared = X_prepared.toarray()

    # PCA используется только для отображения точек.
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_2d = pca.fit_transform(X_prepared)

    # Выбираем начальные центры методом K-Means++.
    centers, _ = kmeans_plusplus(
        X_prepared,
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
    )

    snapshots = []

    max_iterations = 30

    for iteration in range(max_iterations):

        # ШАГ 1. Каждая точка выбирает ближайший центр.
        labels = pairwise_distances_argmin(
            X_prepared,
            centers,
        )

        # Сохраняем текущее состояние.
        snapshots.append({
            "iteration": iteration,
            "labels": labels.copy(),
            "centers": centers.copy(),
        })

        # ШАГ 2. Пересчитываем центры кластеров.
        new_centers = centers.copy()

        for cluster_id in range(N_CLUSTERS):

            cluster_points = X_prepared[
                labels == cluster_id
            ]

            if len(cluster_points) > 0:
                new_centers[cluster_id] = (
                    cluster_points.mean(axis=0)
                )

        # Проверяем, перестали ли центры перемещаться.
        if np.allclose(centers, new_centers):
            break

        centers = new_centers

    # Добавляем последнее состояние после перемещения центров.
    final_labels = pairwise_distances_argmin(
        X_prepared,
        centers,
    )

    if (
        not np.array_equal(
            snapshots[-1]["labels"],
            final_labels,
        )
        or not np.allclose(
            snapshots[-1]["centers"],
            centers,
        )
    ):
        snapshots.append({
            "iteration": len(snapshots),
            "labels": final_labels.copy(),
            "centers": centers.copy(),
        })

    # Переводим центры в пространство PCA для графика.
    for snapshot in snapshots:
        snapshot["centers_2d"] = pca.transform(
            snapshot["centers"]
        )

    silhouette = silhouette_score(
        X_prepared,
        final_labels,
    )

    return (
        df,
        X_2d,
        snapshots,
        silhouette,
        pca.explained_variance_ratio_.sum(),
    )


# =====================================================
# РЕГРЕССИЯ: ПОШАГОВОЕ ОБУЧЕНИЕ
# =====================================================

@st.cache_resource
def prepare_regression():

    df = load_data()

    # Оставляем только кофейни с корректным рейтингом.
    regression_df = df[
        df["Рейтинг"].notna()
        & (df["Рейтинг"] > 0)
        & df["Количество отзывов"].notna()
    ].copy()

    numeric_features = [
        "Широта",
        "Долгота",
        "Количество отзывов",
    ]

    categorical_features = CATEGORICAL_FEATURES

    features = numeric_features + categorical_features

    X = regression_df[features].copy()
    y = regression_df["Рейтинг"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    X_train_prepared = preprocessor.fit_transform(X_train)
    X_test_prepared = preprocessor.transform(X_test)

    model = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        random_state=42,
    )

    model.fit(X_train_prepared, y_train)

    # Получаем прогноз после каждого добавленного дерева.
    predictions_by_step = list(
        model.staged_predict(X_test_prepared)
    )

    # Считаем ошибку после каждого шага.
    errors = []

    for predictions in predictions_by_step:
        errors.append(
            mean_absolute_error(y_test, predictions)
        )

    return (
        y_test.to_numpy(),
        predictions_by_step,
        errors,
        model,
    )

# =====================================================
# КЛАССИФИКАЦИЯ: ПОДГОТОВКА ДАННЫХ
# =====================================================


@st.cache_resource
def prepare_classification():

    df = load_data()

    classification_df = df[
        df["Количество отзывов"].notna()
        & (df["Количество отзывов"] >= 0)
    ].copy()

    # Разделяем кофейни на три класса.
    low_limit, high_limit = (
        classification_df["Количество отзывов"]
        .quantile([1 / 3, 2 / 3])
    )

    classification_df["Класс популярности"] = np.select(
        [
            classification_df["Количество отзывов"] <= low_limit,
            classification_df["Количество отзывов"] <= high_limit,
        ],
        [
            "Низкая",
            "Средняя",
        ],
        default="Высокая",
    )

    # Признаки для классификации.
    X = classification_df[FEATURES].copy()
    y = classification_df["Класс популярности"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    X_train_prepared = preprocessor.fit_transform(X_train)
    X_test_prepared = preprocessor.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )

    model.fit(X_train_prepared, y_train)

    # Получаем прогноз после каждого добавленного дерева.
    predictions_by_step = []

    # Сумма вероятностей классов от деревьев.
    probability_sum = np.zeros(
        (X_test_prepared.shape[0], len(model.classes_))
    )

    for tree in model.estimators_:

        # Каждое дерево рассчитывает вероятности классов.
        tree_probabilities = tree.predict_proba(
            X_test_prepared
        )

        probability_sum += tree_probabilities

        # Усредняем вероятности по уже добавленным деревьям.
        average_probabilities = (
            probability_sum / len(predictions_by_step + [None])
        )

        # Выбираем класс с наибольшей вероятностью.
        predicted_classes = model.classes_[
            np.argmax(average_probabilities, axis=1)
        ]

        predictions_by_step.append(
            predicted_classes.copy()
        )

    accuracies = []
    f1_scores = []

    for predictions in predictions_by_step:

        accuracies.append(
            accuracy_score(y_test, predictions)
        )

        f1_scores.append(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        )

    return (
        y_test.to_numpy(),
        predictions_by_step,
        accuracies,
        f1_scores,
        classification_df["Класс популярности"].value_counts(),
        low_limit,
        high_limit,
    )




# =====================================================
# 4. ЗАГОЛОВОК
# =====================================================

st.title("☕ Как работает алгоритм K-Means")

st.markdown("""
Интерактивная демонстрация машинного обучения
на данных кофеен Кыргызстана.

Посмотри, как алгоритм анализирует данные,
находит похожие объекты и распределяет их по группам.
""")

st.divider()


# =====================================================
# 5. ПОЛУЧЕНИЕ ДАННЫХ
# =====================================================

try:
    df, X_2d, snapshots, silhouette, explained_variance = (
        prepare_algorithm()
    )

except Exception as error:
    st.error(f"Ошибка: {error}")
    st.stop()


# =====================================================
# 6. ОСНОВНАЯ ИНФОРМАЦИЯ
# =====================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Кофейни", len(df))

with col2:
    st.metric("Кластеров", N_CLUSTERS)

with col3:
    st.metric("Итераций", len(snapshots))

with col4:
    st.metric("Silhouette", f"{silhouette:.4f}")


st.divider()


# =====================================================
# 7. ЭТАПЫ АЛГОРИТМА
# =====================================================

st.subheader("Этапы работы алгоритма")

st.markdown("""
**Шаг 1.** Загрузка данных.

**Шаг 2.** Подготовка признаков: заполнение пропусков,
масштабирование и кодирование категорий.

**Шаг 3.** Выбор начальных центров кластеров.

**Шаг 4.** Распределение кофеен по ближайшим центрам.

**Шаг 5.** Пересчёт центров и повторение процесса.

**Шаг 6.** Получение итоговых групп.
""")



# =====================================================
# 8. ИНТЕРАКТИВНАЯ АНИМАЦИЯ K-MEANS
# =====================================================

st.divider()

st.subheader("🎬 Как меняются кластеры")

st.write(
    "Нажимай «Следующий шаг» или включи автоматическое "
    "воспроизведение. Наблюдай, как меняются цвета точек "
    "и перемещаются центры."
)

# Запоминаем текущий шаг между обновлениями Streamlit.
if "kmeans_step" not in st.session_state:
    st.session_state.kmeans_step = 0

if "kmeans_playing" not in st.session_state:
    st.session_state.kmeans_playing = False

# Ограничиваем шаг, если число итераций изменилось.
st.session_state.kmeans_step = min(
    st.session_state.kmeans_step,
    len(snapshots) - 1,
)


@st.fragment(run_every=1.0)
def show_kmeans_animation():

    total_steps = len(snapshots)

    # Автоматическое воспроизведение.
    if st.session_state.kmeans_playing:

        if st.session_state.kmeans_step < total_steps - 1:
            st.session_state.kmeans_step += 1
        else:
            st.session_state.kmeans_playing = False

    # Кнопки управления.
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button(
            "⏮ Сначала",
            use_container_width=True,
        ):
            st.session_state.kmeans_step = 0
            st.session_state.kmeans_playing = False

    with col2:
        if st.button(
            "◀ Назад",
            use_container_width=True,
            disabled=st.session_state.kmeans_step == 0,
        ):
            st.session_state.kmeans_step -= 1
            st.session_state.kmeans_playing = False

    with col3:
        if st.button(
            "Следующий ▶",
            use_container_width=True,
            disabled=st.session_state.kmeans_step == total_steps - 1,
        ):
            st.session_state.kmeans_step += 1
            st.session_state.kmeans_playing = False

    with col4:
        if st.button(
            "⏸ Пауза" if st.session_state.kmeans_playing
            else "▶ Автоматически",
            use_container_width=True,
        ):
            st.session_state.kmeans_playing = (
                not st.session_state.kmeans_playing
            )

            if (
                st.session_state.kmeans_step == total_steps - 1
                and st.session_state.kmeans_playing
            ):
                st.session_state.kmeans_step = 0

    step = st.session_state.kmeans_step
    current = snapshots[step]

    labels = current["labels"]
    centers_2d = current["centers_2d"]

    # Считаем, сколько точек поменяли кластер.
    changed_points = 0

    if step > 0:
        previous_labels = snapshots[step - 1]["labels"]

        changed_points = int(
            np.sum(labels != previous_labels)
        )

    # Считаем перемещение центров на графике PCA.
    center_movement = 0.0

    if step > 0:
        previous_centers = snapshots[step - 1]["centers_2d"]

        center_movement = float(
            np.linalg.norm(
                centers_2d - previous_centers
            )
        )

    st.progress(
        (step + 1) / total_steps,
        text=f"Итерация {step + 1} из {total_steps}",
    )

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Текущая итерация",
        f"{step + 1}/{total_steps}",
    )

    metric2.metric(
        "Изменили кластер",
        changed_points,
    )

    metric3.metric(
        "Перемещение центров",
        f"{center_movement:.3f}",
    )

    # Формируем данные для графика.
    plot_df = pd.DataFrame({
        "PCA 1": X_2d[:, 0],
        "PCA 2": X_2d[:, 1],
        "Кластер": [
            f"Кластер {value + 1}"
            for value in labels
        ],
        "Название": df["Наименование"].astype(str),
    })

    fig = px.scatter(
        plot_df,
        x="PCA 1",
        y="PCA 2",
        color="Кластер",
        hover_name="Название",
        color_discrete_sequence=[
            "#e76f51",
            "#2a9d8f",
            "#8d78b5",
            "#dda15e",
        ],
        title=f"Распределение кофеен — шаг {step + 1}",
    )

    fig.update_traces(
        marker=dict(
            size=11,
            opacity=0.85,
        )
    )

    # Показываем центры кластеров.
    fig.add_trace(go.Scatter(
        x=centers_2d[:, 0],
        y=centers_2d[:, 1],
        mode="markers+text",
        name="Центры",
        text=[
            f"Центр {i + 1}"
            for i in range(N_CLUSTERS)
        ],
        textposition="top center",
        marker=dict(
            symbol="x",
            size=20,
            color="white",
            line=dict(width=3),
        ),
    ))

    fig.update_layout(
        template="plotly_dark",
        height=600,
        paper_bgcolor="#17110e",
        plot_bgcolor="#211914",
        legend_title="Группы",
        uirevision="kmeans_animation",
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="kmeans_animation_chart",
    )

    # Объяснение текущего этапа.
    if step == 0:

        st.info(
            "Начальное состояние: кофейни распределены "
            "по ближайшим начальным центрам K-Means++."
        )

    elif step == total_steps - 1:

        st.success(
            "Завершение: центры больше не перемещаются "
            "или достигнут предел итераций. "
            "Получено итоговое распределение."
        )

    else:

        st.info(
            f"На этой итерации {changed_points} кофеен "
            "изменили принадлежность к кластеру. "
            "Центры переместились на "
            f"{center_movement:.3f} единиц в проекции PCA."
        )


show_kmeans_animation()


# # =====================================================
# # 9. ОБЪЯСНЕНИЕ ТЕКУЩЕГО ШАГА
# # =====================================================
#
# st.subheader("Что сейчас происходит?")
#
# if step == 0:
#
#     st.info("""
#     **Начальное состояние**
#
#     Алгоритм получил исходные данные и выбрал начальные
#     центры четырёх кластеров.
#
#     Пока группы ещё не стабилизировались.
#     """)
#
# elif step < len(snapshots) - 1:
#
#     st.info(f"""
#     **Итерация {step + 1}**
#
#     Алгоритм определил расстояние от каждой кофейни
#     до центров кластеров.
#
#     Затем каждая кофейня была отнесена к ближайшему центру.
#     После этого центры пересчитываются по среднему
#     положению объектов в каждой группе.
#     """)
#
# else:
#
#     st.success("""
#     **Финальное состояние**
#
#     Алгоритм завершил демонстрационные итерации.
#
#     Каждая кофейня отнесена к ближайшему центру,
#     а группы больше не меняются либо достигнут
#     установленный предел итераций.
#     """)
#
#
# # =====================================================
# # 10. РАСПРЕДЕЛЕНИЕ КОФЕЕН
# # =====================================================
#
# st.divider()
#
# st.subheader("Распределение кофеен по кластерам")
#
# cluster_counts = (
#     pd.Series(labels)
#     .value_counts()
#     .sort_index()
# )
#
# count_df = pd.DataFrame({
#     "Кластер": [
#         f"Кластер {i + 1}"
#         for i in cluster_counts.index
#     ],
#     "Количество кофеен": cluster_counts.values,
# })
#
# col1, col2 = st.columns(2)
#
# with col1:
#
#     st.dataframe(
#         count_df,
#         hide_index=True,
#         width="stretch",
#     )
#
# with col2:
#
#     count_fig = px.bar(
#         count_df,
#         x="Кластер",
#         y="Количество кофеен",
#         color="Кластер",
#         text="Количество кофеен",
#         color_discrete_sequence=[
#             "#dda15e",
#             "#e76f51",
#             "#2a9d8f",
#             "#8d78b5",
#         ],
#     )
#
#     count_fig.update_layout(
#         template="plotly_dark",
#         showlegend=False,
#         paper_bgcolor="#17110e",
#         plot_bgcolor="#211914",
#     )
#
#     st.plotly_chart(
#         count_fig,
#         width="stretch",
#     )


# =====================================================
# 11. КАК РАБОТАЕТ K-MEANS
# =====================================================

st.divider()

st.subheader("📘 Принцип работы K-Means")

st.markdown("""
**K-Means** — алгоритм машинного обучения без учителя.

Его задача — самостоятельно разделить объекты
на заданное количество групп.

В нашем проекте:

1. Каждая кофейня представлена набором признаков.
2. Алгоритм выбирает четыре начальных центра.
3. Рассчитывает расстояние от кофеен до центров.
4. Назначает каждую кофейню ближайшему центру.
5. Перемещает центры в среднее положение объектов.
6. Повторяет процесс до стабилизации.

**Важно:** алгоритм не знает заранее, какая кофейня
хорошая, популярная или дорогая. Он ищет группы
похожих объектов по переданным ему признакам.
""")

st.caption(
    f"PCA отображает {explained_variance * 100:.1f}% "
    "дисперсии подготовленных данных в двух измерениях. "
    "График является упрощённым отображением многомерных данных."
)

st.divider()

st.caption(
    "Coffee Analytics | Учебная визуализация машинного обучения"
)


# =====================================================
# 12. АНИМАЦИЯ РЕГРЕССИИ
# =====================================================

st.divider()

st.title("📈 Как обучается регрессия")

st.markdown("""
Теперь посмотрим, как модель машинного обучения
учится прогнозировать рейтинг кофейни.

Используется GradientBoostingRegressor.
Модель постепенно добавляет новые деревья решений
и уточняет свои прогнозы.
""")

try:

    y_test, predictions_by_step, errors, regression_model = (
        prepare_regression()
    )

    st.subheader("Управление обучением")

    regression_step = st.slider(
        "Количество добавленных деревьев",
        min_value=1,
        max_value=len(predictions_by_step),
        value=1,
        key="regression_step",
    )

    # Получаем прогноз на выбранном шаге.
    predictions = predictions_by_step[regression_step - 1]
    current_error = errors[regression_step - 1]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Добавлено деревьев",
            regression_step,
        )

    with col2:
        st.metric(
            "Ошибка MAE",
            f"{current_error:.4f}",
        )

    with col3:
        st.metric(
            "Всего деревьев",
            regression_model.n_estimators,
        )

    st.divider()

    # График фактических и предсказанных рейтингов.
    regression_plot = pd.DataFrame({
        "Фактический рейтинг": y_test,
        "Прогноз модели": predictions,
    })

    fig_regression = px.scatter(
        regression_plot,
        x="Фактический рейтинг",
        y="Прогноз модели",
        title=f"Прогноз после {regression_step} деревьев",
    )

    min_value = min(
        regression_plot["Фактический рейтинг"].min(),
        regression_plot["Прогноз модели"].min(),
    )

    max_value = max(
        regression_plot["Фактический рейтинг"].max(),
        regression_plot["Прогноз модели"].max(),
    )

    fig_regression.add_trace(go.Scatter(
        x=[min_value, max_value],
        y=[min_value, max_value],
        mode="lines",
        name="Идеальный прогноз",
        line=dict(
            color="#dda15e",
            dash="dash",
        ),
    ))

    fig_regression.update_layout(
        template="plotly_dark",
        height=500,
        paper_bgcolor="#17110e",
        plot_bgcolor="#211914",
    )

    st.plotly_chart(
        fig_regression,
        width="stretch",
    )

    st.markdown("""
    **Как читать график?**

    - Одна точка — одна кофейня.
    - По горизонтали находится настоящий рейтинг.
    - По вертикали находится прогноз модели.
    - Чем ближе точка к пунктирной линии,
      тем точнее прогноз.
    """)

    st.divider()

    # Показываем изменение ошибки.
    st.subheader("Как меняется ошибка обучения")

    error_df = pd.DataFrame({
        "Количество деревьев": range(
            1,
            len(errors) + 1,
        ),
        "MAE": errors,
    })

    fig_error = px.line(
        error_df,
        x="Количество деревьев",
        y="MAE",
        title="Изменение ошибки MAE",
        markers=True,
    )

    fig_error.add_vline(
        x=regression_step,
        line_dash="dash",
        line_color="#dda15e",
        annotation_text="Текущий шаг",
    )

    fig_error.update_layout(
        template="plotly_dark",
        height=400,
        paper_bgcolor="#17110e",
        plot_bgcolor="#211914",
    )

    st.plotly_chart(
        fig_error,
        width="stretch",
    )

    st.info(f"""
    **Что происходит на шаге {regression_step}?**

    Модель использовала {regression_step} деревьев решений.

    Текущая средняя абсолютная ошибка MAE:
    **{current_error:.4f}**.

    MAE показывает, насколько в среднем прогноз
    отличается от фактического рейтинга.
    """)

    if regression_step == 1:
        st.warning(
            "Пока модель использовала только одно дерево. "
            "Попробуй увеличить количество деревьев."
        )

    elif regression_step == len(predictions_by_step):
        st.success(
            "Добавлены все 100 деревьев. "
            "Обучение завершено."
        )

except Exception as error:
    st.error(f"Ошибка регрессии: {error}")


# =====================================================
# 13. АНИМАЦИЯ КЛАССИФИКАЦИИ
# =====================================================

st.divider()

st.title("🎯 Как работает классификация")

st.markdown("""
Модель получает информацию о кофейнях
и пытается определить класс их популярности.

Возможны три результата:

- Низкая популярность.
- Средняя популярность.
- Высокая популярность.

Для демонстрации используется RandomForestClassifier.
""")

try:

    (
        y_test,
        predictions_by_step,
        accuracies,
        f1_scores,
        class_counts,
        low_limit,
        high_limit,
    ) = prepare_classification()

    st.subheader("Распределение классов")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Низкая популярность",
            int(class_counts.get("Низкая", 0)),
        )

    with col2:
        st.metric(
            "Средняя популярность",
            int(class_counts.get("Средняя", 0)),
        )

    with col3:
        st.metric(
            "Высокая популярность",
            int(class_counts.get("Высокая", 0)),
        )

    st.caption(
        f"Низкая: до {low_limit:.0f} отзывов. "
        f"Средняя: до {high_limit:.0f} отзывов. "
        f"Высокая: больше {high_limit:.0f} отзывов."
    )

    st.divider()

    st.subheader("Управление обучением")

    classification_step = st.slider(
        "Количество деревьев",
        min_value=1,
        max_value=len(predictions_by_step),
        value=1,
        key="classification_step",
    )

    predictions = predictions_by_step[
        classification_step - 1
    ]

    accuracy = accuracies[classification_step - 1]
    f1 = f1_scores[classification_step - 1]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Деревьев добавлено",
            classification_step,
        )

    with col2:
        st.metric(
            "Accuracy",
            f"{accuracy:.3f}",
        )

    with col3:
        st.metric(
            "F1-macro",
            f"{f1:.3f}",
        )

    st.divider()

    # Сравниваем правильные и предсказанные классы.
    comparison_df = pd.DataFrame({
        "Фактический класс": y_test,
        "Предсказанный класс": predictions,
    })

    comparison_table = pd.crosstab(
        comparison_df["Фактический класс"],
        comparison_df["Предсказанный класс"],
    )

    # Сохраняем одинаковый порядок классов.
    class_order = ["Низкая", "Средняя", "Высокая"]

    comparison_table = comparison_table.reindex(
        index=class_order,
        columns=class_order,
        fill_value=0,
    )

    st.subheader("Матрица ошибок")

    st.write(
        "Показывает, сколько кофеен модель "
        "определила правильно и сколько перепутала."
    )

    fig_matrix = px.imshow(
        comparison_table,
        text_auto=True,
        color_continuous_scale="YlOrBr",
        labels={
            "x": "Предсказанный класс",
            "y": "Фактический класс",
            "color": "Количество",
        },
        title="Матрица ошибок классификации",
    )

    fig_matrix.update_layout(
        template="plotly_dark",
        paper_bgcolor="#17110e",
        height=450,
    )

    st.plotly_chart(
        fig_matrix,
        width="stretch",
    )

    st.caption(
        "Главная диагональ показывает правильные прогнозы. "
        "Остальные ячейки — ошибки классификации."
    )

    st.divider()

    # Изменение качества модели.
    st.subheader("Изменение качества модели")

    quality_df = pd.DataFrame({
        "Количество деревьев": range(
            1,
            len(accuracies) + 1,
        ),
        "Accuracy": accuracies,
        "F1-macro": f1_scores,
    })

    fig_quality = go.Figure()

    fig_quality.add_trace(go.Scatter(
        x=quality_df["Количество деревьев"],
        y=quality_df["Accuracy"],
        mode="lines",
        name="Accuracy",
    ))

    fig_quality.add_trace(go.Scatter(
        x=quality_df["Количество деревьев"],
        y=quality_df["F1-macro"],
        mode="lines",
        name="F1-macro",
    ))

    fig_quality.add_vline(
        x=classification_step,
        line_dash="dash",
        line_color="#dda15e",
    )

    fig_quality.update_layout(
        title="Качество классификации по количеству деревьев",
        xaxis_title="Количество деревьев",
        yaxis_title="Оценка",
        yaxis_range=[0, 1],
        template="plotly_dark",
        paper_bgcolor="#17110e",
        plot_bgcolor="#211914",
        height=450,
    )

    st.plotly_chart(
        fig_quality,
        width="stretch",
    )

    st.info(f"""
    **Что происходит на шаге {classification_step}?**

    Random Forest использовал {classification_step} деревьев.

    Accuracy = {accuracy:.3f}.

    F1-macro = {f1:.3f}.

    Каждое дерево принимает собственное решение,
    а случайный лес объединяет результаты деревьев
    и выбирает итоговый класс.
    """)

    if classification_step == 1:

        st.warning(
            "Пока работает только одно дерево. "
            "Попробуй увеличить их количество."
        )

    elif classification_step == len(predictions_by_step):

        st.success(
            "Использованы все 200 деревьев. "
            "Демонстрация обучения завершена."
        )

except Exception as error:

    st.error(
        f"Ошибка классификации: {error}"
    )


