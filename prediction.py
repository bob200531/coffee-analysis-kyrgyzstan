
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.spatial import ConvexHull
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_curve,
    roc_auc_score
)
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans

from scipy.stats import ttest_ind


# ==========================================
# 1. ЗАГОЛОВОК
# ==========================================

st.title("☕ Прогноз популярности кофейни")

st.write(
    "Анализ кофеен Бишкека с использованием "
    "машинного обучения, статистики и кластеризации."
)


# ==========================================
# 2. ЗАГРУЗКА ДАННЫХ
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "final_dataset_readable.csv"



try:
    try:
        df = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(DATASET_PATH, encoding="cp1251")

    required_columns = [
        "Наименование",
        "Тип кофейни",
        "Район",
        "Описание",
        "Рейтинг",
        "Количество отзывов"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        st.error(
            "В датасете отсутствуют столбцы: "
            + ", ".join(missing_columns)
        )
        st.stop()

except FileNotFoundError:
    st.error(
        "Файл final_dataset_readable.csv не найден. "
        "Поместите его рядом с prediction.py."
    )
    st.stop()

except Exception as error:
    st.error(f"Ошибка загрузки данных: {error}")
    st.stop()


# ==========================================
# 3. ПОДГОТОВКА ДАННЫХ
# ==========================================

data = df.copy()

data["Рейтинг"] = pd.to_numeric(
    data["Рейтинг"], errors="coerce"
)

data["Количество отзывов"] = pd.to_numeric(
    data["Количество отзывов"], errors="coerce"
)

data = data.dropna(
    subset=[
        "Тип кофейни",
        "Район",
        "Описание",
        "Количество отзывов"
    ]
)

if len(data) < 10:
    st.error("Недостаточно данных для обучения модели.")
    st.stop()


# Создание целевой переменной

median_reviews = data["Количество отзывов"].median()

data["Популярность"] = np.where(
    data["Количество отзывов"] > median_reviews,
    "Высокая популярность",
    "Обычная популярность"
)


# Признаки модели

features = [
    "Тип кофейни",
    "Район",
    "Описание",
    "Рейтинг"
]

X = data[features]
y = data["Популярность"]

if y.nunique() < 2:
    st.error("Для обучения необходимы два класса популярности.")
    st.stop()


# ==========================================
# 4. ОБЩАЯ ИНФОРМАЦИЯ
# ==========================================

st.subheader("📊 Информация о датасете")

col1, col2, col3 = st.columns(3)

col1.metric("Количество кофеен", len(data))
col2.metric("Медиана отзывов", round(median_reviews))
col3.metric("Количество признаков", len(features))

st.info(
    f"Кофейня считается высокопопулярной, "
    f"если количество отзывов больше {median_reviews:.0f}."
)


# ==========================================
# 5. РАЗДЕЛЕНИЕ ДАННЫХ 80/20
# ==========================================

class_counts = y.value_counts()

stratify_data = y if class_counts.min() >= 2 else None

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=stratify_data
)

st.subheader("📚 Разделение данных")

col1, col2 = st.columns(2)

col1.metric("Обучающая выборка", len(X_train))
col2.metric("Тестовая выборка", len(X_test))

st.write(
    f"Обучение: {len(X_train)} записей. "
    f"Тестирование: {len(X_test)} записей."
)


# ==========================================
# 6. ОБРАБОТКА ПРИЗНАКОВ
# ==========================================

categorical_features = [
    "Тип кофейни",
    "Район",
    "Описание"
]

numeric_features = ["Рейтинг"]

categorical_transformer = Pipeline(steps=[
    (
        "imputer",
        SimpleImputer(
            strategy="constant",
            fill_value="Не указано"
        )
    ),
    (
        "encoder",
        OneHotEncoder(handle_unknown="ignore")
    )
])

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

preprocessor = ColumnTransformer(transformers=[
    ("cat", categorical_transformer, categorical_features),
    ("num", numeric_transformer, numeric_features)
])


# ==========================================
# 7. ОБУЧЕНИЕ RANDOM FOREST
# ==========================================

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        )
    )
])

try:
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

except Exception as error:
    st.error(f"Ошибка обучения модели: {error}")
    st.stop()


# ==========================================
# 8. ОЦЕНКА МОДЕЛИ
# ==========================================

st.divider()
st.subheader("🤖 Результаты машинного обучения")

st.metric(
    "Точность модели",
    f"{accuracy * 100:.2f}%"
)

report = classification_report(
    y_test,
    predictions,
    output_dict=True,
    zero_division=0
)

st.write("Отчёт классификации")

st.dataframe(
    pd.DataFrame(report).transpose(),
    use_container_width=True
)

with st.expander("Посмотреть прогнозы на тестовых данных"):

    results = X_test.copy()
    results["Фактический класс"] = y_test
    results["Прогноз модели"] = predictions

    st.dataframe(results, use_container_width=True)


# ==========================================
# 9. В1. WIFI И ДОСТАВКА VS РЕЙТИНГ
# ==========================================

st.divider()
st.subheader("📶 В1. Wi-Fi и доставка: влияние на рейтинг")

st.write(
    "Проверяем, различается ли средний рейтинг "
    "кофеен с Wi-Fi и доставкой и без них."
)


def find_column(possible_names):

    for column in df.columns:

        normalized = str(column).lower().replace(" ", "")

        for name in possible_names:

            if name.lower().replace(" ", "") in normalized:
                return column

    return None


def convert_to_boolean(series):

    true_values = [
        "да", "есть", "true", "1", "yes", "доступен"
    ]

    false_values = [
        "нет", "отсутствует", "false", "0", "no", "недоступен"
    ]

    def convert(value):

        if pd.isna(value):
            return np.nan

        value = str(value).strip().lower()

        if value in true_values:
            return 1

        if value in false_values:
            return 0

        return np.nan

    return series.apply(convert)


wifi_column = find_column([
    "wifi", "wi-fi", "вайфай", "wi fi"
])

delivery_column = find_column([
    "доставка", "delivery"
])


def analyze_service(column, service_name):

    if column is None:

        st.warning(
            f"Для анализа «{service_name}» нет столбца "
            "в датасете. Добавьте соответствующие данные."
        )

        return

    temp = df[[column, "Рейтинг"]].copy()

    temp["Рейтинг"] = pd.to_numeric(
        temp["Рейтинг"], errors="coerce"
    )

    temp["Наличие"] = convert_to_boolean(temp[column])

    temp = temp.dropna(
        subset=["Рейтинг", "Наличие"]
    )

    group_yes = temp.loc[
        temp["Наличие"] == 1, "Рейтинг"
    ]

    group_no = temp.loc[
        temp["Наличие"] == 0, "Рейтинг"
    ]

    if len(group_yes) < 2 or len(group_no) < 2:

        st.warning(
            f"Недостаточно данных для t-test: {service_name}."
        )

        return

    t_stat, p_value = ttest_ind(
        group_yes,
        group_no,
        equal_var=False,
        nan_policy="omit"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        f"Средний рейтинг: {service_name} есть",
        f"{group_yes.mean():.2f}"
    )

    col2.metric(
        f"Средний рейтинг: {service_name} нет",
        f"{group_no.mean():.2f}"
    )

    st.write(f"t-статистика: {t_stat:.4f}")
    st.write(f"p-value: {p_value:.4f}")

    if p_value < 0.05:

        st.success(
            "p < 0.05: обнаружено статистически "
            "значимое различие средних рейтингов."
        )

    else:

        st.info(
            "p ≥ 0.05: статистически значимое "
            "различие не обнаружено."
        )


analyze_service(wifi_column, "Wi-Fi")
analyze_service(delivery_column, "Доставка")


# ==========================================
# 10. В2. КЛАСТЕРИЗАЦИЯ K-MEANS
# ==========================================

st.divider()
st.subheader("🔬 В2. Кластеризация кофеен")

st.write(
    "K-Means группирует кофейни по рейтингу, "
    "количеству отзывов и географическому расположению."
)

cluster_features = [
    "Рейтинг",
    "Количество отзывов",
    "Широта",
    "Долгота"
]

missing_cluster_columns = [
    column for column in cluster_features
    if column not in df.columns
]

if missing_cluster_columns:

    st.warning(
        "Для кластеризации не хватает столбцов: "
        + ", ".join(missing_cluster_columns)
    )

else:

    cluster_data = df[cluster_features].copy()

    for column in cluster_features:
        cluster_data[column] = pd.to_numeric(
            cluster_data[column], errors="coerce"
        )

    valid_cluster_data = cluster_data.dropna()

    if len(valid_cluster_data) < 3:

        st.warning("Недостаточно данных для кластеризации.")

    else:

        scaler = StandardScaler()

        scaled_data = scaler.fit_transform(
            valid_cluster_data
        )

        kmeans = KMeans(
            n_clusters=3,
            random_state=42,
            n_init=10
        )

        cluster_labels = kmeans.fit_predict(scaled_data)

        cluster_result = valid_cluster_data.copy()

        cluster_result["Номер кластера"] = cluster_labels

        cluster_stats = (
            cluster_result
            .groupby("Номер кластера")
            .agg(
                Количество=("Рейтинг", "count"),
                Средний_рейтинг=("Рейтинг", "mean"),
                Средние_отзывы=("Количество отзывов", "mean")
            )
            .reset_index()
        )

        # Названия кластеров определяем
        # по среднему количеству отзывов.

        ordered_clusters = cluster_stats.sort_values(
            "Средние_отзывы"
        )["Номер кластера"].tolist()

        cluster_names = {}

        names = [
            "Низкая активность",
            "Средняя активность",
            "Высокая активность"
        ]

        for number, name in zip(ordered_clusters, names):
            cluster_names[number] = name

        cluster_result["Название кластера"] = (
            cluster_result["Номер кластера"]
            .map(cluster_names)
        )

        cluster_stats["Название"] = (
            cluster_stats["Номер кластера"]
            .map(cluster_names)
        )

        st.metric(
            "Количество найденных кластеров",
            len(cluster_stats)
        )

        st.write("Характеристики кластеров")

        st.dataframe(
            cluster_stats[
                [
                    "Название",
                    "Количество",
                    "Средний_рейтинг",
                    "Средние_отзывы"
                ]
            ].round(2),
            use_container_width=True
        )

        st.write("Расположение кластеров на карте")

        cluster_figure = px.scatter_map(
            cluster_result.reset_index(),
            lat="Широта",
            lon="Долгота",
            color="Название кластера",
            hover_data=[
                "Рейтинг",
                "Количество отзывов"
            ],
            zoom=11,
            height=550
        )

        st.plotly_chart(
            cluster_figure,
            use_container_width=True
        )


# ==========================================
# 11. В3. СЕТЕВЫЕ И НЕЗАВИСИМЫЕ КОФЕЙНИ
# ==========================================

st.divider()
st.subheader("🏪 В3. Сетевые и независимые кофейни")

comparison = (
    data.groupby("Тип кофейни")
    .agg(
        Количество=("Наименование", "count"),
        Средний_рейтинг=("Рейтинг", "mean"),
        Средние_отзывы=("Количество отзывов", "mean")
    )
    .reset_index()
)

st.write("Сравнение сетевых и независимых кофеен")

st.dataframe(
    comparison.round(2),
    use_container_width=True
)

# Группированная диаграмма.
# У рейтинга и отзывов разные масштабы,
# поэтому используем две вертикальные оси.

fig = go.Figure()

fig.add_trace(
    go.Bar(
        name="Средний рейтинг",
        x=comparison["Тип кофейни"],
        y=comparison["Средний_рейтинг"],
        yaxis="y"
    )
)

fig.add_trace(
    go.Bar(
        name="Среднее количество отзывов",
        x=comparison["Тип кофейни"],
        y=comparison["Средние_отзывы"],
        yaxis="y2"
    )
)

fig.update_layout(
    title="Сравнение сетевых и независимых кофеен",
    barmode="group",
    yaxis=dict(title="Средний рейтинг"),
    yaxis2=dict(
        title="Среднее количество отзывов",
        overlaying="y",
        side="right"
    ),
    height=500
)

st.plotly_chart(fig, use_container_width=True)


# Проверка конкретных брендов

st.write("Проверка указанных сетевых брендов")

requested_brands = [
    "Coffee Boom",
    "Barista",
    "Dj. Coffee"
]

brand_results = []

for brand in requested_brands:

    mask = data["Наименование"].astype(str).str.contains(
        brand,
        case=False,
        regex=False,
        na=False
    )

    brand_data = data[mask]

    if len(brand_data) > 0:

        brand_results.append({
            "Бренд": brand,
            "Количество": len(brand_data),
            "Средний рейтинг": brand_data["Рейтинг"].mean(),
            "Средние отзывы": brand_data["Количество отзывов"].mean()
        })

    else:

        brand_results.append({
            "Бренд": brand,
            "Количество": 0,
            "Средний рейтинг": np.nan,
            "Средние отзывы": np.nan
        })

st.dataframe(
    pd.DataFrame(brand_results).round(2),
    use_container_width=True
)

st.info(
    "Ценовой категории в текущем датасете нет. "
    "Поэтому сравнение по цене пока невозможно."
)


# ==========================================
# 12. В4. ROC-КРИВАЯ И AUC
# ==========================================

st.divider()
st.subheader("📈 В4. ROC-кривая и AUC")

st.write(
    "ROC-кривая показывает, насколько хорошо модель "
    "отличает высокопопулярные кофейни от обычных."
)

try:

    classes = model.named_steps["classifier"].classes_

    high_class_index = list(classes).index(
        "Высокая популярность"
    )

    probabilities = model.predict_proba(X_test)[
        :, high_class_index
    ]

    y_test_binary = (
        y_test == "Высокая популярность"
    ).astype(int)

    if y_test_binary.nunique() < 2:

        st.warning(
            "В тестовой выборке недостаточно двух классов "
            "для построения ROC-кривой."
        )

    else:

        fpr, tpr, thresholds = roc_curve(
            y_test_binary,
            probabilities
        )

        auc_value = roc_auc_score(
            y_test_binary,
            probabilities
        )

        st.metric(
            "AUC",
            f"{auc_value:.3f}"
        )

        roc_figure = go.Figure()

        roc_figure.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"ROC-кривая (AUC = {auc_value:.3f})"
            )
        )

        roc_figure.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Случайная модель",
                line=dict(dash="dash")
            )
        )

        roc_figure.update_layout(
            title="ROC-кривая",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=450
        )

        st.plotly_chart(
            roc_figure,
            use_container_width=True
        )

        st.write("Интерпретация AUC")

        if auc_value >= 0.9:

            st.success(
                "Отличное разделение классов."
            )

        elif auc_value >= 0.8:

            st.success(
                "Хорошее разделение классов. "
                "Например, AUC = 0.85 означает, что "
                "модель примерно в 85% случайных пар "
                "поставит объекту высокого класса "
                "более высокий балл, чем объекту обычного класса."
            )

        elif auc_value >= 0.7:

            st.info("Удовлетворительное разделение классов.")

        else:

            st.warning(
                "Качество разделения классов невысокое. "
                "Модель нуждается в улучшении."
            )

except Exception as error:

    st.warning(
        f"Не удалось построить ROC-кривую: {error}"
    )


# ==========================================
# 13. В5. РЕКОМЕНДАЦИЯ ДЛЯ НОВОЙ КОФЕЙНИ
# ==========================================

st.divider()
st.subheader("💡 В5. Рекомендация для новой кофейни")

st.write(
    "Укажите характеристики будущей кофейни. "
    "Модель сравнит районы и выберет тот, "
    "где вероятность высокой популярности будет максимальной."
)

with st.form("recommendation_form"):

    new_type = st.selectbox(
        "Тип кофейни",
        sorted(data["Тип кофейни"].astype(str).unique())
    )

    new_description = st.selectbox(
        "Описание",
        sorted(data["Описание"].astype(str).unique())
    )

    new_rating = st.slider(
        "Предполагаемый рейтинг",
        0.0,
        5.0,
        4.5,
        0.1
    )

    recommend_button = st.form_submit_button(
        "Подобрать район"
    )


if recommend_button:

    districts = sorted(data["Район"].dropna().unique())

    candidates = pd.DataFrame([
        {
            "Тип кофейни": new_type,
            "Район": district,
            "Описание": new_description,
            "Рейтинг": new_rating
        }
        for district in districts
    ])

    try:

        candidate_probabilities = model.predict_proba(
            candidates
        )

        high_index = list(
            model.named_steps["classifier"].classes_
        ).index("Высокая популярность")

        candidates["Вероятность высокой популярности"] = (
            candidate_probabilities[:, high_index]
        )

        best_candidate = candidates.sort_values(
            "Вероятность высокой популярности",
            ascending=False
        ).iloc[0]

        best_district = best_candidate["Район"]

        district_data = data[
            data["Район"] == best_district
        ]

        st.success(
            f"Рекомендуемый район: {best_district}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Вероятность высокой популярности",
            f"{best_candidate['Вероятность высокой популярности'] * 100:.1f}%"
        )

        col2.metric(
            "Количество кофеен в районе",
            len(district_data)
        )

        col3.metric(
            "Средний рейтинг района",
            f"{district_data['Рейтинг'].mean():.2f}"
        )

        st.write(
            "Среднее количество отзывов в районе:",
            round(
                district_data["Количество отзывов"].mean(),
                1
            )
        )

        if "Часы работы" in district_data.columns:

            hours = district_data["Часы работы"].dropna()

            if len(hours) > 0:

                common_hours = hours.mode()

                if len(common_hours) > 0:

                    st.write(
                        "**Наиболее часто встречающиеся часы работы:**"
                    )

                    st.write(common_hours.iloc[0])

        st.write("Сравнение вероятности по районам")

        st.dataframe(
            candidates[
                [
                    "Район",
                    "Вероятность высокой популярности"
                ]
            ].assign(
                **{
                    "Вероятность, %":
                    candidates[
                        "Вероятность высокой популярности"
                    ] * 100
                }
            )[
                ["Район", "Вероятность, %"]
            ].round(2).sort_values(
                "Вероятность, %",
                ascending=False
            ),
            use_container_width=True
        )

        st.bar_chart(
            candidates.set_index("Район")[
                "Вероятность высокой популярности"
            ]
        )
        # ==========================================
        # КАРТА РЕКОМЕНДУЕМОГО РАЙОНА
        # ==========================================

        st.divider()
        st.subheader("🗺️ Карта рекомендованного района")

        map_data = data[
            data["Район"] == best_district
            ].copy()

        map_data["Широта"] = pd.to_numeric(
            map_data["Широта"], errors="coerce"
        )

        map_data["Долгота"] = pd.to_numeric(
            map_data["Долгота"], errors="coerce"
        )

        map_data = map_data.dropna(
            subset=["Широта", "Долгота"]
        ).drop_duplicates(
            subset=["Широта", "Долгота"]
        )

        if len(map_data) >= 3:

            coordinates = map_data[
                ["Широта", "Долгота"]
            ].values

            hull = ConvexHull(coordinates)

            boundary = coordinates[hull.vertices]
            boundary = list(boundary)
            boundary.append(boundary[0])

            fig = go.Figure()

            fig.add_trace(
                go.Scattermap(
                    lat=[point[0] for point in boundary],
                    lon=[point[1] for point in boundary],
                    mode="lines",
                    fill="toself",
                    fillcolor="rgba(255, 80, 80, 0.20)",
                    line=dict(color="red", width=3),
                    name="Примерный контур района"
                )
            )

            fig.add_trace(
                go.Scattermap(
                    lat=map_data["Широта"],
                    lon=map_data["Долгота"],
                    mode="markers",
                    marker=dict(size=10, color="blue"),
                    text=map_data["Наименование"],
                    hovertemplate="%{text}<extra></extra>",
                    name="Существующие кофейни"
                )
            )

            fig.update_layout(
                map=dict(
                    style="open-street-map",
                    center=dict(
                        lat=map_data["Широта"].mean(),
                        lon=map_data["Долгота"].mean()
                    ),
                    zoom=12
                ),
                height=550,
                margin=dict(l=0, r=0, t=30, b=0),
                title=f"Расположение кофеен: {best_district}"
            )

            st.plotly_chart(fig, width="stretch")

        else:
            st.warning(
                "Недостаточно координат для построения контура района."
            )

        st.warning(
            "В датасете нет сведений о ценовой категории, "
            "Wi-Fi и доставке. Поэтому рекомендация "
            "не учитывает эти параметры. Часы работы "
            "показываются по существующим кофейням района."
        )

    except Exception as error:

        st.error(
            f"Ошибка формирования рекомендации: {error}"
        )


# ==========================================
# 14. ПАНЕЛЬ ВЫБОРА МЕСТА ДЛЯ БИЗНЕСА
# ==========================================

st.divider()
st.subheader("📍 Где лучше открыть новую кофейню?")

st.write(
    "Выберите характеристики будущего заведения. "
    "Модель оценит вероятность высокой популярности "
    "в каждом районе и покажет существующую конкуренцию."
)

with st.form("business_location_form"):

    col1, col2 = st.columns(2)

    with col1:
        business_type = st.selectbox(
            "Тип кофейни",
            sorted(data["Тип кофейни"].dropna().astype(str).unique()),
            key="business_type"
        )

        business_description = st.selectbox(
            "Описание кофейни",
            sorted(data["Описание"].dropna().astype(str).unique()),
            key="business_description"
        )

    with col2:
        business_rating = st.slider(
            "Предполагаемый рейтинг",
            min_value=0.0,
            max_value=5.0,
            value=4.5,
            step=0.1,
            key="business_rating"
        )

    calculate_location = st.form_submit_button(
        "🔎 Найти лучший район",
        use_container_width=True
    )


if calculate_location:

    districts = sorted(data["Район"].dropna().unique())

    # Создаём варианты новой кофейни для каждого района
    location_candidates = pd.DataFrame([
        {
            "Тип кофейни": business_type,
            "Район": district,
            "Описание": business_description,
            "Рейтинг": business_rating
        }
        for district in districts
    ])

    try:

        # Получаем вероятность высокой популярности
        probabilities = model.predict_proba(location_candidates)

        high_index = list(
            model.named_steps["classifier"].classes_
        ).index("Высокая популярность")

        location_candidates["Вероятность, %"] = (
            probabilities[:, high_index] * 100
        )

        # Собираем статистику по существующим кофейням

        # ==========================================
        # ДОПОЛНИТЕЛЬНАЯ СТАТИСТИКА ПО РАЙОНАМ
        # ==========================================

        stats_data = data.copy()

        st.write("Столбцы датасета:")
        st.write(df.columns.tolist())

        # 1. Определяем популярные кофейни
        stats_data["_high_popularity"] = (
                stats_data["Количество отзывов"] > median_reviews
        ).astype(int)

        # 2. Определяем наличие Instagram

        # 2. Определяем наличие Instagram

        instagram_column = find_column([
            "instagram",
            "инстаграм",
            "insta"
        ])

        if instagram_column is not None:

            instagram_values = (
                stats_data[instagram_column]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
            )

            # Сначала все значения считаем неизвестными
            stats_data["_has_instagram"] = np.nan

            # Распознаём наличие Instagram
            has_instagram = (
                    instagram_values.isin([
                        "да", "есть", "true", "1", "yes",
                        "имеется", "instagram"
                    ])
                    |
                    instagram_values.str.contains(
                        r"instagram\.com|instagr\.am|^@",
                        regex=True,
                        na=False
                    )
            )

            stats_data.loc[has_instagram, "_has_instagram"] = 1

            # Распознаём отсутствие Instagram
            no_instagram = instagram_values.isin([
                "нет", "отсутствует", "false", "0", "no", ""
            ])

            stats_data.loc[no_instagram, "_has_instagram"] = 0

            st.write(f"Столбец Instagram: {instagram_column}")

        else:

            stats_data["_has_instagram"] = np.nan

            st.warning(
                "Столбец Instagram не найден. "
                "Остальные графики и карта будут доступны."
            )

        # 3. Собираем статистику по каждому району
        district_statistics = (
            stats_data.groupby("Район")
            .agg(
                Количество_кофеен=("Наименование", "count"),
                Средний_рейтинг=("Рейтинг", "mean"),
                Среднее_количество_отзывов=("Количество отзывов", "mean"),
                Доля_популярных=("_high_popularity", "mean"),
                Доля_Instagram=("_has_instagram", "mean")
            )
            .reset_index()
        )

        # 4. Переименовываем столбцы
        district_statistics = district_statistics.rename(columns={
            "Количество_кофеен": "Количество кофеен",
            "Средний_рейтинг": "Средний рейтинг",
            "Среднее_количество_отзывов": "Среднее количество отзывов",
            "Доля_популярных": "Доля популярных кофеен",
            "Доля_Instagram": "Доля кофеен с Instagram"
        })

        # 5. Переводим доли в проценты
        district_statistics["Доля популярных кофеен"] *= 100
        district_statistics["Доля кофеен с Instagram"] *= 100

        # Возвращаем названия столбцов с пробелами
        district_statistics = district_statistics.rename(columns={
            "Количество_кофеен": "Количество кофеен",
            "Средний_рейтинг": "Средний рейтинг",
            "Среднее_количество_отзывов": "Среднее количество отзывов"
        })
        # Объединяем прогноз модели и статистику районов
        location_results = location_candidates.merge(
            district_statistics,
            on="Район",
            how="left"
        )




        # ==========================================
        # ИТОГОВАЯ ОЦЕНКА ПЕРСПЕКТИВНОСТИ
        # ==========================================

        # 1. Оценка популярности
        max_popularity = location_results["Доля популярных кофеен"].max()

        if max_popularity > 0:
            location_results["Оценка популярности"] = (
                location_results["Доля популярных кофеен"]
                / max_popularity * 100
            )
        else:
            location_results["Оценка популярности"] = 50


        # 2. Оценка рейтинга
        min_rating = location_results["Средний рейтинг"].min()
        max_rating = location_results["Средний рейтинг"].max()

        if max_rating > min_rating:
            location_results["Оценка рейтинга"] = (
                (location_results["Средний рейтинг"] - min_rating)
                / (max_rating - min_rating) * 100
            )
        else:
            location_results["Оценка рейтинга"] = 50


        # 3. Оценка конкуренции
        # Меньше кофеен — выше оценка

        min_competition = location_results["Количество кофеен"].min()
        max_competition = location_results["Количество кофеен"].max()

        if max_competition > min_competition:
            location_results["Оценка конкуренции"] = (
                (max_competition - location_results["Количество кофеен"])
                / (max_competition - min_competition) * 100
            )
        else:
            location_results["Оценка конкуренции"] = 50


        # 4. Общая оценка
        location_results["Общая оценка, %"] = (
            location_results["Оценка популярности"] * 0.4
            + location_results["Оценка рейтинга"] * 0.3
            + location_results["Оценка конкуренции"] * 0.3
        )


        # 5. Определяем потенциал района
        def determine_potential(score):

            if score >= 70:
                return "Высокий потенциал"

            elif score >= 40:
                return "Средний потенциал"

            else:
                return "Низкий потенциал"


        location_results["Потенциал района"] = (
            location_results["Общая оценка, %"]
            .apply(determine_potential)
        )

        # location_results = location_results.sort_values(
        #     "Вероятность, %",
        #     ascending=False
        # ).reset_index(drop=True)

        location_results = location_results.sort_values(
            "Общая оценка, %",
            ascending=False
        ).reset_index(drop=True)

        best_location = location_results.iloc[0]
        best_district = best_location["Район"]

        st.subheader("🏆 Итоговая оценка перспективности района")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Общая оценка",
            f"{best_location['Общая оценка, %']:.1f}%"
        )

        col2.metric(
            "Потенциал района",
            best_location["Потенциал района"]
        )

        col3.metric(
            "Вероятность популярности",
            f"{best_location['Вероятность, %']:.1f}%"
        )

        st.success(
            f"🏆 Наиболее перспективный район: {best_district}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Вероятность высокой популярности",
            f"{best_location['Вероятность, %']:.1f}%"
        )

        col2.metric(
            "Количество конкурентов",
            int(best_location["Количество кофеен"])
        )

        col3.metric(
            "Средний рейтинг района",
            f"{best_location['Средний рейтинг']:.2f}"
        )

        st.write(
            "Среднее количество отзывов в районе:",
            round(
                best_location["Среднее количество отзывов"],
                1
            )
        )

        st.subheader("📊 Сравнение районов")

        st.subheader("🏆 Итоговая оценка перспективности района")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Общая оценка",
            f"{best_location['Общая оценка, %']:.1f}%"
        )

        col2.metric(
            "Потенциал района",
            best_location["Потенциал района"]
        )

        col3.metric(
            "Вероятность популярности",
            f"{best_location['Вероятность, %']:.1f}%"
        )

        # 1. Вероятность высокой популярности по прогнозу модели
        st.subheader("🤖 Прогноз популярности по районам")

        st.bar_chart(
            location_results.set_index("Район")["Вероятность, %"]
        )

        # 2. Количество существующих кофеен
        st.subheader("🏪 Конкуренция по районам")

        st.bar_chart(
            location_results.set_index("Район")["Количество кофеен"]
        )

        # 3. Доля популярных кофеен
        st.subheader("⭐ Популярность существующих кофеен")

        st.bar_chart(
            location_results.set_index("Район")["Доля популярных кофеен"]
        )

        # 4. Присутствие кофеен в Instagram
        st.subheader("📱 Присутствие кофеен в Instagram")

        instagram_chart_data = location_results[
            ["Район", "Доля кофеен с Instagram"]
        ].dropna()

        if not instagram_chart_data.empty:

            st.bar_chart(
                instagram_chart_data.set_index("Район")
                ["Доля кофеен с Instagram"]
            )

        else:

            st.warning(
                "Недостаточно данных о наличии Instagram "
                "для построения графика."
            )

        # Карта существующих кофеен в рекомендованном районе
        st.subheader("🗺️ Карта рекомендованного района")

        coordinate_columns = ["Широта", "Долгота"]

        if all(column in df.columns for column in coordinate_columns):

            map_data = df[
                df["Район"] == best_district
            ].copy()

            map_data["Широта"] = pd.to_numeric(
                map_data["Широта"], errors="coerce"
            )

            map_data["Долгота"] = pd.to_numeric(
                map_data["Долгота"], errors="coerce"
            )

            map_data = map_data.dropna(
                subset=["Широта", "Долгота"]
            )

            if not map_data.empty:

                map_figure = px.scatter_map(
                    map_data,
                    lat="Широта",
                    lon="Долгота",
                    hover_name="Наименование",
                    hover_data=[
                        "Рейтинг",
                        "Количество отзывов"
                    ],
                    zoom=13,
                    height=500,
                    title=f"Существующие кофейни: {best_district}"
                )

                st.plotly_chart(
                    map_figure,
                    use_container_width=True
                )

            else:
                st.warning(
                    "Для выбранного района нет координат кофеен."
                )

        else:
            st.warning(
                "В датасете отсутствуют координаты "
                "для отображения карты."
            )

        st.info(
            "Важно: вероятность рассчитывается моделью Random Forest. "
            "Количество кофеен показывает существующую конкуренцию, "
            "но не входит в расчёт вероятности. "
            "Модель не прогнозирует прибыль или окупаемость бизнеса."
        )

    except Exception as error:

        st.error(
            f"Ошибка при выборе района: {error}"
        )

# ==========================================
# 15. ВАЖНОСТЬ ПРИЗНАКОВ
# ==========================================


st.divider()
st.subheader("🔍 Важность признаков")

try:

    importance_result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        scoring="accuracy"
    )

    importance_df = pd.DataFrame({
        "Признак": features,
        "Важность": importance_result.importances_mean
    }).sort_values(
        by="Важность",
        ascending=False
    )

    st.bar_chart(
        importance_df.set_index("Признак")
    )

    st.dataframe(
        importance_df.round(4),
        use_container_width=True
    )

except Exception as error:

    st.warning(
        f"Не удалось рассчитать важность признаков: {error}"
    )


# ==========================================
# 16. ПРЕДУПРЕЖДЕНИЕ
# ==========================================

st.divider()

st.info(
    """
    **Важно!**

    Модель определяет популярность на основе количества отзывов
    в имеющемся датасете.

    Это не прогноз финансовой успешности кофейни:
    в датасете нет информации о прибыли, выручке и расходах.

    Результат является оценкой модели, а не гарантией будущего успеха.
    """
)
