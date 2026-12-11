
import json
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# НАСТРОЙКИ СТРАНИЦЫ
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


# ============================================================
# ЗАГРУЗКА ФАЙЛОВ
# ============================================================

def load_csv(filename):
    """Безопасно загружает таблицу с результатами."""
    path = RESULTS_DIR / filename

    if not path.exists():
        st.warning(
            f"Файл {filename} не найден. "
            "Сначала запустите models.py."
        )
        return None

    try:
        return pd.read_csv(path)
    except Exception as error:
        st.error(f"Ошибка чтения {filename}: {error}")
        return None


def load_metadata():
    """Загружает технические сведения о моделях."""
    path = RESULTS_DIR / "model_metadata.json"

    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as error:
        st.warning(f"Не удалось прочитать метаданные: {error}")
        return {}


def show_image(filename, caption, expanded=False):
    """Показывает изображение, если оно существует."""
    path = RESULTS_DIR / filename

    if path.exists():
        with st.expander(caption, expanded=expanded):
            st.image(
                str(path),
                caption=caption,
                use_container_width=True
            )
        return True

    return False


def show_first_available_image(filenames, caption):
    """Показывает первый найденный файл из списка."""
    for filename in filenames:
        path = RESULTS_DIR / filename

        if path.exists():
            with st.expander(caption, expanded=True):
                st.image(
                    str(path),
                    caption=caption,
                    use_container_width=True
                )
            return True

    st.info(f"График «{caption}» пока не найден.")
    return False


# ============================================================
# ПОИСК СТОЛБЦОВ
# ============================================================

def find_column(data, names):
    """Ищет нужный столбец среди нескольких названий."""
    for name in names:
        if name in data.columns:
            return name

    return None


# ============================================================
# СРАВНЕНИЕ МОДЕЛЕЙ
# ============================================================

def show_comparison_chart(
    data,
    model_column,
    metric_column,
    title,
    better
):
    """Строит диаграмму сравнения моделей."""

    chart_data = data[
        [model_column, metric_column]
    ].copy()

    chart_data[metric_column] = pd.to_numeric(
        chart_data[metric_column],
        errors="coerce"
    )

    chart_data = chart_data.dropna()

    if chart_data.empty:
        return

    chart_data = chart_data.set_index(model_column)

    st.markdown(f"**{title}**")
    st.bar_chart(chart_data, y=metric_column)

    if better == "min":
        st.caption(
            "Для этой метрики меньшее значение означает меньшую ошибку."
        )
    else:
        st.caption(
            "Для этой метрики большее значение означает лучший результат."
        )


def show_best_model(
    data,
    metric_names,
    model_names,
    mode,
    metric_label,
    reason
):
    """
    Находит лучшую модель.

    mode='min' — минимальное значение.
    mode='max' — максимальное значение.
    """

    if data is None or data.empty:
        return None

    metric_column = find_column(data, metric_names)
    model_column = find_column(data, model_names)

    if metric_column is None or model_column is None:
        st.warning(
            "Не удалось найти столбцы с названием модели и метрикой."
        )
        st.caption(
            "Столбцы файла: " + ", ".join(map(str, data.columns))
        )
        return None

    values = pd.to_numeric(
        data[metric_column],
        errors="coerce"
    )

    valid = data.loc[values.notna()].copy()

    if valid.empty:
        st.warning("Нет числовых значений для выбора лучшей модели.")
        return None

    valid[metric_column] = pd.to_numeric(
        valid[metric_column],
        errors="coerce"
    )

    if mode == "min":
        best_index = valid[metric_column].idxmin()
    else:
        best_index = valid[metric_column].idxmax()

    best = valid.loc[best_index]

    model_name = str(best[model_column])
    metric_value = float(best[metric_column])

    st.markdown(
        """
        <div class="winner-label">
            🏆 ЛУЧШАЯ МОДЕЛЬ ПО КРОСС-ВАЛИДАЦИИ
        </div>
        """,
        unsafe_allow_html=True
    )

    left, right = st.columns([1.4, 1])

    with left:
        st.metric("Выбранная модель", model_name)

    with right:
        st.metric(metric_label, f"{metric_value:.4f}")

    st.success(f"**Обоснование выбора:** {reason}")

    with st.expander("Посмотреть метрику другой модели"):

        choices = valid[model_column].astype(str).tolist()

        selected_model = st.selectbox(
            "Выберите модель",
            choices,
            key=f"select_{metric_column}"
        )

        selected_row = valid[
            valid[model_column].astype(str) == selected_model
        ].iloc[0]

        st.metric(
            f"{metric_column} выбранной модели",
            f"{float(selected_row[metric_column]):.4f}"
        )

    return {
        "model": model_name,
        "metric": metric_value,
        "metric_column": metric_column,
        "model_column": model_column
    }


# ============================================================
# ОФОРМЛЕНИЕ СТРАНИЦЫ
# ============================================================

def show_evaluation_page():

    st.markdown(
        """
        <style>
        .main-title {
            font-size: 2rem;
            font-weight: 750;
            margin-bottom: 0.2rem;
        }

        .subtitle {
            color: #8b929e;
            font-size: 1rem;
            margin-bottom: 1.2rem;
        }

        .winner-label {
            display: inline-block;
            padding: 7px 12px;
            margin: 8px 0 12px 0;
            border-radius: 8px;
            background: rgba(32, 155, 105, 0.13);
            color: #22966b;
            font-size: 0.78rem;
            font-weight: 750;
            letter-spacing: 0.4px;
        }

        div[data-testid="stMetric"] {
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 12px;
            padding: 14px 16px;
            background: rgba(128, 128, 128, 0.045);
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-title">📊 Центр оценки моделей</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Кофейни Бишкека · Регрессия · Классификация · K-Means'
        '</div>',
        unsafe_allow_html=True
    )

    if not RESULTS_DIR.exists():
        st.error(
            "Папка results не найдена. "
            "Выполните в терминале: python models.py"
        )
        return

    metadata = load_metadata()

    # --------------------------------------------------------
    # ПРОВЕРКА ГОТОВНОСТИ РЕЗУЛЬТАТОВ
    # --------------------------------------------------------

    regression_exists = (
        RESULTS_DIR / "regression_model_comparison.csv"
    ).exists()

    classification_exists = (
        RESULTS_DIR / "classification_cv_results.csv"
    ).exists()

    cluster_exists = (
        RESULTS_DIR / "cluster_profiles.csv"
    ).exists()

    ready_count = sum([
        regression_exists,
        classification_exists,
        cluster_exists
    ])

    top1, top2, top3 = st.columns(3)

    with top1:
        st.metric("Готовые разделы", f"{ready_count}/3")

    with top2:
        st.metric("Папка результатов", "Найдена")

    with top3:
        st.metric(
            "Метаданные",
            "Есть" if metadata else "Не найдены"
        )

    st.progress(
        ready_count / 3,
        text="Готовность сохранённых результатов"
    )

    st.divider()

    # --------------------------------------------------------
    # ВКЛАДКИ
    # --------------------------------------------------------

    tab_reg, tab_class, tab_cluster, tab_settings, tab_conclusions = (
        st.tabs([
            "📈 Регрессия",
            "🎯 Классификация",
            "🧩 Кластеризация",
            "⚙️ Сведения о моделях",
            "📝 Выводы"
        ])
    )

    # ========================================================
    # РЕГРЕССИЯ
    # ========================================================

    with tab_reg:

        st.header("Регрессия")

        st.write(
            "Задача: предсказать числовое значение рейтинга кофейни. "
            "Основная метрика сравнения — MAE."
        )

        regression = load_csv(
            "regression_model_comparison.csv"
        )

        if regression is not None:

            st.subheader("Сравнение алгоритмов")

            st.dataframe(
                regression.round(4),
                use_container_width=True,
                hide_index=True
            )

            best_regression = show_best_model(
                regression,
                metric_names=[
                    "CV MAE",
                    "CV_MAE",
                    "MAE CV",
                    "cv_mae"
                ],
                model_names=[
                    "Модель",
                    "Model",
                    "model",
                    "Алгоритм"
                ],
                mode="min",
                metric_label="CV MAE · меньше лучше",
                reason=(
                    "у неё минимальная средняя абсолютная ошибка "
                    "на кросс-валидации. В среднем её прогноз "
                    "меньше отклоняется от реального рейтинга."
                )
            )

            if best_regression:
                show_comparison_chart(
                    regression,
                    best_regression["model_column"],
                    best_regression["metric_column"],
                    "Сравнение CV MAE",
                    "min"
                )

        st.subheader("График фактических и предсказанных значений")

        show_first_available_image(
            [
                "predicted_vs_actual.png",
                "regression_predictions.png"
            ],
            "Фактические и предсказанные значения рейтинга"
        )

        st.subheader("Важность признаков")

        show_first_available_image(
            [
                "feature_importance.png",
                "regression_feature_importance.png"
            ],
            "Feature Importance регрессии"
        )

        st.subheader("Кривая обучения")

        show_first_available_image(
            [
                "learning_curve_regression.png",
                "regression_learning_curve.png",
                "learning_curve.png"
            ],
            "Learning Curve регрессии"
        )

        with st.expander("Как понимать MAE?"):
            st.write(
                "MAE — средняя абсолютная ошибка. Например, "
                "MAE = 0.20 означает, что прогноз модели "
                "в среднем отличается от реального значения "
                "примерно на 0.20 единицы рейтинга."
            )

        with st.expander("Как понимать R²?"):
            st.write(
                "R² показывает, насколько хорошо модель объясняет "
                "изменение целевой переменной. Значение ближе к 1 "
                "указывает на более качественную модель. "
                "Отрицательное значение означает, что модель "
                "на тестовых данных уступает прогнозу средним значением."
            )

    # ========================================================
    # КЛАССИФИКАЦИЯ
    # ========================================================

    with tab_class:

        st.header("Классификация")

        st.write(
            "Задача: определить категорию популярности кофейни. "
            "Основная классификация включает три класса: "
            "низкая, средняя и высокая популярность."
        )

        classification = load_csv(
            "classification_cv_results.csv"
        )

        if classification is not None:

            st.subheader("Сравнение алгоритмов")

            st.dataframe(
                classification.round(4),
                use_container_width=True,
                hide_index=True
            )

            best_classification = show_best_model(
                classification,
                metric_names=[
                    "CV F1-macro",
                    "CV F1 Macro",
                    "F1-macro",
                    "cv_f1_macro"
                ],
                model_names=[
                    "Модель",
                    "Model",
                    "model",
                    "Алгоритм"
                ],
                mode="max",
                metric_label="CV F1-macro · больше лучше",
                reason=(
                    "у неё максимальное значение F1-macro "
                    "на кросс-валидации. Метрика учитывает "
                    "качество распознавания каждого класса."
                )
            )

            if best_classification:
                show_comparison_chart(
                    classification,
                    best_classification["model_column"],
                    best_classification["metric_column"],
                    "Сравнение CV F1-macro",
                    "max"
                )

        st.subheader("Графики классификации")

        show_image(
            "classification_models_comparison.png",
            "Сравнение моделей классификации"
        )

        show_image(
            "classification_confusion_matrix.png",
            "Матрица ошибок трёхклассовой классификации"
        )

        st.subheader("Важность признаков")

        show_first_available_image(
            [
                "classification_feature_importance.png",
                "feature_importance_classification.png"
            ],
            "Feature Importance классификации"
        )

        st.subheader("Кривая обучения")

        show_first_available_image(
            [
                "learning_curve_classification.png",
                "classification_learning_curve.png"
            ],
            "Learning Curve классификации"
        )

        # ----------------------------------------------------
        # ROC / AUC ДЛЯ БИНАРНОЙ МОДЕЛИ
        # ----------------------------------------------------

        st.divider()

        st.subheader("ROC-кривая бинарной классификации")

        st.write(
            "Дополнительная задача: разделение кофеен "
            "на две категории — «Топ» и «Не топ». "
            "Эта модель не заменяет основную трёхклассовую классификацию."
        )

        roc_path = RESULTS_DIR / "roc_curve.png"

        if roc_path.exists():

            st.image(
                str(roc_path),
                caption="ROC-кривая бинарной классификации",
                use_container_width=True
            )

            # Загружаем результаты бинарной классификации
            metrics_path = RESULTS_DIR / "binary_roc_metrics.json"
            roc_auc = None

            if metrics_path.exists():
                with open(metrics_path, "r", encoding="utf-8") as file:
                    roc_metrics = json.load(file)

                roc_auc = roc_metrics.get("roc_auc")

                if roc_auc is not None:
                    st.metric("ROC-AUC", f"{float(roc_auc):.4f}")

                st.write(
                    f"Положительный класс: {roc_metrics.get('positive_class', 'Топ')}"
                )

                st.write(
                    f"Отрицательный класс: {roc_metrics.get('negative_class', 'Не топ')}"
                )

                st.write(
                    f"Порог отзывов для класса «Топ»: "
                    f"{roc_metrics.get('top_threshold_reviews', '—')}"
                )
            else:
                st.warning(
                    "Файл binary_roc_metrics.json не найден. "
                    "Сначала запустите models.py."
                )

            st.caption(
                "ROC-кривая показывает соотношение "
                "доли истинно положительных и ложноположительных "
                "результатов при разных порогах классификации."
            )

        else:
            st.info(
                "Файл roc_curve.png не найден. "
                "Проверьте, что бинарная модель была обучена в models.py."
            )

        with st.expander("Как понимать F1-macro?"):
            st.write(
                "F1-macro рассчитывает F1 отдельно для каждого класса, "
                "а затем усредняет результаты. Значение ближе к 1 "
                "означает лучшее распознавание классов."
            )

        with st.expander("Как понимать ROC-AUC?"):
            st.write(
                "ROC-AUC оценивает способность бинарной модели "
                "разделять два класса. Значение 0.5 соответствует "
                "примерно случайному разделению, а значение ближе "
                "к 1 указывает на лучшее разделение."
            )

    # ========================================================
    # КЛАСТЕРИЗАЦИЯ
    # ========================================================

    with tab_cluster:

        st.header("Кластеризация K-Means")

        st.write(
            "Задача: автоматически разделить кофейни на группы "
            "по сходству их характеристик. Для оценки разделения "
            "используется Silhouette Score."
        )

        cluster_path = RESULTS_DIR / "cluster_profiles.csv"

        if cluster_path.exists():

            clusters = load_csv("cluster_profiles.csv")

            if clusters is not None:

                st.subheader("Профили кластеров")

                st.dataframe(
                    clusters.round(2),
                    use_container_width=True,
                    hide_index=True
                )

        else:
            st.info("Файл cluster_profiles.csv не найден.")

        cluster_info = metadata.get("clustering", {})

        selected_k = cluster_info.get("selected_k")

        silhouette = cluster_info.get("silhouette_score")

        if silhouette is None:
            silhouette = cluster_info.get("silhouette")

        metric_col1, metric_col2 = st.columns(2)

        with metric_col1:

            st.metric(
                "Выбранное число кластеров",
                selected_k if selected_k is not None else "Нет данных"
            )

        with metric_col2:

            if silhouette is not None:

                try:
                    silhouette_value = float(silhouette)

                    st.metric(
                        "Silhouette Score",
                        f"{silhouette_value:.4f}"
                    )

                except (TypeError, ValueError):

                    silhouette_value = None

                    st.metric(
                        "Silhouette Score",
                        "Некорректное значение"
                    )

            else:

                silhouette_value = None

                st.metric(
                    "Silhouette Score",
                    "Нет данных"
                )

        if silhouette_value is not None:

            if silhouette_value >= 0.5:

                quality = "Хорошее разделение кластеров."

            elif silhouette_value >= 0.25:

                quality = (
                    "Разделение слабое или умеренное: "
                    "группы различаются, но могут частично пересекаться."
                )

            else:

                quality = (
                    "Разделение слабое: некоторые объекты "
                    "могут быть близки к соседним кластерам."
                )

            st.info(
                f"**Почему выбрано K = {selected_k}?** "
                "Среди проверенных вариантов это значение показало "
                f"наибольший Silhouette Score. {quality}"
            )

            st.progress(
                max(0.0, min(1.0, silhouette_value)),
                text="Индикатор Silhouette Score (шкала 0–1)"
            )

        st.subheader("Графики кластеризации")

        cluster_images = [
            (
                "clustering_distribution.png",
                "Распределение кофеен по кластерам"
            ),
            (
                "kmeans_elbow.png",
                "Метод локтя"
            ),
            (
                "kmeans_silhouette.png",
                "Silhouette Score для разных K"
            ),
            (
                "kmeans_clusters_pca.png",
                "Кластеры на плоскости PCA"
            )
        ]

        for filename, caption in cluster_images:
            show_image(filename, caption)

        with st.expander("Что означает Silhouette Score?"):

            st.write(
                "Показатель находится в диапазоне от -1 до 1. "
                "Чем ближе он к 1, тем лучше объекты похожи "
                "на элементы своего кластера и отличаются "
                "от объектов других кластеров. Значение около 0 "
                "указывает на перекрытие групп."
            )

    # ========================================================
    # ТЕХНИЧЕСКАЯ ИНФОРМАЦИЯ
    # ========================================================

    with tab_settings:

        st.header("Техническая информация")

        st.write(
            "Здесь отображаются параметры и версии библиотек, "
            "которые models.py сохранил в model_metadata.json."
        )

        if metadata:

            st.json(metadata, expanded=True)

        else:

            st.warning(
                "Метаданные не найдены. Проверьте, создаёт ли "
                "models.py файл results/model_metadata.json."
            )

        st.divider()

        st.subheader("Сохранённые файлы")

        if RESULTS_DIR.exists():

            files = sorted(RESULTS_DIR.iterdir())

            file_data = []

            for file in files:

                if file.is_file():

                    file_data.append({
                        "Файл": file.name,
                        "Размер, КБ": round(
                            file.stat().st_size / 1024,
                            2
                        )
                    })

            if file_data:

                st.dataframe(
                    pd.DataFrame(file_data),
                    use_container_width=True,
                    hide_index=True
                )

        st.caption(
            "Страница оценки только читает готовые файлы из results. "
            "Повторное обучение моделей при открытии страницы не выполняется."
        )

    # ========================================================
    # ВЫВОДЫ И ОГРАНИЧЕНИЯ ИССЛЕДОВАНИЯ
    # ========================================================

    with tab_conclusions:

        st.header("Выводы исследования")

        st.write(
            "В проекте применены три основных подхода машинного обучения: "
            "регрессия, классификация и кластеризация."
        )

        st.subheader("1. Регрессия")

        st.write(
            "Регрессия используется для прогнозирования рейтинга кофейни "
            "на основе её характеристик, географического положения, "
            "категории и других доступных признаков."
        )

        st.write(
            "Для оценки используются MAE, MSE, RMSE и R². "
            "Меньшие значения ошибок и более высокий R² "
            "свидетельствуют о лучшем качестве прогноза."
        )

        st.subheader("2. Классификация")

        st.write(
            "Трёхклассовая классификация определяет уровень популярности "
            "кофейни: низкий, средний или высокий. "
            "Для сравнения моделей используется F1-macro."
        )

        st.write(
            "Дополнительно реализована бинарная задача "
            "«Топ / Не топ» для построения ROC-кривой и расчёта AUC."
        )

        st.subheader("3. Кластеризация")

        st.write(
            "K-Means группирует кофейни по сходству характеристик. "
            "Количество кластеров выбирается на основании "
            "Silhouette Score среди проверенных значений K."
        )

        st.divider()

        st.subheader("Ограничения исследования")

        limitations = [
            "Размер датасета ограничен, поэтому результаты могут "
            "не полностью отражать весь рынок кофеен Бишкека.",

            "Рейтинг не всегда полностью отражает реальное качество "
            "обслуживания и продукции заведения.",

            "Количество отзывов используется для формирования классов "
            "популярности, но само по себе не гарантирует качество кофейни.",

            "Результаты зависят от полноты и достоверности исходных данных.",

            "Кластеризация показывает сходство объектов по выбранным "
            "признакам, но не доказывает существование объективных групп.",

            "Результаты моделей на тестовой выборке могут отличаться "
            "от результатов на новых данных."
        ]

        for limitation in limitations:
            st.markdown(f"- {limitation}")

        st.divider()

        st.subheader("Общий вывод")

        st.write(
            "В результате исследования разработана система анализа "
            "кофеен с использованием методов машинного обучения. "
            "Она позволяет прогнозировать рейтинги, определять "
            "категории популярности, группировать похожие заведения "
            "и оценивать качество построенных моделей."
        )

        st.info(
            "Результаты являются исследовательскими и зависят "
            "от объёма, качества и состава исходного датасета."
        )

    # ========================================================
    # ПРИМЕЧАНИЕ
    # ========================================================

    st.divider()

    st.caption(
        "Примечание: итоговая оценка зависит от данных и выбранных метрик. "
        "Лучшая модель по кросс-валидации не обязательно будет "
        "идеальной на новых данных."
    )
