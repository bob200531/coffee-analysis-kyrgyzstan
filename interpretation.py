# -*- coding: utf-8 -*-
"""Страница интерпретации результатов моделей кофейни Кыргызстана."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    ConfusionMatrixDisplay, classification_report,
)
from sklearn.inspection import permutation_importance

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "final_dataset_readable.csv"
RESULTS_DIR = BASE_DIR / "results"
RANDOM_STATE = 42
TEST_SIZE = 0.20

NUMERIC_FEATURES = ["Широта", "Долгота"]
CATEGORICAL_FEATURES = [
    "Описание", "Рубрики", "Район", "Тип кофейни", "Есть Instagram"
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REGRESSION_NUMERIC_FEATURES = NUMERIC_FEATURES + ["Количество отзывов"]
REGRESSION_FEATURES = REGRESSION_NUMERIC_FEATURES + CATEGORICAL_FEATURES


@st.cache_data
def load_data():
    """Загружает и подготавливает данные так же, как models.py."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Не найден {DATASET_PATH.name}. Помести его рядом с interpretation.py."
        )
    try:
        df = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(DATASET_PATH, encoding="cp1251")

    for column in ["Рейтинг", "Количество отзывов", "Широта", "Долгота"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["Есть Instagram"] = df["Instagram"].apply(
        lambda value: "Да" if pd.notna(value) and str(value).strip() else "Нет"
    )

    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].apply(
            lambda value: value.strip() if isinstance(value, str) else value
        )
        df[column] = df[column].replace("", np.nan)
    return df


@st.cache_resource
def load_model(filename):
    path = RESULTS_DIR / filename
    if not path.exists():
        return None
    return joblib.load(path)


def get_feature_importance(model, feature_columns, X=None, y=None, scoring=None):
    """Получает встроенную или permutation importance исходных признаков."""
    if not hasattr(model, "named_steps"):
        return None
    preprocessing = model.named_steps.get("preprocessing")
    algorithm = model.named_steps.get("model")
    if preprocessing is None or algorithm is None:
        return None
    try:
        names = preprocessing.get_feature_names_out()
    except Exception:
        return None

    if hasattr(algorithm, "feature_importances_"):
        values = algorithm.feature_importances_
    elif hasattr(algorithm, "coef_"):
        coefficients = np.asarray(algorithm.coef_)
        values = np.mean(np.abs(coefficients), axis=0) if coefficients.ndim == 2 else np.abs(coefficients)
    else:
        # Например, KNN не имеет feature_importances_ и coef_.
        # Для него используем permutation importance на тестовой выборке.
        if X is None or y is None or scoring is None:
            return None
        try:
            permutation = permutation_importance(
                model, X, y, scoring=scoring, n_repeats=5,
                random_state=42, n_jobs=-1
            )
            result = pd.DataFrame({
                "Признак": feature_columns,
                "Важность": permutation.importances_mean,
            })
            return result.sort_values("Важность", ascending=False)
        except Exception:
            return None

    if len(names) != len(values):
        return None

    importance = {}
    for name, value in zip(names, values):
        name = str(name)
        if name.startswith("numeric__"):
            original_name = name.replace("numeric__", "", 1)
        elif name.startswith("categorical__"):
            encoded_name = name.replace("categorical__", "", 1)
            original_name = next(
                (column for column in CATEGORICAL_FEATURES if encoded_name.startswith(column + "_") or encoded_name == column),
                encoded_name,
            )
        else:
            original_name = name
        importance[original_name] = importance.get(original_name, 0.0) + float(abs(value))

    result = pd.DataFrame([
        {"Признак": name, "Важность": value}
        for name, value in importance.items()
    ])
    return result.sort_values("Важность", ascending=False)


def show_importance(model, feature_columns, title, X=None, y=None, scoring=None):
    st.markdown(f"#### {title}")
    importance_df = get_feature_importance(
        model, feature_columns, X=X, y=y, scoring=scoring
    )
    if importance_df is None or importance_df.empty:
        st.info("Для этого алгоритма нельзя напрямую получить важность признаков. Например, KNN не предоставляет такие коэффициенты.")
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_df = importance_df.sort_values("Важность", ascending=True)
    ax.barh(plot_df["Признак"], plot_df["Важность"])
    ax.set_xlabel("Важность / абсолютный коэффициент")
    ax.set_title(title)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Важность признаков не доказывает причинно-следственную связь.")


def show_regression(df):
    st.subheader("Регрессия: прогноз рейтинга")
    model = load_model("best_regression_model.joblib")
    if model is None:
        st.warning("Модель регрессии не найдена. Сначала запусти models.py.")
        return

    regression_df = df[df["Рейтинг"].notna() & (df["Рейтинг"] > 0)].copy()
    X = regression_df[REGRESSION_FEATURES]
    y = regression_df["Рейтинг"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", f"{mae:.3f}")
    c2.metric("MSE", f"{mse:.3f}")
    c3.metric("RMSE", f"{rmse:.3f}")
    c4.metric("R²", f"{r2:.3f}")

    st.markdown("#### Фактические и предсказанные значения")
    result_df = pd.DataFrame({
        "Фактический рейтинг": y_test.values,
        "Предсказанный рейтинг": predictions,
    })
    st.dataframe(result_df.head(20), use_container_width=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_test, predictions, alpha=0.7)
    min_value = min(y_test.min(), predictions.min())
    max_value = max(y_test.max(), predictions.max())
    ax.plot([min_value, max_value], [min_value, max_value], "--")
    ax.set_xlabel("Фактический рейтинг")
    ax.set_ylabel("Предсказанный рейтинг")
    ax.set_title("Фактический и предсказанный рейтинг")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    show_importance(
        model, REGRESSION_FEATURES, "Важность признаков регрессии",
        X=X_test, y=y_test, scoring="neg_mean_absolute_error"
    )


def prepare_classification_data(df):
    classification_df = df[
        df["Количество отзывов"].notna() & (df["Количество отзывов"] >= 0)
    ].copy()
    review_counts = classification_df["Количество отзывов"]
    low_limit, high_limit = review_counts.quantile([1 / 3, 2 / 3])
    classification_df["popularity_class"] = np.select(
        [review_counts <= low_limit, review_counts <= high_limit],
        ["Низкая", "Средняя"],
        default="Высокая",
    )
    X = classification_df[FEATURES].copy()
    y = classification_df["popularity_class"].copy()
    return X, y, low_limit, high_limit


def show_classification(df):
    st.subheader("Классификация: класс популярности")
    model = load_model("best_classification_model.joblib")
    if model is None:
        st.warning("Модель классификации не найдена. Сначала запусти models.py.")
        return

    X, y, low_limit, high_limit = prepare_classification_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="macro", zero_division=0)
    recall = recall_score(y_test, predictions, average="macro", zero_division=0)
    f1 = f1_score(y_test, predictions, average="macro", zero_division=0)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{accuracy:.3f}")
    c2.metric("Precision", f"{precision:.3f}")
    c3.metric("Recall", f"{recall:.3f}")
    c4.metric("F1-macro", f"{f1:.3f}")

    st.write(f"Порог низкой популярности: до {low_limit:.0f} отзывов.")
    st.write(f"Порог средней популярности: до {high_limit:.0f} отзывов.")
    st.caption("Количество отзывов формирует целевой класс, но не передаётся модели. Рейтинг также исключён из признаков.")

    st.markdown("#### Матрица ошибок")
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions,
        labels=["Низкая", "Средняя", "Высокая"],
        cmap="Blues", values_format="d", ax=ax,
    )
    ax.set_title("Матрица ошибок классификации")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Отчёт классификации")
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)
    show_importance(
        model, FEATURES, "Важность признаков классификации",
        X=X_test, y=y_test, scoring="f1_macro"
    )


def show_learning_curves():
    st.subheader("Кривые обучения")
    st.write("Графики показывают, как меняется качество модели при увеличении обучающей выборки.")

    regression_path = RESULTS_DIR / "learning_curve_regression.png"
    classification_path = RESULTS_DIR / "learning_curve_classification.png"

    st.markdown("#### Регрессия")
    if regression_path.exists():
        st.image(str(regression_path), caption="Кривая обучения регрессии", use_container_width=True)
    else:
        st.warning("Файл learning_curve_regression.png не найден. Запусти models.py.")

    st.markdown("#### Классификация")
    if classification_path.exists():
        st.image(str(classification_path), caption="Кривая обучения классификации", use_container_width=True)
    else:
        st.warning("Файл learning_curve_classification.png не найден. Запусти models.py.")

    st.markdown("#### ROC-кривая отдельной бинарной задачи")
    roc_path = RESULTS_DIR / "roc_curve.png"
    roc_metrics_path = RESULTS_DIR / "binary_roc_metrics.json"
    if roc_path.exists():
        st.image(str(roc_path), caption="ROC: Топ / Не топ", use_container_width=True)
        if roc_metrics_path.exists():
            import json
            with open(roc_metrics_path, "r", encoding="utf-8") as file:
                roc_metrics = json.load(file)
            st.metric("ROC-AUC (Топ / Не топ)", f"{roc_metrics['roc_auc']:.3f}")
            st.caption(
                f"Класс «Топ» — кофейни с количеством отзывов больше {roc_metrics['top_threshold_reviews']:.0f}. "
                "Эта бинарная модель дополнительная и не заменяет основную трёхклассовую классификацию."
            )
    else:
        st.warning("Файл roc_curve.png не найден. Повторно запусти models.py.")


def show_conclusions():
    st.subheader("Как читать результаты")
    st.markdown("""
    **Регрессия** прогнозирует числовой рейтинг кофейни. Для оценки используются MAE, MSE, RMSE и R².

    **Классификация** относит кофейню к одному из трёх классов популярности: низкая, средняя или высокая. Для оценки используются Accuracy, Precision, Recall и F1-macro.

    **Кривая обучения** сравнивает качество на обучающих и проверочных данных. Большой разрыв между линиями может указывать на переобучение.

    Для дополнительной бинарной задачи «Топ / Не топ» строится отдельная ROC-кривая и рассчитывается ROC-AUC. Она не заменяет основную трёхклассовую классификацию.

    **Ограничения исследования:**
    - Объём и состав датасета ограничивают возможность переносить результаты на все кофейни и другие города.
    - Рейтинг и количество отзывов зависят от активности пользователей и не являются полным измерением качества кофейни.
    - Классы популярности сформированы по распределению количества отзывов в имеющейся выборке; пороги могут измениться при обновлении данных.
    - Пропуски и неточности исходных данных могут влиять на прогнозы.
    - Кластеризация показывает сходство по выбранным признакам, но не доказывает существование объективных типов кофеен.
    - Важность признаков описывает работу модели и не доказывает причинно-следственную связь.
    """)


def show_interpretation_page():
    st.title("Интерпретация результатов")
    st.write("Просмотр качества сохранённых моделей, прогнозов, важности признаков и кривых обучения.")
    try:
        df = load_data()
    except Exception as error:
        st.error(f"Не удалось загрузить датасет: {error}")
        return

    tab1, tab2, tab3, tab4 = st.tabs([
        "Регрессия", "Классификация", "Кривые обучения", "Выводы"
    ])
    with tab1:
        try:
            show_regression(df)
        except Exception as error:
            st.error(f"Ошибка при отображении регрессии: {error}")
    with tab2:
        try:
            show_classification(df)
        except Exception as error:
            st.error(f"Ошибка при отображении классификации: {error}")
    with tab3:
        show_learning_curves()
    with tab4:
        show_conclusions()


if __name__ == "__main__":
    show_interpretation_page()
