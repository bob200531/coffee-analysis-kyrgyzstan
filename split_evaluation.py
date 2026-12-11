# -*- coding: utf-8 -*-
"""Страница Streamlit для просмотра реальных Train и Test выборок."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "final_dataset_readable.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20

NUMERIC_FEATURES = ["Широта", "Долгота"]
CATEGORICAL_FEATURES = [
    "Описание",
    "Рубрики",
    "Район",
    "Тип кофейни",
    "Есть Instagram",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

REGRESSION_NUMERIC_FEATURES = NUMERIC_FEATURES + ["Количество отзывов"]
REGRESSION_FEATURES = REGRESSION_NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_project_data():
    """Повторяет подготовку данных из load_dataset() в models.py."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "Не найден final_dataset_readable.csv. "
            "Положите CSV в одну папку с app.py и split_evaluation.py."
        )

    try:
        df = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(DATASET_PATH, encoding="cp1251")

    required = [
        "Наименование", "Рейтинг", "Количество отзывов", "Широта",
        "Долгота", "Описание", "Рубрики", "Район", "Тип кофейни", "Instagram",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("В датасете отсутствуют столбцы: " + ", ".join(missing))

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


def create_split_tables(df):
    """Создает те же выборки, что и run_regression/run_classification в models.py."""

    # Регрессия: тот же фильтр, признаки и параметры train_test_split.
    regression_df = df[
        df["Рейтинг"].notna() & (df["Рейтинг"] > 0)
    ].copy()

    X_reg = regression_df[REGRESSION_FEATURES]
    y_reg = regression_df["Рейтинг"]

    X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
        X_reg,
        y_reg,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    # Добавляем название и целевое значение только для отображения таблицы.
    reg_train = X_reg_train.copy()
    reg_train.insert(0, "Наименование", regression_df.loc[X_reg_train.index, "Наименование"])
    reg_train["Рейтинг (цель)"] = y_reg_train

    reg_test = X_reg_test.copy()
    reg_test.insert(0, "Наименование", regression_df.loc[X_reg_test.index, "Наименование"])
    reg_test["Рейтинг (цель)"] = y_reg_test

    # Классификация: повторяем создание целевого класса из models.py.
    classification_df = df[
        df["Количество отзывов"].notna()
        & (df["Количество отзывов"] >= 0)
    ].copy()

    review_counts = classification_df["Количество отзывов"]
    low_limit, high_limit = review_counts.quantile([1 / 3, 2 / 3])

    classification_df["popularity_class"] = np.select(
        [
            review_counts <= low_limit,
            review_counts <= high_limit,
        ],
        ["Низкая", "Средняя"],
        default="Высокая",
    )

    # Точно те же признаки: рейтинг и число отзывов не передаются модели.
    X_cls = classification_df[FEATURES].copy()
    y_cls = classification_df["popularity_class"].copy()

    X_cls_train, X_cls_test, y_cls_train, y_cls_test = train_test_split(
        X_cls,
        y_cls,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_cls,
    )

    cls_train = X_cls_train.copy()
    cls_train.insert(0, "Наименование", classification_df.loc[X_cls_train.index, "Наименование"])
    cls_train["Класс популярности (цель)"] = y_cls_train

    cls_test = X_cls_test.copy()
    cls_test.insert(0, "Наименование", classification_df.loc[X_cls_test.index, "Наименование"])
    cls_test["Класс популярности (цель)"] = y_cls_test

    return {
        "regression": (reg_train, reg_test),
        "classification": (cls_train, cls_test),
        "regression_total": len(regression_df),
        "classification_total": len(classification_df),
        "low_limit": float(low_limit),
        "high_limit": float(high_limit),
    }


def show_split_evaluation_page():
    st.markdown("""
    <style>
    .split-title {font-size:30px;font-weight:750;margin-bottom:4px;}
    .split-subtitle {color:#8b949e;font-size:15px;margin-bottom:22px;}
    .split-card {
        background:rgba(128,128,128,.08);
        border:1px solid rgba(128,128,128,.22);
        border-radius:12px;padding:16px;min-height:105px;
    }
    .split-card-label {color:#8b949e;font-size:13px;margin-bottom:7px;}
    .split-card-value {font-size:25px;font-weight:750;}
    </style>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="split-title">Проверка разделения Train/Test</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="split-subtitle">Просмотр фактических записей, '
        'которые используются для обучения и тестирования моделей</div>',
        unsafe_allow_html=True,
    )

    try:
        df = load_project_data()
        data = create_split_tables(df)
    except Exception as error:
        st.error(f"Не удалось подготовить выборки: {error}")
        st.stop()

    st.success(
        "Разделение повторено по настройкам из models.py: "
        f"random_state={RANDOM_STATE}, test_size={TEST_SIZE}."
    )

    task = st.radio(
        "Выберите задачу:",
        ["Регрессия", "Классификация"],
        horizontal=True,
    )

    if task == "Регрессия":
        train_df, test_df = data["regression"]
        total = data["regression_total"]
        st.caption(
            "Регрессия: строки с пустым или неположительным рейтингом исключены. "
            "Цель модели — Рейтинг."
        )
    else:
        train_df, test_df = data["classification"]
        total = data["classification_total"]
        st.caption(
            "Классификация: целевой класс создается по количеству отзывов. "
            "Само количество отзывов и рейтинг не входят в признаки модели."
        )
        st.caption(
            f"Границы классов из текущего датасета: "
            f"низкая — до {data['low_limit']:.0f}; "
            f"средняя — до {data['high_limit']:.0f}; "
            f"высокая — выше {data['high_limit']:.0f} отзывов."
        )

    train_count = len(train_df)
    test_count = len(test_df)

    metric1, metric2, metric3 = st.columns(3)
    with metric1:
        st.metric("Всего записей", total)
    with metric2:
        st.metric("Train — обучение", train_count, f"{train_count / total:.1%}")
    with metric3:
        st.metric("Test — проверка", test_count, f"{test_count / total:.1%}")

    st.progress(train_count / total, text="Обучающая часть")
    st.progress(test_count / total, text="Тестовая часть")

    st.divider()
    st.subheader("Таблицы разделенных данных")

    train_tab, test_tab = st.tabs([
        f"Train — обучающие данные ({train_count})",
        f"Test — тестовые данные ({test_count})",
    ])

    with train_tab:
        st.write("Эти записи используются моделью во время обучения.")
        st.dataframe(
            train_df.reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
            height=450,
        )
        st.download_button(
            "Скачать таблицу Train (CSV)",
            data=train_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{task.lower()}_train.csv",
            mime="text/csv",
        )

    with test_tab:
        st.write("Эти записи не участвуют в обучении — на них оценивается модель.")
        st.dataframe(
            test_df.reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
            height=450,
        )
        st.download_button(
            "Скачать таблицу Test (CSV)",
            data=test_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{task.lower()}_test.csv",
            mime="text/csv",
        )

    st.divider()
    st.subheader("Проверка утечки данных")

    if task == "Классификация":
        st.success(
            "В признаках классификации нет столбцов «Рейтинг» и "
            "«Количество отзывов». Класс популярности показан отдельно "
            "как целевая переменная, а не как входной признак."
        )
    else:
        st.info(
            "В регрессии целевой столбец «Рейтинг» отделен от входных признаков. "
            "«Количество отзывов» используется как признак, как указано в models.py."
        )

    st.success(
        "Заполнение пропусков, масштабирование и кодирование находятся внутри "
        "Pipeline в models.py. При fit эти преобразования обучаются на обучающих "
        "данных, а затем применяются к тестовым."
    )

    with st.expander("Как читать таблицы?"):
        st.markdown("""
        - **Train** — строки, которые модель получает для обучения.
        - **Test** — строки, которые модель не видит во время обучения.
        - **Целевая переменная** — правильный ответ, который модель учится прогнозировать.
        - **Признаки** — исходные характеристики, по которым модель строит прогноз.

        В таблицах целевая переменная добавлена для наглядности. Она не добавляется
        обратно во входные признаки модели.
        """)


if __name__ == "__main__":
    st.set_page_config(page_title="Train/Test", page_icon="📊", layout="wide")
    show_split_evaluation_page()
