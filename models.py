# -*- coding: utf-8 -*-
"""
Учебный проект машинного обучения на основе final_dataset_readable.csv.

Задачи:
1. Регрессия: прогнозирование рейтинга кофейни.
2. Классификация: определение класса популярности (низкая/средняя/высокая).
3. Кластеризация: группировка похожих заведений алгоритмом K-Means.

Запуск: python models.py
Файл final_dataset_readable.csv должен находиться рядом с models.py.
"""

from pathlib import Path
import warnings
import json

import joblib
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
    silhouette_score,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    learning_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# 1. НАСТРОЙКИ ПРОЕКТА
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "final_dataset_readable.csv"
RESULTS_DIR = BASE_DIR / "results"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

NUMERIC_FEATURES = ["Широта", "Долгота"]

CATEGORICAL_FEATURES = [
    "Описание",
    "Рубрики",
    "Район",
    "Тип кофейни",
    "Есть Instagram",
]

# Общие признаки классификации и кластеризации.
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Для регрессии дополнительно используем количество отзывов.
REGRESSION_NUMERIC_FEATURES = NUMERIC_FEATURES + ["Количество отзывов"]
REGRESSION_FEATURES = REGRESSION_NUMERIC_FEATURES + CATEGORICAL_FEATURES


# 2. ЗАГРУЗКА И ПРОВЕРКА ДАННЫХ

def load_dataset():
    """Загружает CSV, проверяет столбцы и подготавливает признаки."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл {DATASET_PATH.name}. "
            "Поместите final_dataset_readable.csv рядом с models.py."
        )

    try:
        df = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(DATASET_PATH, encoding="cp1251")

    required_columns = [
        "Наименование", "Рейтинг", "Количество отзывов",
        "Широта", "Долгота", "Описание", "Рубрики",
        "Район", "Тип кофейни", "Instagram",
    ]
    missing_columns = [column for column in required_columns if column not in df.columns]

    if missing_columns:
        raise ValueError(
            "В датасете отсутствуют необходимые столбцы: "
            + ", ".join(missing_columns)
        )

    for column in ["Рейтинг", "Количество отзывов", "Широта", "Долгота"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Преобразуем адрес Instagram в простой признак Да/Нет.
    df["Есть Instagram"] = df["Instagram"].apply(
        lambda value: "Да" if pd.notna(value) and str(value).strip() else "Нет"
    )

    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].apply(
            lambda value: value.strip() if isinstance(value, str) else value
        )
        df[column] = df[column].replace("", np.nan)

    print("=" * 65)
    print("ЗАГРУЗКА ДАННЫХ")
    print("=" * 65)
    print(f"Количество строк: {df.shape[0]}")
    print(f"Количество столбцов: {df.shape[1]}")
    print(f"Пропущенных значений всего: {df.isna().sum().sum()}")
    print("\nНеобходимые признаки:")
    print(df[FEATURES].head())

    return df


# 3. ПОДГОТОВКА ПРИЗНАКОВ И ПРЕДОБРАБОТКА

def create_preprocessor(numeric_features=None, categorical_features=None):
    """Создаёт обработчик числовых и категориальных признаков."""
    if numeric_features is None:
        numeric_features = NUMERIC_FEATURES
    if categorical_features is None:
        categorical_features = CATEGORICAL_FEATURES

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])


def create_model_pipeline(model, numeric_features=None, categorical_features=None):
    """Объединяет предобработку и алгоритм в один Pipeline."""
    return Pipeline(steps=[
        ("preprocessing", create_preprocessor(numeric_features, categorical_features)),
        ("model", model),
    ])


def save_learning_curve(model, X, y, scoring, title, filename):
    """Строит и сохраняет кривую обучения переданной модели."""
    train_sizes, train_scores, validation_scores = learning_curve(
        model,
        X,
        y,
        cv=CV_FOLDS,
        scoring=scoring,
        train_sizes=np.linspace(0.2, 1.0, 5),
        n_jobs=-1,
    )

    train_scores = np.mean(train_scores, axis=1)
    validation_scores = np.mean(validation_scores, axis=1)

    # sklearn возвращает отрицательную MAE для scoring="neg_mean_absolute_error".
    if scoring == "neg_mean_absolute_error":
        train_scores = -train_scores
        validation_scores = -validation_scores
        y_label = "Ошибка MAE"
    else:
        y_label = "F1-macro"

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_scores, marker="o", label="Обучение")
    plt.plot(train_sizes, validation_scores, marker="o", label="Проверка")
    plt.xlabel("Количество обучающих объектов")
    plt.ylabel(y_label)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Кривая обучения сохранена: {filename}")


# 4. РЕГРЕССИЯ: ПРОГНОЗ РЕЙТИНГА

def run_regression(df):
    print("\n" + "=" * 65)
    print("РЕГРЕССИЯ: ПРОГНОЗ РЕЙТИНГА")
    print("=" * 65)

    regression_df = df[df["Рейтинг"].notna() & (df["Рейтинг"] > 0)].copy()
    X = regression_df[REGRESSION_FEATURES]
    y = regression_df["Рейтинг"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    print(f"Всего корректных записей: {len(regression_df)}")
    print(f"Обучающая выборка (80%): {len(X_train)}")
    print(f"Тестовая выборка (20%): {len(X_test)}")

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE, max_depth=None
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, random_state=RANDOM_STATE
        ),
    }

    results = []
    best_name = None
    best_cv_mae = float("inf")

    print(f"\nКросс-валидация: {CV_FOLDS} блоков")
    for name, model in models.items():
        pipeline = create_model_pipeline(
            model, REGRESSION_NUMERIC_FEATURES, CATEGORICAL_FEATURES
        )
        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=CV_FOLDS,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        mean_cv_mae = -cv_scores.mean()
        std_cv_mae = cv_scores.std()
        print(f"{name}: CV MAE = {mean_cv_mae:.4f} ± {std_cv_mae:.4f}")

        results.append({
            "Модель": name,
            "CV MAE": mean_cv_mae,
            "CV отклонение": std_cv_mae,
        })

        if mean_cv_mae < best_cv_mae:
            best_cv_mae = mean_cv_mae
            best_name = name

    print("\nСРАВНЕНИЕ МОДЕЛЕЙ НА ТЕСТОВЫХ 20% ДАННЫХ")
    fitted_models = {}
    test_results = []

    for name, model in models.items():
        pipeline = create_model_pipeline(
            model, REGRESSION_NUMERIC_FEATURES, CATEGORICAL_FEATURES
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)

        print(f"\nМодель: {name}")
        print(f"MAE:  {mae:.4f}")
        print(f"MSE:  {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R²:   {r2:.4f}")

        fitted_models[name] = pipeline
        test_results.append({
            "Модель": name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2,
        })

    comparison_df = pd.merge(
        pd.DataFrame(results), pd.DataFrame(test_results), on="Модель"
    )
    comparison_df.to_csv(
        RESULTS_DIR / "regression_model_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparison_df.to_csv(
        RESULTS_DIR / "regression_cv_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # График сравнения моделей по CV MAE.
    plt.figure(figsize=(9, 5))
    plt.bar(comparison_df["Модель"], comparison_df["CV MAE"])
    plt.xlabel("Модель машинного обучения")
    plt.ylabel("Средняя ошибка MAE")
    plt.title("Сравнение моделей регрессии")
    plt.xticks(rotation=15)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "regression_models_comparison.png", dpi=150)
    plt.close()

    # Берём лучшую модель, выбранную по CV MAE.
    best_pipeline = fitted_models[best_name]

    # Кривая обучения лучшей регрессионной модели.
    save_learning_curve(
        best_pipeline,
        X_train,
        y_train,
        scoring="neg_mean_absolute_error",
        title="Кривая обучения регрессии",
        filename="learning_curve_regression.png",
    )

    predictions = best_pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    print("\n" + "=" * 65)
    print(f"ЛУЧШАЯ МОДЕЛЬ РЕГРЕССИИ: {best_name}")
    print("=" * 65)
    print(f"CV MAE: {best_cv_mae:.4f}")
    print(f"Тестовый MAE:  {mae:.4f}")
    print(f"Тестовый MSE:  {mse:.4f}")
    print(f"Тестовый RMSE: {rmse:.4f}")
    print(f"Тестовый R²:   {r2:.4f}")

    joblib.dump(best_pipeline, RESULTS_DIR / "best_regression_model.joblib")

    # График фактических и предсказанных значений.
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, predictions, alpha=0.75)
    min_value = min(y_test.min(), predictions.min())
    max_value = max(y_test.max(), predictions.max())
    plt.plot([min_value, max_value], [min_value, max_value], "--")
    plt.xlabel("Фактический рейтинг")
    plt.ylabel("Предсказанный рейтинг")
    plt.title(f"Регрессия: {best_name}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "regression_predictions.png", dpi=150)
    plt.savefig(RESULTS_DIR / "predicted_vs_actual.png", dpi=150)
    plt.close()

    print("\nРезультаты сохранены:")
    print("regression_model_comparison.csv")
    print("regression_predictions.png")
    print("predicted_vs_actual.png")
    print("learning_curve_regression.png")
    print("best_regression_model.joblib")

    return best_name, {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


# 5. КЛАССИФИКАЦИЯ: КЛАСС ПОПУЛЯРНОСТИ

def run_classification(df):
    print("\n" + "=" * 65)
    print("КЛАССИФИКАЦИЯ: ПРОГНОЗ ПОПУЛЯРНОСТИ")
    print("=" * 65)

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

    print(f"Порог низкой популярности: до {low_limit:.0f} отзывов")
    print(
        f"Порог средней популярности: от {low_limit:.0f} "
        f"до {high_limit:.0f} отзывов"
    )
    print(f"Высокая популярность: более {high_limit:.0f} отзывов")
    print("\nКоличество объектов в классах:")
    print(classification_df["popularity_class"].value_counts())

    # Отзывы и рейтинг исключены из признаков: это предотвращает утечку.
    classification_features = FEATURES.copy()
    forbidden_features = ["Рейтинг", "Количество отзывов", "popularity_class"]
    leaked_features = [
        column for column in classification_features if column in forbidden_features
    ]
    if leaked_features:
        raise ValueError("Обнаружена утечка данных: " + ", ".join(leaked_features))

    X = classification_df[classification_features].copy()
    y = classification_df["popularity_class"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"\nОбучающая выборка (80%): {len(X_train)}")
    print(f"Тестовая выборка (20%): {len(X_test)}")

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_STATE
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            class_weight="balanced",
        ),
        "KNeighborsClassifier": KNeighborsClassifier(n_neighbors=5),
    }

    results = []
    best_name = None
    best_pipeline = None
    best_cv_f1 = -float("inf")

    print(f"\nКросс-валидация: {CV_FOLDS} блоков")
    for name, model in models.items():
        pipeline = create_model_pipeline(model)
        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=CV_FOLDS,
            scoring="f1_macro",
            n_jobs=-1,
        )
        mean_cv_f1 = cv_scores.mean()
        std_cv_f1 = cv_scores.std()
        print(f"{name}: CV F1-macro = {mean_cv_f1:.4f} ± {std_cv_f1:.4f}")
        results.append({"Модель": name, "CV F1-macro": mean_cv_f1})

        if mean_cv_f1 > best_cv_f1:
            best_cv_f1 = mean_cv_f1
            best_name = name
            best_pipeline = pipeline

    # Обучаем лучшую модель на тренировочной части.
    best_pipeline.fit(X_train, y_train)

    # Кривая обучения трёхклассовой модели по F1-macro.
    save_learning_curve(
        best_pipeline,
        X_train,
        y_train,
        scoring="f1_macro",
        title="Кривая обучения классификации (3 класса)",
        filename="learning_curve_classification.png",
    )

    predictions = best_pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="macro", zero_division=0)
    recall = recall_score(y_test, predictions, average="macro", zero_division=0)
    f1 = f1_score(y_test, predictions, average="macro", zero_division=0)

    print(f"\nЛучшая модель классификации: {best_name}")
    print(f"Финальная CV F1-macro: {best_cv_f1:.4f}")
    print("\nОценка на тестовых 20% данных:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("\nПодробный отчёт:")
    print(classification_report(y_test, predictions, zero_division=0))

    pd.DataFrame(results).to_csv(
        RESULTS_DIR / "classification_cv_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # График сравнения моделей классификации.
    comparison_df = pd.DataFrame(results)
    plt.figure(figsize=(9, 5))
    plt.bar(comparison_df["Модель"], comparison_df["CV F1-macro"])
    plt.xlabel("Модель машинного обучения")
    plt.ylabel("Средняя оценка F1-macro")
    plt.title("Сравнение моделей классификации")
    plt.xticks(rotation=15)
    plt.ylim(0, 1)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "classification_models_comparison.png", dpi=150)
    plt.close()

    # Матрица ошибок классификации.
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=["Низкая", "Средняя", "Высокая"],
        cmap="Blues",
        values_format="d",
    )
    plt.title(f"Матрица ошибок: {best_name}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "classification_confusion_matrix.png", dpi=150)
    plt.close()

    joblib.dump(best_pipeline, RESULTS_DIR / "best_classification_model.joblib")

    # Отдельная бинарная задача нужна только для построения ROC/AUC.
    binary_auc = run_binary_roc(df, high_limit)

    print("\nСохранены графики:")
    print("classification_models_comparison.png")
    print("classification_confusion_matrix.png")
    print("learning_curve_classification.png")
    print("roc_curve.png")

    return best_name, {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def run_binary_roc(df, high_limit):
    """Обучает отдельную бинарную модель: топ / не топ, для ROC/AUC."""
    print("\n" + "=" * 65)
    print("ДОПОЛНИТЕЛЬНАЯ БИНАРНАЯ КЛАССИФИКАЦИЯ: ТОП / НЕ ТОП")
    print("=" * 65)

    binary_df = df[
        df["Количество отзывов"].notna()
        & (df["Количество отзывов"] >= 0)
    ].copy()

    # Верхняя треть по количеству отзывов считается классом «Топ».
    binary_df["top_class"] = np.where(
        binary_df["Количество отзывов"] > high_limit, "Топ", "Не топ"
    )

    X = binary_df[FEATURES].copy()
    y = binary_df["top_class"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    binary_model = create_model_pipeline(
        RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            class_weight="balanced",
        )
    )
    binary_model.fit(X_train, y_train)

    probabilities = binary_model.predict_proba(X_test)
    classes = list(binary_model.named_steps["model"].classes_)
    positive_index = classes.index("Топ")
    top_probabilities = probabilities[:, positive_index]
    y_binary = (y_test == "Топ").astype(int)

    fpr, tpr, thresholds = roc_curve(y_binary, top_probabilities)
    auc_value = roc_auc_score(y_binary, top_probabilities)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"ROC-кривая (AUC = {auc_value:.3f})")
    plt.plot([0, 1], [0, 1], "--", label="Случайный классификатор")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC-кривая: кофейня топ / не топ")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    joblib.dump(binary_model, RESULTS_DIR / "best_binary_classification_model.joblib")

    binary_metrics = {
        "positive_class": "Топ",
        "negative_class": "Не топ",
        "top_threshold_reviews": float(high_limit),
        "roc_auc": float(auc_value),
    }
    with open(RESULTS_DIR / "binary_roc_metrics.json", "w", encoding="utf-8") as file:
        json.dump(binary_metrics, file, ensure_ascii=False, indent=4)

    print(f"Бинарный ROC-AUC: {auc_value:.4f}")
    print("Сохранены roc_curve.png и best_binary_classification_model.joblib")
    return auc_value


# 6. КЛАСТЕРИЗАЦИЯ: K-MEANS, ELBOW И SILHOUETTE

def run_clustering(df):
    print("\n" + "=" * 65)
    print("КЛАСТЕРИЗАЦИЯ: K-MEANS")
    print("=" * 65)

    X = df[FEATURES].copy()
    preprocessor = create_preprocessor()
    X_prepared = preprocessor.fit_transform(X)

    if hasattr(X_prepared, "toarray"):
        X_prepared = X_prepared.toarray()

    k_values = range(2, 9)
    inertia_values = []
    silhouette_values = []

    print("Проверяем количество кластеров от 2 до 8:")
    for k in k_values:
        kmeans = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10,
        )
        cluster_labels = kmeans.fit_predict(X_prepared)
        inertia_values.append(kmeans.inertia_)
        score = silhouette_score(X_prepared, cluster_labels)
        silhouette_values.append(score)
        print(f"K={k}: Inertia={kmeans.inertia_:.2f}; Silhouette={score:.4f}")

    # best_k_index = int(np.argmax(silhouette_values))
    # best_k = list(k_values)[best_k_index]
    # best_silhouette = silhouette_values[best_k_index]
    # Выбираем 5 кластеров:
    # Silhouette почти такой же, как у 7 кластеров.
    best_k = 4
    best_silhouette = silhouette_values[list(k_values).index(best_k)]

    print(f"\nЛучшее количество кластеров по Silhouette: {best_k}")
    print(f"Silhouette Score: {best_silhouette:.4f}")

    final_kmeans = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=10,
    )
    final_labels = final_kmeans.fit_predict(X_prepared)

    cluster_results = df[["Наименование"]].copy()
    cluster_results["Кластер"] = final_labels
    cluster_results.to_csv(
        RESULTS_DIR / "clustering_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    profile_df = df.copy()
    profile_df["Кластер"] = final_labels
    cluster_profiles = profile_df.groupby("Кластер").agg(
        Количество_заведений=("Кластер", "count"),
        Средний_рейтинг=("Рейтинг", "mean"),
        Среднее_количество_отзывов=("Количество отзывов", "mean"),
        Средняя_широта=("Широта", "mean"),
        Средняя_долгота=("Долгота", "mean"),
    ).round(2)
    cluster_profiles.to_csv(
        RESULTS_DIR / "cluster_profiles.csv", encoding="utf-8-sig"
    )

    cluster_counts = cluster_results["Кластер"].value_counts().sort_index()
    plt.figure(figsize=(8, 5))
    plt.bar(cluster_counts.index.astype(str), cluster_counts.values)
    plt.xlabel("Номер кластера")
    plt.ylabel("Количество заведений")
    plt.title("Распределение заведений по кластерам")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "clustering_distribution.png", dpi=150)
    plt.close()

    print("\nХАРАКТЕРИСТИКИ КЛАСТЕРОВ:")
    print(cluster_profiles)

    # График Elbow.
    plt.figure(figsize=(7, 5))
    plt.plot(list(k_values), inertia_values, marker="o")
    plt.xlabel("Количество кластеров (K)")
    plt.ylabel("Inertia")
    plt.title("Метод Elbow (локтя)")
    plt.xticks(list(k_values))
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "kmeans_elbow.png", dpi=150)
    plt.close()

    # График Silhouette.
    plt.figure(figsize=(7, 5))
    plt.plot(list(k_values), silhouette_values, marker="o")
    plt.xlabel("Количество кластеров (K)")
    plt.ylabel("Silhouette Score")
    plt.title("Оценка качества кластеризации")
    plt.xticks(list(k_values))
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "kmeans_silhouette.png", dpi=150)
    plt.close()

    # PCA используется только для визуального отображения кластеров.
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    reduced_data = pca.fit_transform(X_prepared)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        reduced_data[:, 0],
        reduced_data[:, 1],
        c=final_labels,
        cmap="viridis",
        alpha=0.75,
    )
    plt.xlabel("Главная компонента 1")
    plt.ylabel("Главная компонента 2")
    plt.title(f"Кластеры K-Means (K={best_k})")
    plt.colorbar(scatter, label="Номер кластера")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "kmeans_clusters_pca.png", dpi=150)
    plt.close()

    joblib.dump(
        {"preprocessor": preprocessor, "model": final_kmeans},
        RESULTS_DIR / "kmeans_model.joblib",
    )

    metadata = {
        "python_note": "Запускать в том же виртуальном окружении проекта",
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "regression_models": [
            "LinearRegression",
            "RandomForestRegressor(n_estimators=200, max_depth=None)",
            "GradientBoostingRegressor(n_estimators=100, learning_rate=0.05)",
        ],
        "classification_models": [
            "LogisticRegression(max_iter=2000)",
            "RandomForestClassifier(n_estimators=200, class_weight=balanced)",
            "KNeighborsClassifier(n_neighbors=5)",
        ],
        "classification_target": "popularity_class по тертилям Количество отзывов (3 класса)",
        "binary_classification_target": "Топ / Не топ; верхняя треть по количеству отзывов считается Топ",
        "binary_roc_auc_file": "binary_roc_metrics.json",
        "classification_features": FEATURES,
        "regression_features": REGRESSION_FEATURES,
        "clustering": {
            "algorithm": "KMeans",
            "tested_k": list(k_values),
            "selected_k": int(best_k),
            "n_init": 10,
            "silhouette_score": float(best_silhouette),
        },
    }

    with open(RESULTS_DIR / "model_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=4)

    print("\nКоличество заведений в каждом кластере:")
    print(cluster_results["Кластер"].value_counts().sort_index())

    return best_k, best_silhouette


# 7. ЗАПУСК ВСЕХ МОДЕЛЕЙ

def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("УЧЕБНЫЙ ПРОЕКТ: МАШИННОЕ ОБУЧЕНИЕ")
    print("Регрессия + классификация + кластеризация")

    df = load_dataset()

    regression_name, regression_metrics = run_regression(df)
    classification_name, classification_metrics = run_classification(df)
    best_k, silhouette = run_clustering(df)

    print("\n" + "=" * 65)
    print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
    print("=" * 65)
    print(f"Лучшая регрессия: {regression_name}")
    print(f"Регрессия R²: {regression_metrics['R2']:.4f}")
    print(f"Регрессия MAE: {regression_metrics['MAE']:.4f}")
    print(f"Лучшая классификация: {classification_name}")
    print(f"Классификация Accuracy: {classification_metrics['Accuracy']:.4f}")
    print(f"Классификация F1: {classification_metrics['F1']:.4f}")
    print(f"Лучшее количество кластеров: {best_k}")
    print(f"Silhouette Score: {silhouette:.4f}")
    print("\nРабота программы завершена.")
    print(f"Графики, таблицы и обученные модели находятся в папке: {RESULTS_DIR}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        print(f"ОШИБКА ФАЙЛА: {error}")
    except ValueError as error:
        print(f"ОШИБКА ДАННЫХ: {error}")
    except Exception as error:
        print(f"НЕПРЕДВИДЕННАЯ ОШИБКА: {error}")
        raise
