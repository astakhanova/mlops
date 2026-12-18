"""Обучение регрессии, трекинг экспериментов и регистрация моделей MLflow."""

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from service.predict import FEATURES, encode_features

DATA_PATH = "features/all_features.csv"
TARGET_COL = "price"
RAW_COLS = ["area", "rooms", "floor", "total_floors"]
FEATURE_COLS = list(FEATURES)
EXPERIMENT_NAME = "domclick_price_regression"
REGISTERED_MODEL_NAME = "LinReg"

PARAMS = {
    "model": os.getenv("ML_MODEL", "ridge"),
    "alpha": float(os.getenv("ML_ALPHA", "100")),
    "test_size": 0.2,
    "random_state": 42,
    "log_target": True,
}


def load_data(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Не найден {path}. Запусти python preprocess.py")

    raw = pd.read_csv(path)
    print(f"Загружено строк: {len(raw)}")
    if "id" in raw.columns:
        raw = raw.drop_duplicates(subset=["id"], keep="first")

    # Проверяем физическую корректность записей.
    df = raw[RAW_COLS + [TARGET_COL]].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[
        (df["area"] > 0)
        & (df[TARGET_COL] > 0)
        & (df["rooms"] >= 0)
        & (df["floor"] >= 1)
        & (df["floor"] <= df["total_floors"])
    ]
    for col in ("rooms", "floor", "total_floors"):
        df = df[df[col] % 1 == 0]

    # Та же функция кодирования, которую использует Flask.
    rows = [encode_features(*values) for values in df[RAW_COLS].itertuples(
        index=False, name=None
    )]
    features = pd.DataFrame(rows, columns=FEATURE_COLS, dtype="float64")
    features[TARGET_COL] = df[TARGET_COL].astype("float64").to_numpy()

    # Не отбрасываем крайние цены по квантилям всего набора:
    # это изменило бы и состав отложенной выборки.
    print(f"После проверки: {len(features)} строк")
    if len(features) < 50:
        raise ValueError("Слишком мало данных для обучения (<50 строк).")
    return features


def build_model(params):
    model_name = params["model"]
    if model_name == "ridge":
        if not np.isfinite(params["alpha"]) or params["alpha"] < 0:
            raise ValueError("alpha должна быть конечной и неотрицательной")
        reg = Ridge(alpha=params["alpha"])
    elif model_name == "linear":
        reg = LinearRegression()
    else:
        raise ValueError(f"Неизвестный алгоритм: {model_name}")

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", reg),
    ])
    if params["log_target"]:
        # predict() сразу возвращает исходную шкалу цены, а не log1p(price).
        return TransformedTargetRegressor(
            regressor=pipe, func=np.log1p, inverse_func=np.expm1
        )
    return pipe


def evaluate(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train():
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    mlflow.set_tracking_uri(os.getenv(
        "MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"
    ))
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data(DATA_PATH)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=PARAMS["test_size"],
        random_state=PARAMS["random_state"],
    )

    model = build_model(PARAMS)
    run_name = (
        f"ridge_alpha={PARAMS['alpha']:g}"
        if PARAMS["model"] == "ridge" else "linear"
    )

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            **PARAMS,
            "alpha": PARAMS["alpha"] if PARAMS["model"] == "ridge" else "n/a",
            "n_samples": len(df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "features": ",".join(FEATURE_COLS),
        })

        # Связь между экспериментом и версией исходных данных DVC.
        mlflow.log_artifact("data.dvc", artifact_path="data_version")
        mlflow.set_tag("features_sha256", hashlib.sha256(
            Path(DATA_PATH).read_bytes()
        ).hexdigest())
        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip()
            git_dirty = bool(subprocess.check_output(
                ["git", "status", "--porcelain"], text=True
            ).strip())
            mlflow.set_tags({
                "git_commit": git_commit,
                "git_worktree_dirty": str(git_dirty).lower(),
            })
        except (OSError, subprocess.CalledProcessError):
            pass

        model.fit(X_train, y_train)
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        train_metrics = evaluate(y_train, y_pred_train)
        test_metrics = evaluate(y_test, y_pred_test)
        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        print("Метрики train:", train_metrics)
        print("Метрики test:", test_metrics)

        fitted_pipe = model.regressor_ if PARAMS["log_target"] else model
        reg = fitted_pipe.named_steps["regressor"]
        mlflow.log_dict(
            dict(zip(FEATURE_COLS, map(float, reg.coef_))),
            "coefficients.json",
        )

        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "test_predictions.csv"
            predictions = X_test.copy()
            predictions["y_true"] = y_test.to_numpy()
            predictions["y_pred"] = y_pred_test
            predictions["abs_error"] = np.abs(y_test.to_numpy() - y_pred_test)
            predictions.to_csv(pred_path, index=False)
            mlflow.log_artifact(str(pred_path), artifact_path="predictions")

        signature = infer_signature(X_train, y_pred_train)
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_train.head(3),
            signature=signature,
        )
        version = mlflow.register_model(model_info.model_uri, REGISTERED_MODEL_NAME)
        mlflow.set_tag("registered_model_version", str(version.version))
        print(f"MLflow run_id: {run.info.run_id}")
        print(f"Зарегистрирована модель {REGISTERED_MODEL_NAME}, версия {version.version}")
        print("Выберите champion после сравнения всех запусков.")


if __name__ == "__main__":
    train()
