"""Общий формат признаков и модели прогнозирования стоимости квартир."""

import math
import os
from functools import lru_cache

import pandas as pd

FEATURES = (
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
)


def encode_features(area, rooms, floor, total_floors):
    """Преобразует четыре характеристики квартиры в семь числовых признаков."""
    area, rooms, floor, total_floors = map(
        float, (area, rooms, floor, total_floors)
    )
    if not all(map(math.isfinite, (area, rooms, floor, total_floors))):
        raise ValueError("Характеристики должны быть конечными числами")
    if not all(v.is_integer() for v in (rooms, floor, total_floors)):
        raise ValueError("Комнаты и этажи должны быть целыми числами")
    if area <= 0 or rooms < 0 or not 1 <= floor <= total_floors:
        raise ValueError("Некорректная площадь, число комнат или этажность")

    return [
        area,
        total_floors,
        float(rooms == 1),
        float(rooms == 2),
        float(rooms >= 3),
        float(floor == 1),
        float(floor == total_floors),
    ]


def baseline_const(X):
    return [10_000_000 for _ in X]


@lru_cache(maxsize=1)
def _load_champion(tracking_uri, model_name):
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(tracking_uri)
    return mlflow.sklearn.load_model(f"models:/{model_name}@champion")


def mlflow_champion(X):
    """Возвращает предсказания зарегистрированной модели в рублях."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    model_name = os.getenv("MLFLOW_MODEL_NAME", "LinReg")
    model = _load_champion(tracking_uri, model_name)
    frame = pd.DataFrame(X, columns=FEATURES, dtype="float64")
    return model.predict(frame).tolist()


def lin_reg(X):
    # Сохраняем совместимость со старым именем модели.
    return mlflow_champion(X)


MODELS = {
    "baseline_const": baseline_const,
    "lin_reg": lin_reg,
    "mlflow_champion": mlflow_champion,
}


def predict(model_name, X):
    return MODELS[model_name](X)
