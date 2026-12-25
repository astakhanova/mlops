import argparse
import os
from logging.config import dictConfig
from pathlib import Path

import dotenv
import joblib
from flask import Flask, render_template, request
from flask_cors import CORS
from flask_httpauth import HTTPTokenAuth

try:
    from . import predict as prediction_models
    from .monitoring import register_monitoring
except ImportError:
    import predict as prediction_models
    from monitoring import register_monitoring

dictConfig({
    "version": 1,
    "formatters": {
        "default": {
            "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "stream": "ext://sys.stdout",
            "formatter": "default",
        },
        "file": {
            "class": "logging.FileHandler",
            "filename": str(Path(__file__).with_name("flask.log")),
            "delay": True,
            "formatter": "default",
        },
    },
    "root": {"level": "INFO", "handlers": ["console", "file"]},
})

app = Flask(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
config = {
    **dotenv.dotenv_values(PROJECT_ROOT / ".env.example"),
    **{k: v for k, v in dotenv.dotenv_values(PROJECT_ROOT / ".env").items() if v is not None},
}

# Настройки, заданные в терминале, имеют приоритет над .env.
os.environ.setdefault("MLFLOW_TRACKING_URI", config.get(
    "MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"
))
os.environ.setdefault("MLFLOW_MODEL_NAME", config.get("MLFLOW_MODEL_NAME", "LinReg"))

cors = CORS(app, resources={
    r"/api/*": {"origins": config.get("ORIGIN", "http://localhost:5500")}
})
auth = HTTPTokenAuth(scheme="Bearer")
tokens = {os.getenv("APP_TOKEN", config.get("APP_TOKEN", "change_me")): "user1"}


@auth.verify_token
def verify_token(token):
    return tokens.get(token)


MODEL_NAME = os.getenv("MODEL_NAME", config.get("MODEL_NAME", "baseline_const"))


def load_predictor(name):
    """Возвращает функцию для встроенной модели или локального .pkl."""
    if name in prediction_models.MODELS:
        return prediction_models.MODELS[name]
    return joblib.load(name).predict


app.config["predict"] = load_predictor(MODEL_NAME)
app.config["ACTIVE_MODEL"] = MODEL_NAME
register_monitoring(app)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    data = request.get_json(silent=True)
    try:
        # Используем ту же функцию, что и при обучении.
        row = prediction_models.encode_features(
            data["area"], data["rooms"], data["floor"], data["total_floors"]
        )
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return {"status": "error", "data": f"Некорректные данные: {exc}"}, 400

    try:
        price = int(app.config["predict"]([row])[0])
    except NotImplementedError as exc:
        app.logger.error("Model error: %s", exc)
        return {"status": "error", "data": str(exc)}, 501
    except Exception:
        app.logger.exception("Ошибка прогнозирования")
        return {"status": "error", "data": "Ошибка модели. Проверьте MLflow."}, 500

    return {"status": "success", "data": price}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m", "--model",
        help="Имя модели из service/predict.py или путь к .pkl",
        default=MODEL_NAME,
    )
    args = parser.parse_args()
    app.config["predict"] = load_predictor(args.model)
    app.config["ACTIVE_MODEL"] = args.model
    app.logger.info("Use model: %s", args.model)
    app.run(host="127.0.0.1", port=5500, debug=False)
