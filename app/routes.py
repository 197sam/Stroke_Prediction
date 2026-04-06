from __future__ import annotations

from flask import Blueprint, jsonify, render_template, request

from .federated import FederatedTrainer, StrokeDataRepository

main_bp = Blueprint("main", __name__)
repository = StrokeDataRepository()
current_trainer: FederatedTrainer | None = None

# Attempt to warm-start with a saved model checkpoint
try:
    _bootstrap_trainer = FederatedTrainer()
    if _bootstrap_trainer.load_checkpoint():
        current_trainer = _bootstrap_trainer
    else:
        current_trainer = None
except Exception:  # noqa: BLE001
    current_trainer = None


@main_bp.route("/")
def index():
    return render_template("index.html")


@main_bp.route("/data")
def data_page():
    return render_template("data.html")


@main_bp.route("/model")
def model_page():
    return render_template("model.html")


@main_bp.route("/about")
def about_page():
    return render_template("about.html")


@main_bp.route("/api/overview")
def overview():
    data = repository.overview()
    data["preview"] = repository.head_records(30)
    return jsonify(data)


@main_bp.route("/api/distributions")
def distributions():
    return jsonify(repository.distributions())


@main_bp.route("/api/model-insights")
def model_insights():
    return jsonify(repository.model_insights())


@main_bp.route("/api/train", methods=["POST"])
def train():
    payload = request.get_json(force=True) or {}
    trainer = FederatedTrainer(
        model_type=payload.get("model_type", "logreg"),
        rounds=int(payload.get("rounds", 3)),
        local_epochs=int(payload.get("local_epochs", 1)),
        batch_size=int(payload.get("batch_size", 512)),
        lr=float(payload.get("lr", 1e-3)),
        threshold=float(payload.get("threshold", 0.5)),
    )
    try:
        result = trainer.train()
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 400

    global current_trainer
    current_trainer = trainer
    return jsonify(result)


@main_bp.route("/api/predict", methods=["POST"])
def predict():
    global current_trainer
    if current_trainer is None or current_trainer.last_state is None:
        return jsonify({"error": "Model not trained yet. Run training first."}), 400

    payload = request.get_json(force=True) or {}
    try:
        result = current_trainer.predict_one(payload)
        return jsonify(result)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 400
