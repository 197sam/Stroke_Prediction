from pathlib import Path

from flask import Flask
from flask_cors import CORS

from .extensions import db
from .routes import main_bp


BASE_DIR = Path(__file__).resolve().parents[1]


def create_app(config_object: str | None = None) -> Flask:
    app = Flask(
        __name__,
        instance_relative_config=True,
        template_folder=BASE_DIR / "templates",
        static_folder=BASE_DIR / "static",
        static_url_path="/static",
    )
    app.config.from_mapping(
        SECRET_KEY="stroke-prediction-secret",
        SQLALCHEMY_DATABASE_URI="sqlite:///stroke_runs.db",
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
    )

    if config_object:
        app.config.from_object(config_object)

    db.init_app(app)
    CORS(app)

    with app.app_context():
        db.create_all()

    app.register_blueprint(main_bp)
    return app
