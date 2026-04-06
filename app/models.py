from __future__ import annotations

from datetime import datetime
from typing import Any, Dict

from sqlalchemy import JSON

from .extensions import db


class TrainingRun(db.Model):
    __tablename__ = "training_runs"

    id = db.Column(db.Integer, primary_key=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    model_type = db.Column(db.String(32), nullable=False)
    accuracy = db.Column(db.Float, nullable=False)
    precision = db.Column(db.Float, nullable=True)
    recall = db.Column(db.Float, nullable=True)
    f1_score = db.Column(db.Float, nullable=True)
    loss = db.Column(db.Float, nullable=True)
    epochs = db.Column(db.Integer, nullable=False)
    hyperparameters = db.Column(JSON, nullable=False)
    notes = db.Column(db.Text, nullable=True)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat(),
            "model_type": self.model_type,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "loss": self.loss,
            "epochs": self.epochs,
            "hyperparameters": self.hyperparameters,
            "notes": self.notes,
        }
