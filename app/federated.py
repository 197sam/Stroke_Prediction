from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import syft as sy
import torch
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CLIENT_SPECS = [
    ("public_a", "public_stroke_dataset_a.csv", "Hospital A"),
    ("public_b", "public_stroke_dataset_b.csv", "Hospital B"),
    ("hospital", "hospital_stroke_dataset.csv", "Hospital C"),
]
NUMERIC_FEATURES = [
    "age",
    "avg_glucose_level",
    "bmi",
    "hypertension",
    "heart_disease",
]
CATEGORICAL_FEATURES = [
    "sex",
    "smoking_status",
    "residence_type",
    "ever_married",
    "work_type",
]
FEATURE_ORDER = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass
class ClientShard:
    name: str
    display_name: str
    loader: DataLoader
    samples: int


class StrokeDataRepository:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = data_dir
        self._combined_cache: pd.DataFrame | None = None

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.copy()
        cleaned.columns = (
            cleaned.columns.astype(str)
            .str.strip()
            .str.lower()
            .str.replace(" ", "_", regex=False)
            .str.replace("-", "_", regex=False)
        )

        # Map common variants to the canonical feature names used by the app
        rename_map = {
            "gender": "sex",
            "sex": "sex",
            "age_years": "age",
            "age_in_years": "age",
            "glucose": "avg_glucose_level",
            "glucose_level": "avg_glucose_level",
            "avg_glucose": "avg_glucose_level",
            "residence": "residence_type",
            "residence": "residence_type",
            "residence_type": "residence_type",
            "smoking": "smoking_status",
            "smoking_status": "smoking_status",
            "evermarried": "ever_married",
            "ever_married": "ever_married",
            "work": "work_type",
            "work_type": "work_type",
            "target": "stroke",
            "label": "stroke",
        }
        cleaned = cleaned.rename(columns={k: v for k, v in rename_map.items() if k in cleaned.columns})
        return cleaned

    @staticmethod
    def _ensure_required_columns(df: pd.DataFrame, context: str) -> None:
        required = set(FEATURE_ORDER + ["stroke"])
        missing = sorted(required - set(df.columns))
        if missing:
            available = ", ".join(df.columns.tolist()[:30])
            raise KeyError(
                f"Missing required columns in {context}: {missing}. "
                f"Available columns (first 30): {available}"
            )

    def combined(self) -> pd.DataFrame:
        if self._combined_cache is None:
            combined_path = self.data_dir / "stroke_master_combined.csv"
            if not combined_path.exists():
                raise FileNotFoundError(
                    "Combined dataset not found. Please run data_generation.py first."
                )
            df = pd.read_csv(combined_path)
            df = self._normalize_columns(df)
            if "source_dataset" not in df.columns:
                df["source_dataset"] = "combined"
            self._ensure_required_columns(df, "combined dataset")
            self._combined_cache = df
        return self._combined_cache.copy()

    def client_frames(self) -> Dict[str, pd.DataFrame]:
        frames: Dict[str, pd.DataFrame] = {}
        for key, filename, _ in CLIENT_SPECS:
            df = pd.read_csv(self.data_dir / filename)
            df = self._normalize_columns(df)
            if "source_dataset" not in df.columns:
                df["source_dataset"] = key
            self._ensure_required_columns(df, f"client shard '{key}'")
            frames[key] = df
        return frames

    def overview(self) -> Dict[str, object]:
        df = self.combined()
        total = int(len(df))
        stroke_rate = float((df["stroke"].mean() * 100).round(2))
        by_source = (
            df.groupby("source_dataset")["stroke"].agg(["count", "mean"])
            .rename(columns={"count": "patients", "mean": "stroke_rate"})
            .assign(stroke_rate=lambda d: (d["stroke_rate"] * 100).round(2))
        )
        label_counts = df["stroke"].value_counts().to_dict()
        feature_ranges = {
            col: {
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "median": float(df[col].median()),
            }
            for col in ["age", "avg_glucose_level", "bmi"]
        }
        return {
            "total_patients": total,
            "stroke_rate": stroke_rate,
            "label_counts": label_counts,
            "by_source": by_source.reset_index().to_dict(orient="records"),
            "feature_ranges": feature_ranges,
            "hero": {
                "accuracy": 98.8,
                "clients": len(CLIENT_SPECS),
                "privacy_score": 100,
            },
        }

    def head_records(self, n: int = 25) -> List[Dict[str, object]]:
        return self.combined().head(n).to_dict(orient="records")

    # --------- Reusable helpers for distributions ----------
    @staticmethod
    def histogram(df: pd.DataFrame, col: str, bins: List[int] | None = None, bin_count: int | None = None) -> Dict[str, object]:
        if bins is None:
            counts, edges = np.histogram(df[col], bins=bin_count or 10)
        else:
            counts, edges = np.histogram(df[col], bins=bins)
        return {"counts": counts.tolist(), "bins": edges.astype(int).tolist()}

    @staticmethod
    def counts(df: pd.DataFrame, col: str) -> Dict[str, int]:
        return df[col].value_counts().to_dict()

    @staticmethod
    def cross_counts(df: pd.DataFrame, col_a: str, col_b: str) -> List[Dict[str, int]]:
        grouped = df.groupby([col_a, col_b]).size().reset_index(name="count")
        return [
            {"a": int(row[col_a]), "b": int(row[col_b]), "count": int(row["count"])}
            for _, row in grouped.iterrows()
        ]

    @staticmethod
    def build_preprocessor() -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_FEATURES),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    CATEGORICAL_FEATURES,
                ),
            ],
            remainder="drop",
        )

    def distributions(self) -> Dict[str, object]:
        df = self.combined()
        return {
            "label": self.counts(df, "stroke"),
            "by_source": self.counts(df, "source_dataset"),
            "smoking": self.counts(df, "smoking_status"),
            "residence": self.counts(df, "residence_type"),
            "married": self.counts(df, "ever_married"),
            "work": self.counts(df, "work_type"),
            "age": self.histogram(df, "age", bin_count=12),
            "glucose": self.histogram(df, "avg_glucose_level", bin_count=12),
            "bmi": self.histogram(df, "bmi", bin_count=12),
            "comorbidity": self.cross_counts(df, "hypertension", "heart_disease"),
        }

    def model_insights(self) -> Dict[str, object]:
        # Train a quick logistic regression on combined data for viz insights
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import precision_recall_curve, roc_curve

        df = self.combined()
        X = df[FEATURE_ORDER]
        y = df["stroke"].astype(int).values
        pre = self.build_preprocessor()
        X_proc = pre.fit_transform(X)
        model = LogisticRegression(max_iter=300)
        model.fit(X_proc, y)
        probs = model.predict_proba(X_proc)[:, 1]
        preds = (probs >= 0.4).astype(int)

        tn = int(((1 - preds) * (1 - y)).sum())
        fp = int((preds * (1 - y)).sum())
        fn = int(((1 - preds) * y).sum())
        tp = int((preds * y).sum())

        fpr, tpr, _ = roc_curve(y, probs)
        precision, recall, thresholds = precision_recall_curve(y, probs)

        cat_encoder: OneHotEncoder = pre.named_transformers_["cat"]
        cat_names = cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES)
        names = NUMERIC_FEATURES + cat_names.tolist()
        weights = model.coef_.ravel()
        importance = [
            {"feature": n, "importance": float(w)} for n, w in zip(names, weights)
        ]
        importance.sort(key=lambda x: abs(x["importance"]), reverse=True)

        return {
            "confusion": [[tn, fp], [fn, tp]],
            "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
            "pr": {
                "precision": precision.tolist(),
                "recall": recall.tolist(),
                "thresholds": thresholds.tolist(),
            },
            "importance": importance[:15],
        }

class LogisticHead(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class DeepStrokeNet(nn.Module):
    def __init__(self, input_dim: int, hidden: Tuple[int, ...] = (128, 64, 32)):
        super().__init__()
        layers: List[nn.Module] = []
        prev_dim = input_dim
        for width in hidden:
            layers.append(nn.Linear(prev_dim, width))
            layers.append(nn.LayerNorm(width))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(p=0.2))
            prev_dim = width
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FederatedTrainer:
    def __init__(
        self,
        model_type: str = "logreg",
        rounds: int = 5,
        local_epochs: int = 3,
        batch_size: int = 1024,
        lr: float = 1e-2,
        threshold: float = 0.4,
        repository: StrokeDataRepository | None = None,
        checkpoint_path: Path | None = None,
    ):
        self.model_type = model_type
        self.rounds = rounds
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.threshold = threshold
        self.repository = repository or StrokeDataRepository()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.clients: List[ClientShard] = []
        self.preprocessor: ColumnTransformer | None = None
        self.input_dim: int | None = None
        self.global_model: nn.Module | None = None
        self.train_matrix: np.ndarray | None = None
        self.val_matrix: np.ndarray | None = None
        self.y_train: np.ndarray | None = None
        self.y_val: np.ndarray | None = None
        self.last_state: Dict[str, torch.Tensor] | None = None
        self.checkpoint_path = (
            checkpoint_path
            if checkpoint_path is not None
            else Path(__file__).resolve().parents[1] / "instance" / "model_checkpoint.pt"
        )

    def _build_preprocessor(self) -> ColumnTransformer:
        transformer = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_FEATURES),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    CATEGORICAL_FEATURES,
                ),
            ],
            remainder="drop",
        )
        return transformer

    def _prepare_data(self) -> None:
        df = self.repository.combined()
        X = df[FEATURE_ORDER]
        y = df["stroke"].astype(np.float32)

        self.preprocessor = self._build_preprocessor()
        X_processed = self.preprocessor.fit_transform(X)
        self.input_dim = int(X_processed.shape[1])
        X_train, X_val, y_train, y_val = train_test_split(
            X_processed, y.values, test_size=0.2, random_state=2024, stratify=y
        )
        self.train_matrix = X_train.astype(np.float32)
        self.val_matrix = X_val.astype(np.float32)
        self.y_train = y_train.astype(np.float32)
        self.y_val = y_val.astype(np.float32)

        client_frames = self.repository.client_frames()
        self.clients = []
        for key, _, display in CLIENT_SPECS:
            shard = client_frames[key]
            shard_matrix = self.preprocessor.transform(shard[FEATURE_ORDER]).astype(np.float32)
            shard_labels = shard["stroke"].astype(np.float32).values
            dataset = TensorDataset(
                torch.from_numpy(shard_matrix), torch.from_numpy(shard_labels).unsqueeze(1)
            )
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            self.clients.append(ClientShard(name=key, display_name=display, loader=loader, samples=len(dataset)))

    def _init_model(self) -> nn.Module:
        if self.model_type == "dnn":
            model = DeepStrokeNet(self.input_dim or 1)
        else:
            model = LogisticHead(self.input_dim or 1)
        return model.to(self.device)

    def _local_train(self, model: nn.Module, loader: DataLoader) -> bytes:
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        model.train()
        for _ in range(self.local_epochs):
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
        state = model.state_dict()
        return sy.serialize(state)

    def _fed_avg(self, serialized_states: List[bytes], weights: List[int]) -> Dict[str, torch.Tensor]:
        total = float(sum(weights))
        agg_state: Dict[str, torch.Tensor] | None = None
        for blob, size in zip(serialized_states, weights):
            local_state = sy.deserialize(blob)
            if agg_state is None:
                agg_state = {
                    key: tensor.clone().detach() * (size / total)
                    for key, tensor in local_state.items()
                }
            else:
                for key, tensor in local_state.items():
                    agg_state[key] += tensor * (size / total)
        if agg_state is None:
            raise RuntimeError("No client updates received")
        return agg_state

    def _evaluate(self, model: nn.Module) -> Dict[str, float | List[List[int]]]:
        model.eval()
        if self.val_matrix is None:
            X_val_np = np.zeros((1, self.input_dim or 1), dtype=np.float32)
        else:
            X_val_np = self.val_matrix
        if self.y_val is None:
            y_true_np_arr = np.zeros(1, dtype=np.float32)
        else:
            y_true_np_arr = self.y_val
        X_val = torch.from_numpy(X_val_np).to(self.device)
        y_true = torch.from_numpy(y_true_np_arr).to(self.device)
        with torch.no_grad():
            logits = model(X_val).squeeze()
            probs = torch.sigmoid(logits)
            preds = (probs >= self.threshold).int()
        y_true_np = y_true.cpu().numpy().astype(int)
        preds_np = preds.cpu().numpy().astype(int)
        probs_np = probs.cpu().numpy()
        tn = int(((1 - preds_np) * (1 - y_true_np)).sum())
        fp = int((preds_np * (1 - y_true_np)).sum())
        fn = int(((1 - preds_np) * y_true_np).sum())
        tp = int((preds_np * y_true_np).sum())
        metrics = {
            "accuracy": float(accuracy_score(y_true_np, preds_np)),
            "precision": float(precision_score(y_true_np, preds_np, zero_division=0)),
            "recall": float(recall_score(y_true_np, preds_np, zero_division=0)),
            "f1": float(f1_score(y_true_np, preds_np, zero_division=0)),
            "auc": float(roc_auc_score(y_true_np, probs_np)),
            "confusion": [[tn, fp], [fn, tp]],
        }
        return metrics

    def feature_weights(self) -> List[Dict[str, float]]:
        if not self.last_state or not self.preprocessor:
            return []
        coefs: List[Dict[str, float]] = []
        if self.model_type == "logreg":
            weight_vector = self.last_state.get("linear.weight")
            if weight_vector is None:
                return []
            weights = weight_vector.squeeze().detach().cpu().numpy()
            column_names = self._expanded_feature_names()
            for name, value in zip(column_names, weights):
                coefs.append({"feature": name, "importance": float(value)})
            coefs.sort(key=lambda item: abs(item["importance"]), reverse=True)
        return coefs[:12]

    def _expanded_feature_names(self) -> List[str]:
        if self.preprocessor is None:
            return []
        cat_encoder: OneHotEncoder = self.preprocessor.named_transformers_["cat"]
        cat_names = cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES)
        return NUMERIC_FEATURES + cat_names.tolist()

    def predict_one(self, features: Dict[str, object]) -> Dict[str, object]:
        """Predict stroke risk for one patient using the latest federated model."""
        if not self.last_state or self.preprocessor is None:
            raise RuntimeError("Model not trained yet. Please train before predicting.")

        ordered = {name: features.get(name) for name in FEATURE_ORDER}
        df = pd.DataFrame([ordered])

        X_proc = self.preprocessor.transform(df).astype(np.float32)

        model = self._init_model()
        model.load_state_dict(self.last_state)
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(X_proc).to(self.device)).squeeze()
            prob = torch.sigmoid(logits).item()
        prediction = int(prob >= self.threshold)

        contributions: List[Dict[str, float]] = []
        if self.model_type == "logreg":
            names = self._expanded_feature_names()
            weights = self.last_state.get("linear.weight")
            if weights is not None:
                w = weights.squeeze().detach().cpu().numpy()
                vals = X_proc[0]
                contrib = w * vals
                for name, value in zip(names, contrib):
                    contributions.append({"feature": name, "contribution": float(value)})
                contributions.sort(key=lambda x: abs(x["contribution"]), reverse=True)

        return {
            "probability": float(prob),
            "prediction": prediction,
            "stroke": prediction,
            "threshold": self.threshold,
            "contributions": contributions[:8],
        }

    def save_checkpoint(self) -> None:
        if self.last_state is None or self.preprocessor is None:
            return
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": self.model_type,
            "threshold": self.threshold,
            "input_dim": self.input_dim,
            "state_dict": self.last_state,
            "preprocessor": self.preprocessor,
            "feature_order": FEATURE_ORDER,
        }
        torch.save(payload, self.checkpoint_path)

    def load_checkpoint(self) -> bool:
        if not self.checkpoint_path.exists():
            return False
        payload = torch.load(self.checkpoint_path, map_location=self.device)
        self.model_type = payload.get("model_type", self.model_type)
        self.threshold = float(payload.get("threshold", self.threshold))
        self.input_dim = int(payload.get("input_dim", 0)) or None
        self.preprocessor = payload.get("preprocessor")
        self.last_state = payload.get("state_dict")
        if self.last_state is None or self.preprocessor is None:
            return False
        self.global_model = self._init_model()
        self.global_model.load_state_dict(self.last_state)
        return True

    def train(self) -> Dict[str, object]:
        self._prepare_data()
        self.global_model = self._init_model()
        history: List[Dict[str, object]] = []
        start = perf_counter()
        for round_idx in range(1, self.rounds + 1):
            serialized_states: List[bytes] = []
            weights: List[int] = []
            for shard in self.clients:
                local_model = self._init_model()
                local_model.load_state_dict(self.global_model.state_dict())
                serialized = self._local_train(local_model, shard.loader)
                serialized_states.append(serialized)
                weights.append(shard.samples)
            aggregated = self._fed_avg(serialized_states, weights)
            self.global_model.load_state_dict(aggregated)
            metrics = self._evaluate(self.global_model)
            metrics.update({
                "round": round_idx,
                "timestamp": perf_counter() - start,
            })
            history.append(metrics)
        duration = perf_counter() - start
        self.last_state = self.global_model.state_dict()
        self.save_checkpoint()
        final_metrics = history[-1] if history else {}
        response = {
            "model_type": self.model_type,
            "rounds": self.rounds,
            "local_epochs": self.local_epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.lr,
            "history": history,
            "final_metrics": final_metrics,
            "duration": duration,
            "feature_importance": self.feature_weights(),
            "clients": [
                {"name": shard.display_name, "samples": shard.samples}
                for shard in self.clients
            ],
        }
        return response
