"""Ensemble members behind one interface: fit on a frame, return [N, n_models] probabilities.

    ngram_linear  sparse n-gram views (plain + topic-masked)  -> linear classifier
    dense         cached dense features (stylometry, LM stats) -> LightGBM or linear classifier
    neural        fine-tuned transformer making the two-step decision, on either pathway:
                  `head: fixed` (pooled features -> fixed provider/model head) or
                  `head: reader` (questions and options written into the input, one score read per option)
"""

from __future__ import annotations

import inspect
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from ntl.data import class_balanced_weights
from ntl.features.ngrams import NgramViews
from ntl.features.store import FeatureStore
from ntl.taxonomy import Taxonomy


def _full_proba(clf, X, n_classes: int) -> np.ndarray:
    """Probabilities in taxonomy column order, even if a fold never saw some class."""
    if hasattr(clf, "predict_proba"):
        p = clf.predict_proba(X)
    else:  # margin classifiers: softmax over decision scores
        z = clf.decision_function(X)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    out = np.zeros((p.shape[0], n_classes), dtype=np.float32)
    out[:, np.asarray(clf.classes_, dtype=int)] = p
    return out / out.sum(1, keepdims=True).clip(min=1e-12)


def logistic_regression(C: float, max_iter: int = 3000) -> LogisticRegression:
    """scikit-learn 1.10 renamed `C` to `alpha` (= 1/C); configs keep the familiar `C`."""
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / C, max_iter=max_iter)
    return LogisticRegression(C=C, max_iter=max_iter)


def _linear_clf(cfg: dict, seed: int):
    kind = cfg.get("kind", "lr")
    if kind == "lr":
        return logistic_regression(float(cfg.get("C", 10.0)), int(cfg.get("max_iter", 3000)))
    if kind == "sgd":  # scales to pools of hundreds of thousands of passages
        return SGDClassifier(loss="log_loss", alpha=float(cfg.get("alpha", 2e-6)),
                             max_iter=int(cfg.get("max_iter", 40)), tol=1e-4, random_state=seed, n_jobs=-1)
    if kind == "svc":
        return LinearSVC(C=float(cfg.get("C", 0.5)), random_state=seed)
    raise ValueError(f"unknown linear classifier kind {kind!r}")


class Member:
    def __init__(self, name: str, mcfg: dict, tax: Taxonomy, store: FeatureStore, seed: int):
        self.name, self.mcfg, self.tax, self.store, self.seed = name, mcfg, tax, store, seed

    def fit(self, fit_df: pd.DataFrame, val_df: pd.DataFrame | None = None, init: dict | None = None) -> None:
        raise NotImplementedError

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    def load(self, path: Path) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class NgramLinearMember(Member):
    def fit(self, fit_df, val_df=None, init=None):
        self.views = NgramViews(self.mcfg["views"])
        X = self.views.fit_transform(fit_df["text"].tolist())
        self.clf = _linear_clf(self.mcfg.get("clf", {}), self.seed)
        self.clf.fit(X, fit_df["y"].to_numpy(), sample_weight=class_balanced_weights(fit_df, self.tax.n_models))

    def predict_proba(self, df):
        return _full_proba(self.clf, self.views.transform(df["text"].tolist()), self.tax.n_models)

    def save(self, path):
        joblib.dump({"views": self.views, "clf": self.clf}, path / "model.joblib", compress=3)

    def load(self, path):
        blob = joblib.load(path / "model.joblib")
        self.views, self.clf = blob["views"], blob["clf"]


class DenseMember(Member):
    """Cached dense features into LightGBM (`clf.kind: gbm`) or a scaled linear model."""

    def _X(self, df):
        return self.store.concat(self.mcfg["features"], df["text"].tolist())

    def fit(self, fit_df, val_df=None, init=None):
        clf_cfg = dict(self.mcfg.get("clf", {}))
        kind = clf_cfg.pop("kind", "gbm")
        if kind == "gbm":
            from lightgbm import LGBMClassifier

            params = dict(objective="multiclass", n_estimators=600, learning_rate=0.03, num_leaves=15,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.4, min_child_samples=10,
                          reg_lambda=1.0, verbose=-1, random_state=self.seed, n_jobs=4)
            params.update(clf_cfg)
            self.clf = LGBMClassifier(**params)
            fit_kwargs = {"sample_weight": class_balanced_weights(fit_df, self.tax.n_models)}
        else:
            steps = [StandardScaler()]
            if clf_cfg.get("pca"):
                steps.append(PCA(n_components=int(clf_cfg.pop("pca")), random_state=self.seed))
            clf_cfg["kind"] = kind
            steps.append(_linear_clf(clf_cfg, self.seed))
            self.clf = make_pipeline(*steps)
            final = self.clf.steps[-1][0]
            fit_kwargs = {f"{final}__sample_weight": class_balanced_weights(fit_df, self.tax.n_models)}
        self.clf.fit(self._X(fit_df), fit_df["y"].to_numpy(), **fit_kwargs)

    def predict_proba(self, df):
        return _full_proba(self.clf, self._X(df), self.tax.n_models)

    def save(self, path):
        joblib.dump(self.clf, path / "model.joblib", compress=3)

    def load(self, path):
        self.clf = joblib.load(path / "model.joblib")


class NeuralMember(Member):
    """Fine-tuned transformer. `init` carries weights from pool pre-training into each fold."""

    last_steps: dict | None = None

    def _style(self, df):
        names = self.mcfg.get("style_features")
        return self.store.concat(names, df["text"].tolist()) if names else None

    def _trainer(self, style_dim: int):
        from ntl.models.neural import NeuralTrainer

        self.store.release()  # the reference LM and the fine-tuned model should not share GPU memory
        return NeuralTrainer(self.mcfg, self.tax, style_dim, self.seed)

    def fit(self, fit_df, val_df=None, init=None, epochs=None, lr=None, desc=None):
        style = self._style(fit_df)
        self.trainer = self._trainer(0 if style is None else style.shape[1])
        if init is not None:
            self.trainer.load_state(init)
        has_val = val_df is not None and len(val_df) > 0
        self.best = self.trainer.fit(
            fit_df["text"].tolist(), fit_df["y"].to_numpy(), class_balanced_weights(fit_df, self.tax.n_models),
            val_df["text"].tolist() if has_val else None, val_df["y"].to_numpy() if has_val else None,
            style, self._style(val_df) if has_val else None, epochs=epochs, lr=lr, desc=desc or self.name,
        )

    def predict_proba(self, df):
        probs = self.trainer.predict_proba(df["text"].tolist(), self._style(df))
        self.last_steps = self.trainer.last_steps  # the two decisions behind `probs`, for diagnostics
        return probs

    def state(self) -> dict:
        return self.trainer.state()

    def save(self, path):
        torch.save(self.trainer.state(), path / "model.pt")

    def load(self, path):
        state = torch.load(path / "model.pt", map_location="cpu", weights_only=False)
        style_dim = 0 if state.get("style_mean") is None else state["style_mean"].shape[1]
        self.trainer = self._trainer(style_dim)
        self.trainer.load_state(state)

    def close(self):
        if getattr(self, "trainer", None) is not None:
            self.trainer.close()
            self.trainer = None


MEMBER_TYPES = {"ngram_linear": NgramLinearMember, "dense": DenseMember, "neural": NeuralMember}


def build_member(name: str, mcfg: dict, tax: Taxonomy, store: FeatureStore, seed: int) -> Member:
    try:
        cls = MEMBER_TYPES[mcfg["type"]]
    except KeyError:
        raise ValueError(f"member {name!r}: unknown type {mcfg.get('type')!r}") from None
    return cls(name, mcfg, tax, store, seed)
