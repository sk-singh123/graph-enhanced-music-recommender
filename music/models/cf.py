"""Collaborative-filtering models that score every song from a seed basket.

All three expose ``score(positions) -> np.ndarray`` over bundle positions so the
same evaluation harness and API adapter serve them. Serving needs only NumPy:
``implicit`` is a training-time dependency.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse


@dataclass
class ALSModel:
    """Implicit-feedback matrix factorisation (Hu, Koren & Volinsky 2008).

    Anonymous listeners are folded in with the exact ALS user update used by the
    ``implicit`` library (confidence c = α·r), so a new basket needs no
    retraining: u = (YᵀY + Σ (c−1)·yyᵀ + λI)⁻¹ Σ c·y.
    """
    item_factors: np.ndarray   # songs × k (zeros for songs without history)
    regularization: float
    alpha: float
    gram: np.ndarray | None = None

    def __post_init__(self):
        if self.gram is None:
            self.gram = self.item_factors.T @ self.item_factors

    @classmethod
    def fit(cls, matrix: sparse.csr_matrix, factors=64, regularization=.05, alpha=10., iterations=15, seed=0) -> ALSModel:
        from implicit.cpu.als import AlternatingLeastSquares
        model = AlternatingLeastSquares(factors=factors, regularization=regularization, alpha=alpha, iterations=iterations,
                                        random_state=seed, calculate_training_loss=False)
        model.fit(matrix, show_progress=False)
        return cls(np.asarray(model.item_factors, dtype=np.float32), regularization, alpha)

    def user_vector(self, positions, confidence=1.0):
        Y = self.item_factors[positions].astype(np.float64)
        c = self.alpha * confidence
        A = self.gram.astype(np.float64) + (c - 1) * (Y.T @ Y) + self.regularization * np.eye(Y.shape[1])
        b = c * Y.sum(axis=0)
        return np.linalg.solve(A, b)

    def score(self, positions) -> np.ndarray:
        return self.item_factors @ self.user_vector(positions).astype(np.float32)

    def save(self, path: Path):
        np.savez_compressed(path, item_factors=self.item_factors, regularization=self.regularization, alpha=self.alpha)

    @classmethod
    def load(cls, path: Path) -> ALSModel:
        data = np.load(path)
        return cls(data['item_factors'], float(data['regularization']), float(data['alpha']))


@dataclass
class BPRModel:
    """Bayesian Personalised Ranking; a basket is the mean of its songs' vectors."""
    item_factors: np.ndarray   # songs × (k+1); the last column is implicit's item bias

    @classmethod
    def fit(cls, binary: sparse.csr_matrix, factors=64, learning_rate=.05, regularization=.01, iterations=60, seed=0) -> BPRModel:
        from implicit.cpu.bpr import BayesianPersonalizedRanking
        model = BayesianPersonalizedRanking(factors=factors, learning_rate=learning_rate, regularization=regularization,
                                            iterations=iterations, random_state=seed)
        model.fit(binary, show_progress=False)
        return cls(np.asarray(model.item_factors, dtype=np.float32))

    def score(self, positions) -> np.ndarray:
        user = self.item_factors[positions, :-1].mean(axis=0)
        return self.item_factors[:, :-1] @ user + self.item_factors[:, -1]

    def save(self, path: Path):
        np.savez_compressed(path, item_factors=self.item_factors)

    @classmethod
    def load(cls, path: Path) -> BPRModel:
        return cls(np.load(path)['item_factors'])


@dataclass
class EASEModel:
    """EASE^R (Steck 2019): a closed-form item-item model, B = I − P/diag(P).

    Fitted on the most-listened songs (memory is items²). Each row is truncated
    to its strongest ``keep`` weights for serving; evaluation uses the same
    truncated model that is served.
    """
    weights: sparse.csr_matrix  # songs × songs (only modelled rows/cols non-zero)
    items_modelled: int
    regularization: float
    fit_seconds: float = 0.0

    @classmethod
    def fit(cls, binary: sparse.csr_matrix, max_items=20000, regularization=500., keep=200) -> EASEModel:
        import scipy.linalg
        listeners = np.asarray(binary.sum(axis=0)).ravel()
        chosen = np.sort(np.argsort(-listeners, kind='stable')[:max_items])
        X = binary[:, chosen].astype(np.float32)
        started = time.perf_counter()
        G = (X.T @ X).toarray().astype(np.float32)
        G[np.diag_indices_from(G)] += regularization
        P = scipy.linalg.inv(G, overwrite_a=True, check_finite=False)
        del G
        diag = np.diag(P).copy()
        P /= -diag[None, :]          # B = −P / diag(P) column-wise, zero diagonal
        np.fill_diagonal(P, 0)
        rows, cols, vals = [], [], []
        keep = min(keep, P.shape[0] - 1)  # small catalogues have fewer songs than the truncation size
        for i in range(P.shape[0]):
            row = P[i]
            top = np.argpartition(-row, keep - 1)[:keep]
            top = top[row[top] > 0]
            rows.append(np.full(len(top), chosen[i])); cols.append(chosen[top]); vals.append(row[top])
        del P
        weights = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                    shape=(binary.shape[1], binary.shape[1]), dtype=np.float32)
        model = cls(weights, len(chosen), regularization)
        model.fit_seconds = time.perf_counter() - started
        return model

    def score(self, positions) -> np.ndarray:
        return np.asarray(self.weights[positions].sum(axis=0)).ravel()

    def save(self, path: Path):
        np.savez_compressed(path, data=self.weights.data, indices=self.weights.indices, indptr=self.weights.indptr,
                            shape=self.weights.shape, items_modelled=self.items_modelled, regularization=self.regularization)

    @classmethod
    def load(cls, path: Path) -> EASEModel:
        d = np.load(path)
        return cls(sparse.csr_matrix((d['data'], d['indices'], d['indptr']), shape=tuple(d['shape'])),
                   int(d['items_modelled']), float(d['regularization']))
