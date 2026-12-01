"""Small public analysis helpers; NumPy is the only nonstandard dependency.

Example, using records already released by the lab::

    from scitmax.analysis_tools import feature_matrix, fit_ridge, predict

    candidates = public["candidates"]
    by_id = {candidate["id"]: candidate for candidate in candidates}
    names = public["context"]["feature_names"]
    records = [r for r in acquired_observations if r["assay_id"] == assay_id]
    X = feature_matrix([by_id[r["candidate_id"]] for r in records], names)
    model = fit_ridge(X, [r["value"] for r in records], alpha=1.0)
    means, model_se = predict(model, feature_matrix(candidates, names))

Fit different assays separately; their units and scientific contexts need not
be interchangeable. This module does not read files, outcomes, source packs,
family code, or lab state and does not choose or request experiments.

By default, feature columns are centered and scaled, an unpenalized intercept
is fitted, and alpha penalizes coefficients in that standardized coordinate
system. SVD avoids forming or inverting the normal-equations matrix. alpha=0
supports ordinary least squares only when all feature directions are identified.

The returned standard errors describe uncertainty in the *conditional linear
model mean*: residual variance times the regularized coefficient covariance,
plus intercept uncertainty. They omit new-observation noise. With alpha>0 this
is a Gaussian-prior/ridge approximation, conditional on the chosen features,
alpha, noise estimate and model specification. It is NOT a calibrated biological
confidence interval, an experimental replicate standard error, or a guarantee
of coverage under model misspecification. Ridge residual-variance estimation is
approximate and can be optimistic. Supply noise_variance when an appropriate
external model-error variance is known; it must be in squared endpoint units.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np


def _numeric_array(value, name: str, ndim: int) -> np.ndarray:
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a rectangular numeric array") from exc
    if array.ndim != ndim or array.dtype.kind not in "iuf" or any(size == 0 for size in array.shape):
        raise ValueError(f"{name} must be a nonempty {ndim}-dimensional real numeric array")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite numbers only")
    return array


def _nonnegative_number(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value)


def feature_matrix(candidates: Sequence[Mapping], feature_names: Sequence[str]) -> np.ndarray:
    """Return rows in candidate order and columns in the explicitly given order.

    Only the selected numeric ``candidate['features']`` values are accessed;
    metadata, IDs, sequences and any unrelated fields are ignored. A feature
    subset is allowed, but missing, duplicate or nonnumeric columns are errors.
    """
    if isinstance(feature_names, (str, bytes)) or not feature_names:
        raise ValueError("feature_names must be a nonempty sequence of names")
    names = list(feature_names)
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Feature names must be unique nonempty strings")
    if isinstance(candidates, (str, bytes)) or not candidates:
        raise ValueError("At least one candidate is required")
    rows = []
    for candidate in candidates:
        features = candidate.get("features") if isinstance(candidate, Mapping) else None
        if not isinstance(features, Mapping) or any(name not in features for name in names):
            raise ValueError("Every candidate must contain every requested feature")
        values = [features[name] for name in names]
        if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) for value in values):
            raise ValueError("Features must be real numbers, not booleans or numeric strings")
        rows.append(values)
    return _numeric_array(rows, "features", 2)


@dataclass(frozen=True)
class RidgeModel:
    """Fitted public-data model; coefficients are expressed in original units."""

    coefficients: np.ndarray
    intercept: float
    alpha: float
    rank: int
    effective_degrees_of_freedom: float
    residual_variance: float | None
    n_samples: int
    n_features: int
    feature_center: np.ndarray
    feature_scale: np.ndarray
    _right_vectors: np.ndarray
    _singular_values: np.ndarray
    _fit_intercept: bool

    def predict(self, X, *, return_std: bool = False):
        """Predict means, optionally returning the conditional model standard error."""
        return predict(self, X, return_std=return_std)


def fit_ridge(X, y, alpha: float = 1.0, *, fit_intercept: bool = True,
              standardize: bool = True, noise_variance: float | None = None) -> RidgeModel:
    """Fit finite two-dimensional X and one-dimensional y using an SVD.

    y and predictions have the caller's original endpoint unit. Constant
    features are allowed with positive alpha. Unregularized rank-deficient
    fits are rejected rather than assigning unsupported feature coefficients.
    If residual variance cannot be estimated, mean predictions remain usable;
    standard errors require an explicitly supplied noise_variance.
    """
    X = _numeric_array(X, "X", 2)
    y = _numeric_array(y, "y", 1)
    if X.shape[0] != y.shape[0]:
        raise ValueError("X rows and y values must have the same count")
    if type(fit_intercept) is not bool or type(standardize) is not bool:
        raise ValueError("fit_intercept and standardize must be booleans")
    alpha = _nonnegative_number(alpha, "alpha")
    if noise_variance is not None:
        noise_variance = _nonnegative_number(noise_variance, "noise_variance")
    n, p = X.shape
    center = X.mean(axis=0) if fit_intercept else np.zeros(p)
    centered = X - center
    scale = np.sqrt(np.mean(centered * centered, axis=0)) if standardize else np.ones(p)
    scale = np.where(scale > 0, scale, 1.0)
    Z = centered / scale
    y_center = float(y.mean()) if fit_intercept else 0.0
    if not np.isfinite(Z).all() or not np.isfinite(scale).all() or not math.isfinite(y_center):
        raise ValueError("Input magnitudes exceed the stable floating-point scaling range")
    try:
        U, singular, Vt = np.linalg.svd(Z, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("The feature decomposition did not converge") from exc
    tolerance = np.finfo(float).eps * max(Z.shape) * (singular[0] if singular.size else 1.0)
    rank = int(np.count_nonzero(singular > tolerance))
    if alpha == 0 and rank < p:
        raise ValueError("alpha=0 requires full feature rank; use positive regularization for collinear or underdetermined features")
    denominator = singular * singular + alpha
    factors = singular / denominator
    standardized_coefficients = Vt.T @ (factors * (U.T @ (y - y_center)))
    coefficients = standardized_coefficients / scale
    intercept = y_center - float(center @ coefficients)
    fitted = X @ coefficients + intercept
    effective_df = float(np.sum(singular * singular / denominator)) + float(fit_intercept)
    residual_df = n - effective_df
    if noise_variance is None and residual_df > max(1e-10, np.finfo(float).eps * n):
        residual = y - fitted
        noise_variance = float(residual @ residual / residual_df)
    if not np.isfinite(coefficients).all() or not math.isfinite(intercept) or (noise_variance is not None and not math.isfinite(noise_variance)):
        raise ValueError("Model magnitudes exceed the stable floating-point range")
    return RidgeModel(coefficients, intercept, alpha, rank, effective_df, noise_variance,
                      n, p, center, scale, Vt, singular, fit_intercept)


def predict(model: RidgeModel, X, *, return_std: bool = True):
    """Return ``(mean, conditional_model_se)`` by default; never query a lab.

    ``return_std=False`` returns only the mean. Standard errors use a ridge
    Gaussian-prior covariance, including unresolved feature directions for
    positive alpha, rather than silently reporting zero uncertainty there.
    They are not automatically calibrated for the scientific assay or domain.
    """
    if not isinstance(model, RidgeModel):
        raise ValueError("model must be returned by fit_ridge")
    X = _numeric_array(X, "X", 2)
    if X.shape[1] != model.n_features:
        raise ValueError(f"Expected {model.n_features} feature columns, got {X.shape[1]}")
    means = X @ model.coefficients + model.intercept
    if not np.isfinite(means).all():
        raise ValueError("Predictions exceed the finite floating-point range")
    if not return_std:
        return means
    if model.residual_variance is None:
        raise ValueError("Residual variance is not estimable; fit with explicit noise_variance or request return_std=False")
    Z = (X - model.feature_center) / model.feature_scale
    projected = Z @ model._right_vectors.T
    denominator = model._singular_values ** 2 + model.alpha
    leverage = np.sum(projected * projected / denominator, axis=1)
    if model.alpha > 0 and model._right_vectors.shape[0] < model.n_features:
        unrepresented = np.maximum(0.0, np.sum(Z * Z, axis=1) - np.sum(projected * projected, axis=1))
        leverage += unrepresented / model.alpha
    if model._fit_intercept:
        leverage += 1.0 / model.n_samples
    errors = np.sqrt(np.maximum(0.0, model.residual_variance * leverage))
    if not np.isfinite(errors).all():
        raise ValueError("Uncertainty exceeds the finite floating-point range; review feature scale and regularization")
    return means, errors


def pairwise_hamming(sequences: Sequence[str], *, normalized: bool = False) -> np.ndarray:
    """Compute aligned-sequence Hamming distances, not edit or homology distance.

    All sequences must have identical, nonzero lengths. No alignment, sequence
    interpretation, biological similarity claim, or outcome lookup is performed.
    ``normalized=True`` divides the mismatch counts by the alignment length.
    """
    if isinstance(sequences, (str, bytes)) or not sequences:
        raise ValueError("Provide a nonempty sequence of aligned sequence strings")
    if any(not isinstance(sequence, str) or not sequence for sequence in sequences):
        raise ValueError("Every sequence must be a nonempty string")
    lengths = {len(sequence) for sequence in sequences}
    if len(lengths) != 1:
        raise ValueError("Hamming distance requires equal aligned sequence lengths")
    if type(normalized) is not bool:
        raise ValueError("normalized must be a boolean")
    characters = np.array([list(sequence) for sequence in sequences], dtype="U1")
    distances = np.empty((len(sequences), len(sequences)), dtype=np.int64)
    # Avoid allocating a candidates-by-candidates-by-sequence-length tensor.
    for i in range(len(sequences)):
        distances[i] = np.count_nonzero(characters != characters[i], axis=1)
    return distances / lengths.pop() if normalized else distances
