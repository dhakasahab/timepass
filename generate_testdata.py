import os
import csv
import random
from typing import List, Tuple, Any, Dict

import numpy as np
import pandas as pd

import app


def ensure_dir(path: str) -> None:
	if not os.path.exists(path):
		os.makedirs(path)


def sample_rows(n_rows: int, n_features: int, seed: int) -> np.ndarray:
	rng = np.random.default_rng(seed)
	# Generate values centered around 0 with small variance
	return rng.normal(loc=0.0, scale=1.0, size=(n_rows, n_features))


def inject_anomalies(X: np.ndarray, feature_names: List[str], scaler: Any, seed: int, count: int) -> np.ndarray:
	rng = np.random.default_rng(seed)
	rows = X.copy()
	# Choose columns that typically indicate faults/anomalies to spike
	interesting_cols = [i for i, c in enumerate(feature_names) if any(k in c for k in ["_kurt", "_skew", "fft_high_energy", "hilbert_amp_std"])]
	if not interesting_cols:
		interesting_cols = list(range(min(10, rows.shape[1])))

	mu = None
	sigma = None
	if hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
		mu = np.asarray(getattr(scaler, "mean_"))
		sigma = np.asarray(getattr(scaler, "scale_"))
		sigma = np.where(sigma == 0, 1.0, sigma)

	row_idxs = rng.choice(rows.shape[0], size=min(count, rows.shape[0]), replace=False)
	for r in row_idxs:
		# pick a subset of columns to spike for this row
		k = max(3, int(0.05 * len(interesting_cols)))
		col_idxs = rng.choice(interesting_cols, size=min(k, len(interesting_cols)), replace=False)
		for j in col_idxs:
			# spike by +8 sigma (or +8 std if mu/sigma unknown)
			if mu is not None and sigma is not None and j < len(mu) and j < len(sigma):
				rows[r, j] = mu[j] + 8.0 * sigma[j]
			else:
				rows[r, j] = rows[r, j] + 8.0
	return rows


def main() -> None:
	models_dir = os.path.join(os.path.dirname(__file__), "ml_models")
	scaler, models = app.load_artifacts(models_dir)
	feature_names, n_features = app.discover_feature_schema(scaler, models)

	out_dir = os.path.join(os.path.dirname(__file__), "testdata")
	ensure_dir(out_dir)

	configs = [
		("small", 5, 7),
		("medium", 25, 11),
		("large", 100, 17),
		("edge", 3, 23),
	]

	for name, n_rows, seed in configs:
		X = sample_rows(n_rows, n_features, seed)
		# Inject anomalies in every test file
		anom_count = max(1, int({
			"small": 2,
			"edge": 1,
			"medium": 8,
			"large": 20,
		}.get(name, max(1, n_rows * 0.1))))
		X = inject_anomalies(X, feature_names, scaler, seed + 101, anom_count)
		df = pd.DataFrame(X, columns=feature_names)
		out_path = os.path.join(out_dir, f"{name}.csv")
		df.to_csv(out_path, index=False)
		print(f"Wrote {out_path} with shape {df.shape}")

	# Also emit a header-only template
	template_path = os.path.join(out_dir, "template.csv")
	pd.DataFrame(columns=feature_names).to_csv(template_path, index=False)
	print(f"Wrote {template_path} (headers only)")


if __name__ == "__main__":
	main()


