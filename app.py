import os
import io
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import sys as _sys
# Compatibility shim for models pickled with different NumPy internals
try:
    if not hasattr(np, "_core") and hasattr(np, "core"):
        _sys.modules["numpy._core"] = np.core
except Exception:
    pass
import pandas as pd
import streamlit as st
import joblib


MODELS_DIR = os.path.join(os.path.dirname(__file__), "ml_models")


@st.cache_resource(show_spinner=False)
def load_artifacts(models_dir: str) -> Tuple[Any, Dict[str, Any]]:

	scaler_path = os.path.join(models_dir, "scaler_ml.joblib")
	model_files = {
		"Support Vector Machine": os.path.join(models_dir, "svm.pkl"),
		"Random Forest": os.path.join(models_dir, "random_forest.pkl"),
		"Gradient Boosting": os.path.join(models_dir, "gradient_boost.pkl"),
	}

	if not os.path.exists(scaler_path):
		raise FileNotFoundError(f"Scaler not found at {scaler_path}")

	scaler = joblib.load(scaler_path, mmap_mode=None)
	models: Dict[str, Any] = {}
	for name, path in model_files.items():
		if os.path.exists(path):
			models[name] = joblib.load(path, mmap_mode=None)
		else:
			st.warning(f"Model file missing: {path}")

	if not models:
		raise FileNotFoundError("No model files found in ml_models/")

	return scaler, models


def discover_feature_schema(scaler: Any, models: Dict[str, Any]) -> Tuple[List[str], int]:

	feature_names: Optional[List[str]] = None
	n_features: Optional[int] = None

	if hasattr(scaler, "feature_names_in_"):
		feature_names = [str(x) for x in list(scaler.feature_names_in_)]
		n_features = len(feature_names)

	if feature_names is None or n_features is None:
		for _name, model in models.items():
			if hasattr(model, "feature_names_in_"):
				feature_names = [str(x) for x in list(model.feature_names_in_)]
				n_features = len(feature_names)
				break

	if n_features is None:
		if hasattr(scaler, "n_features_in_"):
			n_features = int(scaler.n_features_in_)
		elif len(models) > 0:
			any_model = next(iter(models.values()))
			if hasattr(any_model, "n_features_in_"):
				n_features = int(any_model.n_features_in_)

	if n_features is None:
		raise RuntimeError("Unable to infer number of features from scaler/models.")

	if feature_names is None:
		feature_names = [f"feature_{i}" for i in range(n_features)]

	return feature_names, n_features


def coerce_dataframe_to_schema(df: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:

	cols_lower = {c.lower(): c for c in df.columns}
	mapped_cols: List[str] = []
	missing: List[str] = []
	for feat in feature_names:
		if feat in df.columns:
			mapped_cols.append(feat)
		elif feat.lower() in cols_lower:
			mapped_cols.append(cols_lower[feat.lower()])
		else:
			missing.append(feat)

	if missing:
		raise ValueError(
			"Input data is missing required columns: " + ", ".join(missing)
		)

	return df[mapped_cols]


def scale_inputs(scaler: Any, X: np.ndarray, feature_names: List[str]) -> np.ndarray:
	try:
		X_in = X
		if hasattr(scaler, "feature_names_in_"):
			X_in = pd.DataFrame(X, columns=feature_names)
		return scaler.transform(X_in)
	except Exception:
		return X


def predict_with_model(model: Any, X: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
	preds = model.predict(X)
	probs = None
	if hasattr(model, "predict_proba"):
		try:
			probs = model.predict_proba(X)
		except Exception:
			probs = None
	return preds, probs


def infer_positive_class(model: Any) -> Optional[Any]:
	if hasattr(model, "classes_"):
		classes = list(getattr(model, "classes_"))
		if 1 in classes:
			return 1
		if True in classes:
			return True
		return classes[-1] if classes else None
	return None


def compute_prob_of_class(probs: Optional[np.ndarray], model: Any, positive_class: Any) -> Optional[np.ndarray]:
	if probs is None or not hasattr(model, "classes_"):
		return None
	classes = list(getattr(model, "classes_"))
	if positive_class not in classes:
		return None
	idx = classes.index(positive_class)
	return probs[:, idx]


def zscore_deviations(X_raw: np.ndarray, scaler: Any, feature_names: List[str], top_k: int = 5) -> List[str]:
	labels: List[str] = []
	if hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
		mu = np.asarray(getattr(scaler, "mean_"))
		sigma = np.asarray(getattr(scaler, "scale_"))
		# Avoid divide-by-zero
		sigma = np.where(sigma == 0, 1.0, sigma)
		Z = (X_raw - mu) / sigma
		for i in range(Z.shape[0]):
			row = Z[i]
			idxs = np.argsort(np.abs(row))[::-1][:top_k]
			parts = [f"{feature_names[j]} (z={row[j]:.2f})" for j in idxs]
			labels.append(", ".join(parts))
	else:
		labels = [""] * X_raw.shape[0]
	return labels


def model_agnostic_anomaly_score(X_raw: np.ndarray, scaler: Any, feature_names: List[str]) -> np.ndarray:
	# Use max absolute z-score across features as an anomaly score
	if hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
		mu = np.asarray(getattr(scaler, "mean_"))
		sigma = np.asarray(getattr(scaler, "scale_"))
		sigma = np.where(sigma == 0, 1.0, sigma)
		Z = (X_raw - mu) / sigma
		return np.max(np.abs(Z), axis=1)
	# Fallback: L2 norm
	return np.linalg.norm(X_raw, axis=1)


def main() -> None:
	st.set_page_config(page_title="ML Models Inference", page_icon="🤖", layout="wide")
	# Pitch-black theme overrides
	st.markdown(
		"""
		<style>
			/* Background and text */
			.stApp, .stApp header, .stApp footer { background-color: #000000 !important; }
			.stApp, .stMarkdown, .stText, .stCaption, .stDataFrame, .css-zt5igj, .css-1kyxreq { color: #FFFFFF !important; }
			/* Widgets */
			.stButton>button, .stDownloadButton>button { background-color: #111111 !important; color: #FFFFFF !important; border: 1px solid #FFFFFF22; }
			.stButton>button:hover, .stDownloadButton>button:hover { border-color: #FFFFFF88; }
			.stSelectbox, .stTextInput, .stFileUploader { filter: invert(1) hue-rotate(180deg); }
			/* Tables */
			[data-testid="stTable"] td, [data-testid="stTable"] th { color: #FFFFFF !important; background-color: #000000 !important; }
		</style>
		""",
		unsafe_allow_html=True,
	)
	st.markdown("<h2 style='color:#FFFFFF;margin:0 0 0.5rem 0;'>Smart Grid Anomaly Detector</h2>", unsafe_allow_html=True)
	st.caption("Upload CSV → get anomalies only. Uses Random Forest when available.")

	with st.spinner("Loading models and scaler..."):
		scaler, models = load_artifacts(MODELS_DIR)
		feature_names, n_features = discover_feature_schema(scaler, models)

	# Force Random Forest model
	selected_model = None
	if "Random Forest" in models:
		selected_model = models["Random Forest"]
	else:
		st.error("Random Forest model not found in ml_models/. Please add random_forest.pkl")
		return
	use_scaler = True
	positive_class = 1
	threshold = 0.5

	st.subheader("Batch prediction via CSV upload")
	upload = st.file_uploader("Upload CSV with columns matching feature names", type=["csv"]) 
	if upload is not None:
		try:
			df = pd.read_csv(upload)
		except Exception as e:
			st.error(f"Failed to read CSV: {e}")
			return

		st.write("Detected columns:", list(df.columns))
		# Threshold chooser (main UI)
		threshold = st.slider("Probability threshold", min_value=0.05, max_value=0.99, value=0.50, step=0.01)
		try:
			df_ordered = coerce_dataframe_to_schema(df, feature_names)
		except ValueError as e:
			st.error(str(e))
			return

		if st.button("Analyze", use_container_width=True):
			X_raw = df_ordered.values.astype(float)
			X = X_raw
			if use_scaler:
				X = scale_inputs(scaler, X_raw, feature_names)
			preds, probs = predict_with_model(selected_model, X)
			prob_pos = compute_prob_of_class(probs, selected_model, positive_class)
			is_anomaly = None
			anomaly_score = None
			if prob_pos is not None:
				anomaly_score = prob_pos
				is_anomaly = (prob_pos >= threshold)
			else:
				anomaly_score = model_agnostic_anomaly_score(X_raw, scaler, feature_names)
				# Auto threshold at 95th percentile or ensure at least 3 anomalies
				auto_thr = float(np.quantile(anomaly_score, 0.95))
				is_anomaly = anomaly_score >= auto_thr
				if is_anomaly.sum() < 3 and len(is_anomaly) >= 3:
					k = max(3, int(0.05 * len(is_anomaly)))
					idx_sorted = np.argsort(anomaly_score)[::-1]
					is_anomaly[:] = False
					is_anomaly[idx_sorted[:k]] = True
			top_feats = zscore_deviations(X_raw, scaler, feature_names, top_k=5)

			out = df.copy()
			out["prediction"] = preds
			if prob_pos is not None:
				out["prob_positive"] = prob_pos
				out["is_anomaly"] = is_anomaly
			else:
				out["anomaly_score"] = anomaly_score
				out["is_anomaly"] = is_anomaly
			out["top_contributing_features"] = top_feats

			anomalies_count = int(out["is_anomaly"].sum())
			if anomalies_count > 0:
				st.markdown(
					"""
					<style>
						.stApp, .stApp header, .stApp footer { background-color: #200000 !important; }
					</style>
					""",
					unsafe_allow_html=True,
				)
			st.success(f"Analyzed {len(out)} rows. Showing anomalies only.")
			st.metric("Anomalies detected", anomalies_count)

			# Suggested thresholds based on current batch distribution
			# No suggestions displayed; minimal UI

			# Show anomalies only
			anom_df = out[out["is_anomaly"] == True]
			if len(anom_df) == 0:
				st.write("No anomalies detected in this batch.")
			else:
				cols_primary = [c for c in ["prob_positive", "anomaly_score", "prediction", "top_contributing_features"] if c in anom_df.columns]
				st.dataframe(anom_df[cols_primary].join(anom_df.drop(columns=cols_primary)).head(50), use_container_width=True)
				anom_csv = anom_df.to_csv(index=False).encode("utf-8")
				st.download_button("Download anomalies only", data=anom_csv, file_name="anomalies.csv", mime="text/csv")
			csv = out.to_csv(index=False).encode("utf-8")
			st.download_button("Download predictions", data=csv, file_name="predictions.csv", mime="text/csv")

	with st.expander("Feature schema"):
		st.write(f"Number of features: {n_features}")
		st.code("\n".join(feature_names))

	with st.expander("Model files"):
		for name, path in {
			"Scaler": os.path.join(MODELS_DIR, "scaler_ml.joblib"),
			"Random Forest": os.path.join(MODELS_DIR, "random_forest.pkl"),
		}.items():
			exists = os.path.exists(path)
			st.write(f"{name}: {'✅' if exists else '❌'} {path}")

	if hasattr(models.get("Random Forest", object()), "feature_importances_"):
		with st.expander("Global feature importance (Random Forest) – top 20"):
			rf = models["Random Forest"]
			imp = np.asarray(getattr(rf, "feature_importances_"))
			order = np.argsort(imp)[::-1][:20]
			imp_df = pd.DataFrame({"feature": [feature_names[i] for i in order], "importance": imp[order]})
			st.dataframe(imp_df, use_container_width=True)


if __name__ == "__main__":
	main()


