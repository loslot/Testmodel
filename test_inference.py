"""
Batch inference for the crop-yield pipeline.

    python test_inference.py
    python test_inference.py --input data/my_fields.csv --output predictions/my_predictions.csv
    python test_inference.py --interactive

Workspace layout (paths are resolved relative to THIS file, so it runs from any terminal folder):

    models/yield_model_pipeline.joblib   saved scikit-learn Pipeline (feature engineering -> preprocessing -> model)
    models/model_metadata.json           input feature lists, allowed categories, target, library versions
    models/agri_yield_features.py        feature-engineering module (the pipeline imports it when it is loaded)
    real_world_input.csv                 raw input rows (one row per field / season)
    predictions/real_world_predictions.csv   output: the input rows + predicted_yield + prediction_status
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DEFAULT_INPUT = BASE_DIR / "real_world_input.csv"
DEFAULT_OUTPUT = BASE_DIR / "predictions" / "real_world_predictions.csv"
PIPELINE_FILE = MODELS_DIR / "yield_model_pipeline.joblib"
METADATA_FILE = MODELS_DIR / "model_metadata.json"
DEFAULT_TARGET = "Yield_tons_per_hectare"
FEATURE_MODULE = "agri_yield_features"
FEATURE_FUNCTION_NAMES = ("extract_features", "fe_yield")   # first name found in the module is used

STATUS_OK = "ok"
STATUS_UNSEEN = "unseen_category"            # predicted anyway, but a category value was not seen in training
STATUS_INVALID = "missing_or_invalid_input"  # NOT predicted (predicted_yield is left empty)
TOKEN_MAP = {"1": 1.0, "true": 1.0, "yes": 1.0, "y": 1.0, "t": 1.0,
             "0": 0.0, "false": 0.0, "no": 0.0, "n": 0.0, "f": 0.0}

log = logging.getLogger("yield_inference")


class InferenceError(Exception):
    """A problem the user can fix (missing file, missing column, version problem...)."""


# ----------------------------------------------------------------------------------------------------------------------
# 1. Metadata, model and feature module
# ----------------------------------------------------------------------------------------------------------------------
def require_file(path: Path, what: str) -> None:
    if not path.is_file():
        raise InferenceError(f"{what} not found: {path}")


def load_metadata(path: Path) -> dict:
    require_file(path, "Metadata file")
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InferenceError(f"{path.name} is not valid JSON: {exc}") from exc
    if not isinstance(meta, dict):
        raise InferenceError(f"{path.name} must contain a JSON object.")
    log.info("Metadata loaded: target = %s (%s) | keys: %s", meta.get("target", "?"), meta.get("unit", "?"), sorted(meta))
    return meta


VERSION_KEYS = {"scikit-learn": ("scikit-learn", "sklearn", "scikit_learn", "scikitlearn"), "pandas": ("pandas",),
                "numpy": ("numpy",), "joblib": ("joblib",)}


def trained_version(meta: dict, lib: str):
    versions = meta.get("versions", {}) if isinstance(meta.get("versions"), dict) else {}
    return next((str(versions[k]) for k in VERSION_KEYS[lib] if versions.get(k)), None)


def check_versions(meta: dict) -> None:
    """A pickled pipeline is only guaranteed to load with the library versions it was trained with."""
    installed = {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__}
    log.info("Python %s | installed: %s", ".".join(map(str, sys.version_info[:3])), installed)
    for lib, now in installed.items():
        was = trained_version(meta, lib)
        if was and was != now:
            log.warning("Version mismatch for %s: trained with %s, installed %s. Fix: pip install %s==%s", lib, was, now, lib, was)


def import_feature_function():
    """Make models/ importable (the pickled pipeline needs it) and return the feature-engineering function."""
    if not MODELS_DIR.is_dir():
        raise InferenceError(f"models folder not found: {MODELS_DIR}")
    if str(MODELS_DIR) not in sys.path:
        sys.path.insert(0, str(MODELS_DIR))
    try:
        module = importlib.import_module(FEATURE_MODULE)
    except ImportError as exc:
        raise InferenceError(f"Cannot import {FEATURE_MODULE}.py from {MODELS_DIR}: {exc}") from exc
    for name in FEATURE_FUNCTION_NAMES:
        func = getattr(module, name, None)
        if callable(func):
            log.info("Feature module loaded: %s.%s()", FEATURE_MODULE, name)
            return func, list(getattr(module, "YIELD_ENG", []))
    raise InferenceError(f"{FEATURE_MODULE}.py defines none of {FEATURE_FUNCTION_NAMES}.")


def load_pipeline(path: Path, meta: dict):
    require_file(path, "Model file")
    trained = trained_version(meta, "scikit-learn")
    try:
        pipeline = joblib.load(path)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        if trained and trained != sklearn.__version__:
            raise InferenceError(
                f"The pipeline was saved with scikit-learn {trained} but {sklearn.__version__} is installed, so it cannot be read ({exc}). "
                f"Create an environment with Python 3.12 or 3.13 and run: pip install scikit-learn=={trained} pandas numpy joblib") from exc
        raise InferenceError(
            f"The pipeline could not be unpickled ({exc}). If the module '{FEATURE_MODULE}' is the cause, keep {FEATURE_MODULE}.py "
            "unchanged in the models folder: the pipeline refers to the function fe_yield by name. Otherwise check the "
            "scikit-learn version used for training (model_metadata.json -> versions).") from exc
    if not hasattr(pipeline, "predict"):
        raise InferenceError(f"{path.name} does not contain a model with a predict() method.")
    log.info("Pipeline loaded: %s", " -> ".join(name for name, _ in getattr(pipeline, "steps", [("model", None)])))
    return pipeline


def schema_from_pipeline(pipeline, engineered: list[str]) -> dict:
    """Read the input columns and the allowed categories from the fitted pipeline itself."""
    prep = getattr(pipeline, "named_steps", {}).get("prep")
    if prep is None or not hasattr(prep, "transformers_"):
        raise InferenceError("Cannot read the feature lists: the metadata has none and the pipeline has no 'prep' step.")
    numeric, categorical, values = [], [], {}
    for name, transformer, cols in prep.transformers_:
        if name == "remainder":
            continue
        if hasattr(transformer, "categories_"):                       # OneHotEncoder -> categorical inputs
            for col, cats in zip(cols, transformer.categories_):
                categorical.append(col)
                values[col] = [str(c) for c in cats]
        else:                                                           # scaler -> numeric inputs (engineered ones are created by the pipeline)
            numeric += [c for c in cols if c not in engineered]
    names_in = getattr(pipeline, "feature_names_in_", None)
    inputs = [str(c) for c in names_in] if names_in is not None else numeric + categorical
    return {"input_features": inputs, "numeric_inputs": numeric, "categorical_inputs": categorical, "categorical_values": values}


def resolve_schema(meta: dict, pipeline, engineered: list[str]) -> dict:
    """Use the feature lists from model_metadata.json when they are complete; otherwise read them from the pipeline."""
    keys = ("input_features", "numeric_inputs", "categorical_inputs")
    complete = all(isinstance(meta.get(k), list) and meta[k] for k in keys) and \
        set(meta["numeric_inputs"]) | set(meta["categorical_inputs"]) == set(meta["input_features"])
    if complete:
        schema = {k: meta[k] for k in keys}
        schema["categorical_values"] = meta.get("categorical_values") or {}
        source = "model_metadata.json"
    else:
        log.warning("model_metadata.json has no complete feature lists (%s): reading them from the saved pipeline instead.", ", ".join(keys))
        schema, source = schema_from_pipeline(pipeline, engineered), "the saved pipeline"
    log.info("Input schema from %s: %d inputs | numeric %s | categorical %s", source, len(schema["input_features"]), schema["numeric_inputs"], schema["categorical_inputs"])
    return schema


# ----------------------------------------------------------------------------------------------------------------------
# 2. Input data: load, validate columns, fix dtypes
# ----------------------------------------------------------------------------------------------------------------------
def load_input(path: Path) -> pd.DataFrame:
    require_file(path, "Input CSV")
    try:
        df = pd.read_csv(path)
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise InferenceError(f"Cannot read {path.name} as CSV: {exc}") from exc
    except pd.errors.EmptyDataError as exc:
        raise InferenceError(f"{path.name} is empty.") from exc
    df.columns = df.columns.str.strip()
    if df.empty:
        raise InferenceError(f"{path.name} has a header but no rows.")
    log.info("Input loaded: %s | %d rows x %d columns", path.name, *df.shape)
    return df.reset_index(drop=True)


def check_columns(df: pd.DataFrame, schema: dict) -> None:
    missing = [c for c in schema["input_features"] if c not in df.columns]
    if missing:
        raise InferenceError(f"Input is missing required column(s): {missing}. Required: {schema['input_features']}. Found: {list(df.columns)}")
    extra = [c for c in df.columns if c not in schema["input_features"]]
    if extra:
        log.info("Columns not used by the model (kept in the output file): %s", extra)


def to_number(series: pd.Series) -> pd.Series:
    """Numbers stay numbers; True/False and yes/no text becomes 1/0 (the model was trained on 0/1); anything else becomes NaN."""
    numeric = pd.to_numeric(series, errors="coerce")
    if not pd.api.types.is_numeric_dtype(series) and numeric.isna().any():
        tokens = series.astype("string").str.strip().str.lower().map(TOKEN_MAP)
        numeric = numeric.fillna(pd.to_numeric(tokens, errors="coerce"))
    return numeric.astype(float)


def prepare_inputs(df: pd.DataFrame, schema: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Return the cleaned model inputs (columns in the trained order) and a per-row status."""
    X = pd.DataFrame(index=df.index)
    bad = pd.Series(False, index=df.index)
    for col in schema["numeric_inputs"]:
        X[col] = to_number(df[col])
        n_bad = int(X[col].isna().sum())
        if n_bad:
            log.warning("Column '%s': %d value(s) are missing or not numeric (example row index: %s)", col, n_bad, list(X.index[X[col].isna()][:3]))
        bad |= X[col].isna()
    unseen = pd.Series(False, index=df.index)
    known = schema.get("categorical_values", {})
    for col in schema["categorical_inputs"]:
        X[col] = df[col].astype("string").str.strip()
        n_bad = int(X[col].isna().sum())
        if n_bad:
            log.warning("Column '%s': %d empty value(s)", col, n_bad)
        bad |= X[col].isna()
        if col in known:
            new_vals = ~X[col].isin(known[col]) & X[col].notna()
            if new_vals.any():
                log.warning("Column '%s': %d row(s) with values not seen in training, e.g. %s. Allowed: %s",
                            col, int(new_vals.sum()), sorted(X.loc[new_vals, col].unique())[:5], known[col])
            unseen |= new_vals
    status = pd.Series(STATUS_OK, index=df.index)
    status[unseen] = STATUS_UNSEEN
    status[bad] = STATUS_INVALID
    return X[schema["input_features"]], status


# ----------------------------------------------------------------------------------------------------------------------
# 3. Features and prediction
# ----------------------------------------------------------------------------------------------------------------------
def apply_features(X: pd.DataFrame, feature_function, engineered: list[str]) -> pd.DataFrame:
    """Run the same feature engineering used in training and confirm it produced the expected columns."""
    try:
        X_fe = feature_function(X)
    except Exception as exc:  # noqa: BLE001 - any failure here is an input/feature problem we want to report clearly
        raise InferenceError(f"Feature engineering failed: {type(exc).__name__}: {exc}") from exc
    lacking = [c for c in engineered if c not in X_fe.columns]
    if lacking:
        raise InferenceError(f"Feature engineering did not create the expected column(s): {lacking}")
    log.info("Feature engineering OK: %d engineered column(s) created %s", len(X_fe.columns) - len(X.columns), engineered)
    return X_fe


def predict(pipeline, X_raw: pd.DataFrame, X_fe: pd.DataFrame) -> np.ndarray:
    # The saved pipeline's FIRST step is the same feature function, so it takes the raw inputs.
    # Predicting from the already-engineered table too is a train/serve consistency check (results must be identical).
    pred = np.asarray(pipeline.predict(X_raw), dtype=float)
    if not np.allclose(pred, np.asarray(pipeline.predict(X_fe), dtype=float), rtol=1e-9, atol=1e-9):
        log.warning("Predictions differ between raw and pre-engineered inputs: check that %s.py matches the training version.", FEATURE_MODULE)
    if not np.isfinite(pred).all():
        raise InferenceError(f"The model returned {int((~np.isfinite(pred)).sum())} non-finite value(s).")
    n_neg = int((pred < 0).sum())
    if n_neg:
        log.warning("%d prediction(s) are below 0 (a yield cannot be negative): the inputs are probably outside the training range. "
                    "Values are NOT clipped.", n_neg)
    return pred


def evaluate_if_target_present(df: pd.DataFrame, pred: pd.Series, meta: dict, out_dir: Path) -> None:
    """If the real-world file also has the true yield, report the regression metrics (MSE, MAE, RMSE, R2)."""
    target = meta.get("target") or DEFAULT_TARGET
    if target not in df.columns:
        log.info("No '%s' column in the input, so no accuracy check is possible (predictions only).", target)
        return
    actual = pd.to_numeric(df[target], errors="coerce")
    mask = actual.notna() & pred.notna()
    if mask.sum() < 2:
        log.warning("Fewer than 2 rows with both a true and a predicted yield: metrics skipped.")
        return
    y, p = actual[mask].to_numpy(), pred[mask].to_numpy()
    mse = float(mean_squared_error(y, p))
    result = {"rows_evaluated": int(mask.sum()), "MSE": mse, "MAE": float(mean_absolute_error(y, p)),
              "RMSE": float(np.sqrt(mse)), "R2": float(r2_score(y, p))}
    log.info("Real-world check on %d rows: MSE=%.4f | MAE=%.4f | RMSE=%.4f %s | R2=%.4f",
             result["rows_evaluated"], result["MSE"], result["MAE"], result["RMSE"], meta.get("unit", ""), result["R2"])
    (out_dir / "real_world_evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------------
# 4. Main
# ----------------------------------------------------------------------------------------------------------------------
def run(input_path: Path, output_path: Path) -> Path:
    meta = load_metadata(METADATA_FILE)
    check_versions(meta)
    feature_function, engineered = import_feature_function()     # must come before loading the pipeline
    pipeline = load_pipeline(PIPELINE_FILE, meta)
    schema = resolve_schema(meta, pipeline, engineered)

    df = load_input(input_path)
    check_columns(df, schema)
    X, status = prepare_inputs(df, schema)

    valid = (status != STATUS_INVALID).to_numpy()
    predicted = pd.Series(np.nan, index=df.index, name="predicted_yield")
    if valid.any():
        X_valid = X.loc[valid]
        X_fe = apply_features(X_valid, feature_function, engineered)
        predicted.loc[valid] = predict(pipeline, X_valid, X_fe)
    else:
        log.error("No row has complete, valid inputs: nothing to predict.")

    result = df.copy()
    result["predicted_yield"] = predicted
    result["prediction_status"] = status
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    counts = status.value_counts().to_dict()
    log.info("Done: %d rows | status counts: %s", len(result), counts)
    if valid.any():
        log.info("Predicted yield (%s): min %.3f | mean %.3f | max %.3f", meta.get("unit", ""), predicted.min(), predicted.mean(), predicted.max())
    log.info("Saved: %s", output_path)
    evaluate_if_target_present(df, predicted, meta, output_path.parent)
    return output_path


def predict_one_interactive() -> None:
    """Prompt for one field's inputs and print its predicted yield."""
    meta = load_metadata(METADATA_FILE)
    check_versions(meta)
    feature_function, engineered = import_feature_function()
    pipeline = load_pipeline(PIPELINE_FILE, meta)
    schema = resolve_schema(meta, pipeline, engineered)

    print("\nCrop yield predictor — enter one field's details (Ctrl+C to cancel).")
    values = {}
    for col in schema["input_features"]:
        if col in schema["numeric_inputs"]:
            limits = meta.get("inputs_required", {}).get(col, {})
            hint = ""
            if limits.get("min") is not None and limits.get("max") is not None:
                hint = f" [{limits['min']:g} to {limits['max']:g}]"
            while True:
                raw = input(f"{col}{hint}: ").strip()
                try:
                    values[col] = float(raw)
                    break
                except ValueError:
                    print("Please enter a number.")
        else:
            choices = schema.get("categorical_values", {}).get(col, [])
            suffix = f" ({', '.join(choices)})" if choices else ""
            values[col] = input(f"{col}{suffix}: ").strip()

    raw = pd.DataFrame([values], columns=schema["input_features"])
    X, status = prepare_inputs(raw, schema)
    if status.iloc[0] == STATUS_INVALID:
        raise InferenceError("One or more inputs were missing or invalid.")
    X_fe = apply_features(X, feature_function, engineered)
    value = predict(pipeline, X, X_fe)[0]
    unit = meta.get("unit", "tons per hectare")
    print(f"\nPredicted yield: {value:.3f} {unit}")
    if status.iloc[0] == STATUS_UNSEEN:
        print("Note: at least one category was not present in the training data.")
    print("This is a model estimate; use it as a testing aid, not farming advice.")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict crop yield for a CSV of real-world inputs.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help=f"input CSV (default: {DEFAULT_INPUT.name})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output CSV (default: predictions/real_world_predictions.csv)")
    parser.add_argument("--interactive", action="store_true", help="enter one prediction in the terminal")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    args = parse_args(argv)
    try:
        if args.interactive:
            predict_one_interactive()
        else:
            run(args.input.resolve(), args.output.resolve())
        return 0
    except InferenceError as exc:
        log.error("%s", exc)
        return 1
    except Exception:  # noqa: BLE001 - last-resort handler so the terminal shows the full traceback and a failing exit code
        log.exception("Unexpected failure")
        return 2


if __name__ == "__main__":
    sys.exit(main())
