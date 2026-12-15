"""Train several classic ML models on the leaf features and evaluate them (clean + noisy test sets)."""

import csv
import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.svm import SVC

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent


def _load_module(file_name):
    """Load a sibling file such as 07_pipeline.py (a name starting with a digit cannot be imported)."""
    path = SRC_DIR / file_name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pipeline = _load_module("07_pipeline.py")
FEATURE_NAMES = pipeline.features.FEATURE_NAMES

DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "swedish_leaf"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs"
RANDOM_STATE = 42

# Feature groups = the first part of each feature name (see FEATURE_NAMES in 06_features.py).
FEATURE_GROUPS = {
    "chain_code": "chain_hist_",
    "differential_chain_code": "diff_hist_",
    "geometry": "geom_",
    "glcm_texture": "glcm_",
    "sift": "sift_",
}

# Feature groups the models use: all five groups (160 features), SIFT included.
# The ablation table (ablation.csv) still shows how much each group adds on its own.
USED_GROUPS = list(FEATURE_GROUPS)


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------

def get_models():
    """Return {name: untrained model}. Add or remove models here only.

    The SVM searches its best C and gamma by itself (cross-validation inside the train set).
    """
    svm_grid = {"C": [1, 10, 100], "gamma": ["scale", 0.01, 0.1]}
    return {
        "SVM (RBF)": GridSearchCV(SVC(kernel="rbf", random_state=RANDOM_STATE), svm_grid, cv=5),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }


def cross_validate_models(models, x_train, y_train, folds=5):
    """Mean accuracy of every model with k-fold cross-validation on the TRAIN set only.

    Used to pick the best model without looking at the test set.
    """
    return {name: float(cross_val_score(model, x_train, y_train, cv=folds).mean())
            for name, model in models.items()}


def train_models(models, x_train, y_train):
    """Fit a fresh copy of every model on the train set and return {name: trained model}."""
    return {name: clone(model).fit(x_train, y_train) for name, model in models.items()}


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------

def evaluate_model(model, x_test, y_test):
    """Return accuracy, macro precision/recall/F1 and the confusion matrix of one model on one test set."""
    y_pred = model.predict(x_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=np.unique(y_test)),
    }


def evaluate_all(trained_models, test_sets):
    """Evaluate every model on every test set.

    test_sets = {"clean": (x, y), "gaussian": (x, y), ...}
    Returns a list of rows: {model, test_set, accuracy, precision, recall, f1, confusion_matrix}.
    """
    rows = []
    for model_name, model in trained_models.items():
        for set_name, (x_test, y_test) in test_sets.items():
            rows.append({"model": model_name, "test_set": set_name,
                         **evaluate_model(model, x_test, y_test)})
    return rows


def group_columns(group_name):
    """Column indices of one feature group, e.g. "glcm_texture" -> the 10 GLCM columns."""
    prefix = FEATURE_GROUPS[group_name]
    return [i for i, name in enumerate(FEATURE_NAMES) if name.startswith(prefix)]


def select_columns(group_names):
    """Sorted column indices of several feature groups together."""
    return sorted(i for name in group_names for i in group_columns(name))


def group_weights():
    """One weight per feature column so that every feature group counts equally.

    Without this, SIFT (128 columns) would outweigh the other four groups (32 columns together).
    Each column gets 1 / sqrt(number of columns in its group): a group of n scaled columns then has
    a total "size" of 1 whatever n is. Returns an array of len(FEATURE_NAMES) numbers.
    """
    weights = np.ones(len(FEATURE_NAMES))
    for group_name in FEATURE_GROUPS:
        columns = group_columns(group_name)
        weights[columns] = 1.0 / np.sqrt(len(columns))
    return weights


def feature_group_ablation(model, x_train, y_train, x_test, y_test, folds=5):
    """Show how much every feature group helps, using one model.

    For each group, with ONLY that group and WITHOUT that group, two accuracies:
      cv   = cross-validation on the train set (use this one to decide which groups to keep)
      test = accuracy on the clean test set (just to report)
    Returns a list of rows: {group, n_features, only_cv, only_test, without_cv, without_test}.
    """
    all_columns = set(range(len(FEATURE_NAMES)))
    rows = []
    for group_name in FEATURE_GROUPS:
        only = group_columns(group_name)
        without = sorted(all_columns - set(only))
        row = {"group": group_name, "n_features": len(only)}
        for label, columns in (("only", only), ("without", without)):
            row[f"{label}_cv"] = float(cross_val_score(model, x_train[:, columns], y_train, cv=folds).mean())
            row[f"{label}_test"] = float(clone(model).fit(x_train[:, columns], y_train)
                                         .score(x_test[:, columns], y_test))
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# Saving / loading (the app uses these)
# ----------------------------------------------------------------------------

def save_model_bundle(model, model_name, scaler, class_names, path, columns=None, weights=None):
    """Save everything the app needs to predict a new image in one file.

    model     = the best trained model, model_name = its name.
    columns   = indices of the features the model was trained on (None = all of them).
    weights   = the group weights applied after the scaler (None = all ones).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(range(len(FEATURE_NAMES))) if columns is None else list(columns)
    weights = np.ones(len(FEATURE_NAMES)) if weights is None else np.asarray(weights)
    joblib.dump({"model": model, "model_name": model_name, "scaler": scaler, "columns": columns,
                 "weights": weights, "class_names": class_names, "feature_names": FEATURE_NAMES}, path)


def load_model_bundle(path):
    """Load the dict saved by save_model_bundle."""
    return joblib.load(path)


def class_scores(model, x):
    """Class probabilities; falls back to softmax of decision scores if the SVM has no probability."""
    try:
        return model.predict_proba(x)[0]
    except Exception:
        scores = model.decision_function(x)[0]
        e = np.exp(scores - np.max(scores))
        return e / e.sum()


def predict_image(bundle, image, **pipeline_kwargs):
    """Predict the class of one image (path or array) with the saved best model.

    Returns (class_name, class scores, steps). The scores follow bundle["class_names"].
    """
    steps = pipeline.run_pipeline(image, **pipeline_kwargs)
    x = bundle["scaler"].transform(steps["features"].reshape(1, -1)) * bundle["weights"]
    x = x[:, bundle["columns"]]
    model = bundle["model"]
    return str(model.predict(x)[0]), class_scores(model, x), steps


def save_rows_to_csv(rows, path, skip_keys=("confusion_matrix",)):
    """Write a list of dict rows to a CSV file (floats rounded to 4 digits)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [k for k in rows[0] if k not in skip_keys]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(row[k], 4) if isinstance(row[k], float) else row[k] for k in keys})


def save_confusion_matrix(matrix, class_names, path):
    """Write a confusion matrix (rows = true class, columns = predicted class) to a CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true / predicted"] + list(class_names))
        for name, row in zip(class_names, matrix):
            writer.writerow([name] + [int(v) for v in row])


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main(data_dir=DEFAULT_DATA_DIR, output_dir=DEFAULT_OUTPUT_DIR):
    data_dir, output_dir = Path(data_dir), Path(output_dir)

    print("1) Extracting features ...")
    x_train, x_test, y_train, y_test, scaler = pipeline.build_clean_dataset(data_dir)
    test_sets = {"clean": (x_test, y_test)}
    for noise_type in pipeline.NOISE_SETTINGS:
        test_sets[noise_type] = pipeline.build_noisy_test_set(data_dir, scaler, noise_type)
    print(f"   train {x_train.shape}, test {x_test.shape}")

    # Give every feature group the same weight (after the scaler), for train and all test sets.
    weights = group_weights()
    x_train, x_test = x_train * weights, x_test * weights
    test_sets = {name: (x * weights, y) for name, (x, y) in test_sets.items()}

    # Ablation needs all columns, so keep the full matrices and cut a copy for the models.
    columns = select_columns(USED_GROUPS)
    full_train, full_test = x_train, x_test
    x_train = x_train[:, columns]
    test_sets = {name: (x[:, columns], y) for name, (x, y) in test_sets.items()}
    x_test = test_sets["clean"][0]
    print(f"   models use {len(columns)} of {len(FEATURE_NAMES)} features: {', '.join(USED_GROUPS)}")

    print("2) Choosing the best model with cross-validation on the train set ...")
    models = get_models()
    cv_scores = cross_validate_models(models, x_train, y_train)
    for name, score in cv_scores.items():
        print(f"   {name:20s} CV accuracy = {score:.3f}")
    best_name = max(cv_scores, key=cv_scores.get)
    print(f"   -> best: {best_name}")

    print("3) Training and evaluating ...")
    trained = train_models(models, x_train, y_train)
    if hasattr(trained[best_name], "best_params_"):
        print(f"   best settings of {best_name}: {trained[best_name].best_params_}")
    results = evaluate_all(trained, test_sets)
    print(f"   {'model':20s} {'test set':12s} acc    prec   recall f1")
    for row in results:
        print(f"   {row['model']:20s} {row['test_set']:12s} "
              f"{row['accuracy']:.3f}  {row['precision']:.3f}  {row['recall']:.3f}  {row['f1']:.3f}")

    print(f"4) Confusion matrix of {best_name} (clean test set; rows = true, columns = predicted):")
    best_clean = next(r for r in results if r["model"] == best_name and r["test_set"] == "clean")
    print(best_clean["confusion_matrix"])

    print(f"5) Feature-group ablation with {best_name} (clean test set):")
    ablation = feature_group_ablation(models[best_name], full_train, y_train, full_test, y_test)
    print(f"   {'group':24s} {'features':>9s}  only: cv / test    without: cv / test")
    for row in ablation:
        print(f"   {row['group']:24s} {row['n_features']:9d}  "
              f"{row['only_cv']:.3f} / {row['only_test']:.3f}     {row['without_cv']:.3f} / {row['without_test']:.3f}")

    save_rows_to_csv(results, output_dir / "results.csv")
    save_rows_to_csv(ablation, output_dir / "ablation.csv")
    class_names = [str(name) for name in trained[best_name].classes_]
    save_model_bundle(trained[best_name], best_name, scaler, class_names, output_dir / "leaf_model.joblib", columns, weights)
    save_confusion_matrix(best_clean["confusion_matrix"], class_names, output_dir / "confusion_matrix.csv")
    print(f"Saved results.csv, ablation.csv, confusion_matrix.csv and leaf_model.joblib in: {output_dir}")


if __name__ == "__main__":
    main(*sys.argv[1:3])