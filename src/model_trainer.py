import shutil
import joblib
import pandas as pd

from pathlib import Path
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.data_processor import get_domain_config


# =========================================================
# PATH CONFIGURATION
# =========================================================
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODEL_VERSIONS_DIR = MODELS_DIR / "model_versions"
MODEL_BACKUPS_DIR = MODELS_DIR / "model_backups"
UPLOADED_DATA_DIR = BASE_DIR / "uploaded_data"


# =========================================================
# BASIC HELPERS
# =========================================================
def get_safe_domain_name(domain_name):
    """
    Converts domain name into safe file name format.
    """

    return domain_name.replace(" ", "_").replace("/", "_")


def get_timestamp():
    """
    Returns timestamp for model versioning.
    """

    return datetime.now().strftime("%Y%m%d_%H%M%S")


def get_model_file_name(domain_name):
    """
    Returns active model file name based on domain.
    """

    if domain_name == "Marketing":
        return "marketing_model.pkl"

    if domain_name == "HR":
        return "hr_model.pkl"

    if domain_name == "Project Management":
        return "project_model.pkl"

    raise ValueError(f"Invalid domain selected: {domain_name}")


def get_active_model_path(domain_name):
    """
    Returns active model path for selected domain.
    """

    MODELS_DIR.mkdir(exist_ok=True)

    model_file_name = get_model_file_name(domain_name)
    model_path = MODELS_DIR / model_file_name

    return model_path


# =========================================================
# DATASET SAVE
# =========================================================
def save_uploaded_dataset(df, domain_name):
    """
    Saves cleaned uploaded dataset into uploaded_data folder.
    """

    UPLOADED_DATA_DIR.mkdir(exist_ok=True)

    safe_domain = get_safe_domain_name(domain_name)
    timestamp = get_timestamp()

    latest_file_path = UPLOADED_DATA_DIR / f"{safe_domain}_latest_uploaded_data.csv"
    versioned_file_path = UPLOADED_DATA_DIR / f"{safe_domain}_uploaded_data_{timestamp}.csv"

    df.to_csv(latest_file_path, index=False)
    df.to_csv(versioned_file_path, index=False)

    return {
        "latest_dataset_path": latest_file_path,
        "versioned_dataset_path": versioned_file_path
    }


# =========================================================
# ENCODING
# =========================================================
def encode_categorical_columns(df, categorical_columns):
    """
    Encodes categorical columns using LabelEncoder.
    Returns encoded dataframe and fitted encoders.
    """

    encoded_df = df.copy()
    encoders = {}

    for column in categorical_columns:
        if column in encoded_df.columns:
            encoder = LabelEncoder()
            encoded_df[column] = encoder.fit_transform(encoded_df[column].astype(str))
            encoders[column] = encoder

    return encoded_df, encoders


# =========================================================
# METRICS
# =========================================================
def calculate_metrics(y_test, y_pred):
    """
    Calculates classification model performance metrics.
    """

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 3),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 3),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 3),
        "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 3)
    }

    return metrics


# =========================================================
# TRAINING
# =========================================================
def train_model_from_dataframe(df, domain_name):
    """
    Trains model using cleaned dataframe for selected domain.

    Expected model package:
    {
        "model": trained_model,
        "encoders": fitted_encoders,
        "features": feature_columns,
        "metrics": metrics,
        "domain": domain_name,
        "trained_on": timestamp
    }
    """

    config = get_domain_config(domain_name)

    target_column = config["target_column"]
    categorical_columns = config["categorical_columns"]

    if target_column not in df.columns:
        return {
            "success": False,
            "message": f"Target column '{target_column}' missing in dataset.",
            "model_package": None,
            "metrics": None
        }

    if df[target_column].nunique() < 2:
        return {
            "success": False,
            "message": (
                f"Target column '{target_column}' must contain both classes 0 and 1. "
                "Uploaded dataset has only one class."
            ),
            "model_package": None,
            "metrics": None
        }

    encoded_df, encoders = encode_categorical_columns(df, categorical_columns)

    X = encoded_df.drop(columns=[target_column])
    y = encoded_df[target_column]

    feature_columns = list(X.columns)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)

    trained_on = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    model_package = {
        "model": model,
        "encoders": encoders,
        "features": feature_columns,
        "metrics": metrics,
        "domain": domain_name,
        "trained_on": trained_on
    }

    return {
        "success": True,
        "message": "Model trained successfully.",
        "model_package": model_package,
        "metrics": metrics
    }


# =========================================================
# MODEL VERSIONING
# =========================================================
def backup_existing_active_model(domain_name):
    """
    Backs up existing active model before replacing it.
    """

    active_model_path = get_active_model_path(domain_name)

    if not active_model_path.exists():
        return None

    MODEL_BACKUPS_DIR.mkdir(exist_ok=True)

    safe_domain = get_safe_domain_name(domain_name)
    timestamp = get_timestamp()

    backup_file_name = f"{safe_domain}_backup_before_retrain_{timestamp}.pkl"
    backup_path = MODEL_BACKUPS_DIR / backup_file_name

    shutil.copy2(active_model_path, backup_path)

    return backup_path


def save_versioned_model(model_package, domain_name):
    """
    Saves timestamped model version into model_versions folder.
    """

    MODEL_VERSIONS_DIR.mkdir(exist_ok=True)

    safe_domain = get_safe_domain_name(domain_name)
    timestamp = get_timestamp()

    versioned_model_file_name = f"{safe_domain}_model_version_{timestamp}.pkl"
    versioned_model_path = MODEL_VERSIONS_DIR / versioned_model_file_name

    joblib.dump(model_package, versioned_model_path)

    return versioned_model_path


def save_active_model(model_package, domain_name):
    """
    Saves trained model package as active model.
    This replaces the existing domain model.
    """

    active_model_path = get_active_model_path(domain_name)
    joblib.dump(model_package, active_model_path)

    return active_model_path


def save_trained_model_with_versioning(model_package, domain_name):
    """
    Full safe save workflow:
    1. Backup old active model
    2. Save new timestamped version
    3. Replace active model
    """

    backup_path = backup_existing_active_model(domain_name)
    versioned_model_path = save_versioned_model(model_package, domain_name)
    active_model_path = save_active_model(model_package, domain_name)

    return {
        "backup_model_path": backup_path,
        "versioned_model_path": versioned_model_path,
        "active_model_path": active_model_path
    }


# =========================================================
# FULL RETRAIN PIPELINE
# =========================================================
def retrain_domain_model(cleaned_df, domain_name):
    """
    Full retraining pipeline.

    Steps:
    1. Save uploaded cleaned dataset as latest + versioned data
    2. Train model from dataframe
    3. Backup old model
    4. Save new versioned model
    5. Replace active model
    6. Return metrics and paths
    """

    dataset_paths = save_uploaded_dataset(cleaned_df, domain_name)

    training_result = train_model_from_dataframe(cleaned_df, domain_name)

    if not training_result["success"]:
        return {
            "success": False,
            "message": training_result["message"],
            "dataset_path": dataset_paths["latest_dataset_path"],
            "versioned_dataset_path": dataset_paths["versioned_dataset_path"],
            "model_path": None,
            "active_model_path": None,
            "versioned_model_path": None,
            "backup_model_path": None,
            "metrics": None
        }

    model_save_result = save_trained_model_with_versioning(
        model_package=training_result["model_package"],
        domain_name=domain_name
    )

    return {
        "success": True,
        "message": "Model retrained, versioned, backed up, and saved successfully.",
        "dataset_path": dataset_paths["latest_dataset_path"],
        "versioned_dataset_path": dataset_paths["versioned_dataset_path"],
        "model_path": model_save_result["active_model_path"],
        "active_model_path": model_save_result["active_model_path"],
        "versioned_model_path": model_save_result["versioned_model_path"],
        "backup_model_path": model_save_result["backup_model_path"],
        "metrics": training_result["metrics"]
    }


# =========================================================
# MODEL LOADING
# =========================================================
def load_domain_model(domain_name):
    """
    Loads active model package for selected domain.
    """

    model_path = get_active_model_path(domain_name)

    if not model_path.exists():
        return {
            "success": False,
            "message": f"Model file not found: {model_path}",
            "model_package": None
        }

    model_package = joblib.load(model_path)

    return {
        "success": True,
        "message": "Model loaded successfully.",
        "model_package": model_package
    }


# =========================================================
# EXPLAINABILITY SUPPORT
# =========================================================
def get_feature_importance(domain_name):
    """
    Returns feature importance from trained RandomForest model.
    Useful for explainable AI section later.
    """

    load_result = load_domain_model(domain_name)

    if not load_result["success"]:
        return {
            "success": False,
            "message": load_result["message"],
            "data": None
        }

    model_package = load_result["model_package"]

    model = model_package["model"]
    features = model_package["features"]

    if not hasattr(model, "feature_importances_"):
        return {
            "success": False,
            "message": "This model does not support feature importance.",
            "data": None
        }

    importance_df = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    ).reset_index(drop=True)

    return {
        "success": True,
        "message": "Feature importance generated successfully.",
        "data": importance_df
    }


# =========================================================
# MODEL VERSION INFO
# =========================================================
def get_model_version_files():
    """
    Returns all model version files.
    """

    MODEL_VERSIONS_DIR.mkdir(exist_ok=True)

    version_files = sorted(
        MODEL_VERSIONS_DIR.glob("*.pkl"),
        key=lambda file: file.stat().st_mtime,
        reverse=True
    )

    return [
        {
            "file_name": file.name,
            "file_path": str(file),
            "modified_time": datetime.fromtimestamp(file.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        }
        for file in version_files
    ]


def get_model_backup_files():
    """
    Returns all model backup files.
    """

    MODEL_BACKUPS_DIR.mkdir(exist_ok=True)

    backup_files = sorted(
        MODEL_BACKUPS_DIR.glob("*.pkl"),
        key=lambda file: file.stat().st_mtime,
        reverse=True
    )

    return [
        {
            "file_name": file.name,
            "file_path": str(file),
            "modified_time": datetime.fromtimestamp(file.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        }
        for file in backup_files
    ]