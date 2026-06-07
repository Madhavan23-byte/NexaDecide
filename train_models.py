import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# Create required folders
os.makedirs("datasets", exist_ok=True)
os.makedirs("models", exist_ok=True)

np.random.seed(42)


def train_and_save_model(df, target_column, model_path, dataset_path, domain_name):
    # Save dataset as CSV
    df.to_csv(dataset_path, index=False)

    # Split input features and target output
    X = df.drop(target_column, axis=1).copy()
    y = df[target_column]

    # Encode all non-numeric columns safely
    encoders = {}

    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train Random Forest model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Model prediction
    y_pred = model.predict(X_test)

    # Evaluation metrics
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 3),
        "precision": round(precision_score(y_test, y_pred), 3),
        "recall": round(recall_score(y_test, y_pred), 3),
        "f1_score": round(f1_score(y_test, y_pred), 3)
    }

    # Save model package
    model_package = {
        "model": model,
        "encoders": encoders,
        "features": list(X.columns),
        "metrics": metrics
    }

    joblib.dump(model_package, model_path)

    print(f"\n{domain_name} model trained successfully!")
    print("Metrics:", metrics)


# =========================================================
# 1. MARKETING DOMAIN DATASET
# =========================================================

n = 1000

marketing_df = pd.DataFrame({
    "budget": np.random.randint(10000, 200000, n),
    "duration_days": np.random.randint(5, 60, n),
    "discount_percent": np.random.randint(0, 50, n),
    "campaign_channel": np.random.choice(["Email", "Social Media", "SMS", "TV Ads"], n),
    "customer_engagement": np.random.randint(1, 101, n),
    "previous_purchases": np.random.randint(0, 20, n),
    "target_age": np.random.randint(18, 60, n)
})

marketing_score = (
    marketing_df["budget"] / 3000
    + marketing_df["duration_days"] * 0.7
    + marketing_df["discount_percent"] * 1.2
    + marketing_df["customer_engagement"] * 1.5
    + marketing_df["previous_purchases"] * 4
    - abs(marketing_df["target_age"] - 30) * 0.5
)

marketing_df["success"] = (marketing_score > marketing_score.median()).astype(int)


# =========================================================
# 2. HR DOMAIN DATASET
# =========================================================

hr_df = pd.DataFrame({
    "experience_years": np.random.randint(0, 25, n),
    "salary_hike_percent": np.random.randint(0, 35, n),
    "workload_score": np.random.randint(1, 101, n),
    "training_hours": np.random.randint(0, 100, n),
    "job_satisfaction": np.random.randint(1, 101, n),
    "performance_score": np.random.randint(1, 101, n),
    "department": np.random.choice(["IT", "Sales", "HR", "Finance", "Operations"], n)
})

hr_score = (
    hr_df["salary_hike_percent"] * 2
    + hr_df["training_hours"] * 0.5
    + hr_df["job_satisfaction"] * 1.5
    + hr_df["performance_score"] * 1.2
    + hr_df["experience_years"] * 1
    - hr_df["workload_score"] * 1.1
)

hr_df["retention"] = (hr_score > hr_score.median()).astype(int)


# =========================================================
# 3. PROJECT MANAGEMENT DOMAIN DATASET
# =========================================================

project_df = pd.DataFrame({
    "team_size": np.random.randint(2, 20, n),
    "budget": np.random.randint(50000, 1000000, n),
    "duration_days": np.random.randint(15, 365, n),
    "complexity_score": np.random.randint(1, 101, n),
    "resource_availability": np.random.randint(1, 101, n),
    "previous_delay_count": np.random.randint(0, 10, n),
    "project_type": np.random.choice(["Software", "Research", "Construction", "Event", "Business"], n)
})

project_score = (
    project_df["team_size"] * 3
    + project_df["budget"] / 20000
    + project_df["duration_days"] * 0.2
    + project_df["resource_availability"] * 1.5
    - project_df["complexity_score"] * 1.3
    - project_df["previous_delay_count"] * 5
)

project_df["success"] = (project_score > project_score.median()).astype(int)


# =========================================================
# TRAIN AND SAVE ALL DOMAIN MODELS
# =========================================================

train_and_save_model(
    marketing_df,
    "success",
    "models/marketing_model.pkl",
    "datasets/marketing_data.csv",
    "Marketing"
)

train_and_save_model(
    hr_df,
    "retention",
    "models/hr_model.pkl",
    "datasets/hr_data.csv",
    "HR"
)

train_and_save_model(
    project_df,
    "success",
    "models/project_model.pkl",
    "datasets/project_data.csv",
    "Project Management"
)

print("\nAll datasets and models created successfully!")