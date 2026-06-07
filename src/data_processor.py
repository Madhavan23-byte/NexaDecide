import pandas as pd

from src.universal_dataset_adapter import (
    adapt_to_nexadecide_schema,
    get_standard_columns
)


# =========================================================
# DOMAIN CONFIGURATION
# =========================================================
DOMAIN_CONFIG = {
    "Marketing": {
        "required_columns": [
            "budget",
            "duration_days",
            "discount_percent",
            "campaign_channel",
            "customer_engagement",
            "previous_purchases",
            "target_age",
            "success"
        ],
        "target_column": "success",
        "categorical_columns": ["campaign_channel"],
        "numeric_columns": [
            "budget",
            "duration_days",
            "discount_percent",
            "customer_engagement",
            "previous_purchases",
            "target_age"
        ]
    },

    "HR": {
        "required_columns": [
            "experience_years",
            "salary_hike_percent",
            "workload_score",
            "training_hours",
            "job_satisfaction",
            "performance_score",
            "department",
            "retention"
        ],
        "target_column": "retention",
        "categorical_columns": ["department"],
        "numeric_columns": [
            "experience_years",
            "salary_hike_percent",
            "workload_score",
            "training_hours",
            "job_satisfaction",
            "performance_score"
        ]
    },

    "Project Management": {
        "required_columns": [
            "team_size",
            "budget",
            "duration_days",
            "complexity_score",
            "resource_availability",
            "previous_delay_count",
            "project_type",
            "success"
        ],
        "target_column": "success",
        "categorical_columns": ["project_type"],
        "numeric_columns": [
            "team_size",
            "budget",
            "duration_days",
            "complexity_score",
            "resource_availability",
            "previous_delay_count"
        ]
    }
}


def get_domain_config(domain_name):
    """
    Returns domain configuration.
    """
    if domain_name not in DOMAIN_CONFIG:
        raise ValueError(f"Invalid domain selected: {domain_name}")

    return DOMAIN_CONFIG[domain_name]


def validate_required_columns(df, domain_name):
    """
    Validates NexaDecide standard required columns.
    """
    config = get_domain_config(domain_name)
    required_columns = config["required_columns"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        return {
            "success": False,
            "missing_columns": missing_columns,
            "message": f"Missing required columns: {missing_columns}"
        }

    return {
        "success": True,
        "missing_columns": [],
        "message": "All required columns are present."
    }


def clean_standard_dataset(df, domain_name):
    """
    Cleans NexaDecide standard schema dataset.
    """
    config = get_domain_config(domain_name)
    required_columns = config["required_columns"]
    categorical_columns = config["categorical_columns"]
    target_column = config["target_column"]

    cleaned_df = df.copy()

    cleaned_df = cleaned_df[required_columns]

    cleaned_df = cleaned_df.dropna(how="all")
    cleaned_df = cleaned_df.drop_duplicates()

    for column in cleaned_df.columns:
        if column in categorical_columns:
            mode_values = cleaned_df[column].mode()
            if cleaned_df[column].isnull().sum() > 0:
                if len(mode_values) > 0:
                    cleaned_df[column] = cleaned_df[column].fillna(mode_values[0])
                else:
                    cleaned_df[column] = cleaned_df[column].fillna("Unknown")

            cleaned_df[column] = cleaned_df[column].astype(str)

        else:
            cleaned_df[column] = pd.to_numeric(cleaned_df[column], errors="coerce")

            if cleaned_df[column].isnull().sum() > 0:
                median_value = cleaned_df[column].median()
                if pd.isna(median_value):
                    median_value = 0
                cleaned_df[column] = cleaned_df[column].fillna(median_value)

    cleaned_df[target_column] = pd.to_numeric(
        cleaned_df[target_column],
        errors="coerce"
    ).fillna(0).astype(int)

    cleaned_df[target_column] = cleaned_df[target_column].apply(
        lambda value: 1 if int(value) == 1 else 0
    )

    return cleaned_df


def process_uploaded_dataset(uploaded_file, domain_name):
    """
    Processes uploaded CSV dataset.

    Supports:
    1. Existing NexaDecide standard datasets
    2. UCI Bank Marketing dataset for Marketing
    3. IBM HR Analytics dataset for HR
    4. Public Project Management datasets for Project Management
    """
    if uploaded_file is None:
        return {
            "success": False,
            "message": "No file uploaded.",
            "data": None,
            "dataset_type": None
        }

    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as error:
        return {
            "success": False,
            "message": f"Unable to read uploaded CSV file. Error: {error}",
            "data": None,
            "dataset_type": None
        }

    adapter_result = adapt_to_nexadecide_schema(
        df=raw_df,
        domain_name=domain_name
    )

    if not adapter_result["success"]:
        return {
            "success": False,
            "message": adapter_result["message"],
            "data": None,
            "dataset_type": adapter_result["dataset_type"]
        }

    standard_df = adapter_result["data"]

    validation_result = validate_required_columns(
        df=standard_df,
        domain_name=domain_name
    )

    if not validation_result["success"]:
        return {
            "success": False,
            "message": validation_result["message"],
            "data": None,
            "dataset_type": adapter_result["dataset_type"]
        }

    cleaned_df = clean_standard_dataset(
        df=standard_df,
        domain_name=domain_name
    )

    return {
        "success": True,
        "message": adapter_result["message"],
        "data": cleaned_df,
        "dataset_type": adapter_result["dataset_type"]
    }


def get_dataset_summary(df, domain_name):
    """
    Returns dataset summary.
    """
    config = get_domain_config(domain_name)
    target_column = config["target_column"]

    target_distribution = {}

    if target_column in df.columns:
        target_distribution = {
            str(key): int(value)
            for key, value in df[target_column].value_counts().to_dict().items()
        }

    return {
        "domain": domain_name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_column": target_column,
        "target_distribution": target_distribution,
        "column_names": list(df.columns)
    }


def get_required_columns(domain_name):
    """
    Returns required standard columns for a domain.
    """
    return get_standard_columns(domain_name)