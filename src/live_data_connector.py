import pandas as pd
import requests

from io import StringIO
from urllib.parse import urlparse, parse_qs

from src.universal_dataset_adapter import (
    adapt_to_nexadecide_schema,
    get_standard_columns
)


def is_google_sheet_url(url):
    """
    Checks whether the given URL looks like a Google Sheets URL.
    """
    return "docs.google.com/spreadsheets" in str(url)


def convert_google_sheet_to_csv_url(url):
    """
    Converts Google Sheets share link into CSV export URL.
    """
    if "/export" in url and "format=csv" in url:
        return url

    try:
        sheet_id = url.split("/d/")[1].split("/")[0]
    except IndexError:
        raise ValueError("Invalid Google Sheets URL. Could not extract sheet ID.")

    parsed_url = urlparse(url)
    query_params = parse_qs(parsed_url.query)

    gid = "0"

    if "gid" in query_params:
        gid = query_params["gid"][0]
    elif "#gid=" in url:
        gid = url.split("#gid=")[1].split("&")[0]

    csv_url = (
        f"https://docs.google.com/spreadsheets/d/{sheet_id}/export"
        f"?format=csv&gid={gid}"
    )

    return csv_url


def normalize_live_url(url):
    """
    Converts supported live data links into direct CSV-readable links.
    """
    if not url or not str(url).strip():
        raise ValueError("Live data URL cannot be empty.")

    cleaned_url = str(url).strip()

    if is_google_sheet_url(cleaned_url):
        return convert_google_sheet_to_csv_url(cleaned_url)

    return cleaned_url


def fetch_live_csv_data(url, timeout=20):
    """
    Fetches live CSV data from public CSV URL or Google Sheets link.
    """
    csv_url = normalize_live_url(url)

    try:
        response = requests.get(csv_url, timeout=timeout)
    except requests.exceptions.RequestException as error:
        return {
            "success": False,
            "message": f"Unable to connect to live data source. Error: {error}",
            "data": None,
            "source_url": csv_url
        }

    if response.status_code != 200:
        return {
            "success": False,
            "message": (
                f"Live data fetch failed. HTTP status code: {response.status_code}. "
                "Make sure the Google Sheet or CSV link is publicly accessible."
            ),
            "data": None,
            "source_url": csv_url
        }

    try:
        csv_content = StringIO(response.text)
        df = pd.read_csv(csv_content)
    except Exception as error:
        return {
            "success": False,
            "message": f"Unable to read live CSV data. Error: {error}",
            "data": None,
            "source_url": csv_url
        }

    if df.empty:
        return {
            "success": False,
            "message": "Live data source was fetched, but the dataset is empty.",
            "data": None,
            "source_url": csv_url
        }

    return {
        "success": True,
        "message": "Live data fetched successfully.",
        "data": df,
        "source_url": csv_url
    }


def validate_live_dataset_columns(df, required_columns):
    """
    Validates whether live dataset contains all required NexaDecide columns.
    This is used after adaptation.
    """
    dataset_columns = list(df.columns)

    missing_columns = [
        column for column in required_columns
        if column not in dataset_columns
    ]

    extra_columns = [
        column for column in dataset_columns
        if column not in required_columns
    ]

    if missing_columns:
        return {
            "success": False,
            "message": "Live dataset column validation failed.",
            "missing_columns": missing_columns,
            "extra_columns": extra_columns,
            "available_columns": dataset_columns
        }

    return {
        "success": True,
        "message": "Live dataset contains all required NexaDecide columns.",
        "missing_columns": [],
        "extra_columns": extra_columns,
        "available_columns": dataset_columns
    }


def clean_live_dataset(df, required_columns):
    """
    Cleans live dataset after adaptation.
    """
    cleaned_df = df.copy()
    cleaned_df = cleaned_df[required_columns]

    cleaned_df = cleaned_df.dropna(how="all")
    cleaned_df = cleaned_df.drop_duplicates()

    for column in cleaned_df.columns:
        if pd.api.types.is_numeric_dtype(cleaned_df[column]):
            if cleaned_df[column].isnull().sum() > 0:
                median_value = cleaned_df[column].median()
                if pd.isna(median_value):
                    median_value = 0
                cleaned_df[column] = cleaned_df[column].fillna(median_value)
        else:
            if cleaned_df[column].isnull().sum() > 0:
                mode_values = cleaned_df[column].mode()
                if len(mode_values) > 0:
                    cleaned_df[column] = cleaned_df[column].fillna(mode_values[0])
                else:
                    cleaned_df[column] = cleaned_df[column].fillna("Unknown")

            cleaned_df[column] = cleaned_df[column].astype(str)

    return cleaned_df


def get_live_dataset_summary(df):
    """
    Returns basic live dataset summary.
    """
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_names": list(df.columns)
    }


def get_required_columns_for_domain(domain_name):
    """
    Required NexaDecide standard schema for each domain.
    """
    return get_standard_columns(domain_name)


def process_live_data_source(url, domain_name):
    """
    Complete live data workflow.

    Supports:
    1. Existing NexaDecide live sheet format
    2. UCI Bank Marketing for Marketing
    3. IBM HR Analytics for HR
    4. Public Project Management datasets for Project Management
    """
    required_columns = get_required_columns_for_domain(domain_name)

    fetch_result = fetch_live_csv_data(url)

    if not fetch_result["success"]:
        return {
            "success": False,
            "message": fetch_result["message"],
            "raw_data": None,
            "cleaned_data": None,
            "summary": None,
            "source_url": fetch_result["source_url"],
            "validation": None,
            "dataset_type": None
        }

    raw_df = fetch_result["data"]

    adapter_result = adapt_to_nexadecide_schema(
        df=raw_df,
        domain_name=domain_name
    )

    if not adapter_result["success"]:
        return {
            "success": False,
            "message": adapter_result["message"],
            "raw_data": raw_df,
            "cleaned_data": None,
            "summary": get_live_dataset_summary(raw_df),
            "source_url": fetch_result["source_url"],
            "validation": {
                "success": False,
                "message": adapter_result["message"],
                "missing_columns": [],
                "extra_columns": [],
                "available_columns": list(raw_df.columns)
            },
            "dataset_type": adapter_result["dataset_type"]
        }

    adapted_df = adapter_result["data"]

    validation_result = validate_live_dataset_columns(
        df=adapted_df,
        required_columns=required_columns
    )

    if not validation_result["success"]:
        return {
            "success": False,
            "message": "Adapted live dataset does not match NexaDecide schema.",
            "raw_data": raw_df,
            "cleaned_data": None,
            "summary": get_live_dataset_summary(raw_df),
            "source_url": fetch_result["source_url"],
            "validation": validation_result,
            "dataset_type": adapter_result["dataset_type"]
        }

    cleaned_df = clean_live_dataset(
        df=adapted_df,
        required_columns=required_columns
    )

    summary = get_live_dataset_summary(cleaned_df)

    return {
        "success": True,
        "message": adapter_result["message"],
        "raw_data": raw_df,
        "cleaned_data": cleaned_df,
        "summary": summary,
        "source_url": fetch_result["source_url"],
        "validation": validation_result,
        "dataset_type": adapter_result["dataset_type"]
    }


def live_data_help_text():
    """
    Returns help text for live data integration.
    """
    return """
Live Data Integration supports:

1. NexaDecide standard dataset format
2. UCI Bank Marketing dataset for Marketing
3. IBM HR Analytics Employee Attrition dataset for HR
4. Common Project Management public datasets for Project Management

Admin only needs to configure the live source once.
After saving, NexaDecide fetches the latest data from the saved source and retrains the model.
"""