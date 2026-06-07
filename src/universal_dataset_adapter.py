import pandas as pd
import numpy as np


def normalize_column_name(column_name):
    return (
        str(column_name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace(".", "_")
        .replace("(", "")
        .replace(")", "")
    )


def normalize_dataframe_columns(df):
    new_df = df.copy()
    new_df.columns = [normalize_column_name(col) for col in new_df.columns]
    return new_df


def find_column(df, possible_names):
    possible_names = [normalize_column_name(name) for name in possible_names]

    for col in df.columns:
        if normalize_column_name(col) in possible_names:
            return col

    return None


def numeric_series(df, possible_names, default_value=0):
    col = find_column(df, possible_names)

    if col is None:
        return pd.Series([default_value] * len(df), index=df.index)

    return pd.to_numeric(df[col], errors="coerce").fillna(default_value)


def text_series(df, possible_names, default_value="Unknown"):
    col = find_column(df, possible_names)

    if col is None:
        return pd.Series([default_value] * len(df), index=df.index)

    return df[col].astype(str).fillna(default_value)


def clamp_numeric(series, min_value, max_value):
    return (
        pd.to_numeric(series, errors="coerce")
        .fillna(min_value)
        .clip(min_value, max_value)
    )


def scale_to_1_100(series):
    series = pd.to_numeric(series, errors="coerce").fillna(0)

    min_value = series.min()
    max_value = series.max()

    if max_value == min_value:
        return pd.Series([50] * len(series), index=series.index)

    scaled = ((series - min_value) / (max_value - min_value)) * 99 + 1
    return scaled.round().clip(1, 100).astype(int)


def yes_no_to_binary(series, positive_values):
    positive_values = [str(value).strip().lower() for value in positive_values]

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(positive_values)
        .astype(int)
    )


def get_standard_columns(domain_name):
    if domain_name == "Marketing":
        return [
            "budget",
            "duration_days",
            "discount_percent",
            "campaign_channel",
            "customer_engagement",
            "previous_purchases",
            "target_age",
            "success"
        ]

    if domain_name == "HR":
        return [
            "experience_years",
            "salary_hike_percent",
            "workload_score",
            "training_hours",
            "job_satisfaction",
            "performance_score",
            "department",
            "retention"
        ]

    if domain_name == "Project Management":
        return [
            "team_size",
            "budget",
            "duration_days",
            "complexity_score",
            "resource_availability",
            "previous_delay_count",
            "project_type",
            "success"
        ]

    raise ValueError(f"Invalid domain selected: {domain_name}")


def is_standard_schema(df, domain_name):
    required_columns = get_standard_columns(domain_name)
    normalized_df = normalize_dataframe_columns(df)

    return all(column in normalized_df.columns for column in required_columns)


def detect_dataset_type(df, domain_name):
    normalized_df = normalize_dataframe_columns(df)
    columns = set(normalized_df.columns)

    if domain_name == "Marketing":
        markers = {"age", "job", "marital", "education", "balance", "duration", "campaign", "y"}
        if len(columns.intersection(markers)) >= 4:
            return "UCI Bank Marketing"

    if domain_name == "HR":
        markers = {
            "attrition",
            "department",
            "totalworkingyears",
            "percentsalaryhike",
            "jobsatisfaction",
            "performancerating"
        }
        if len(columns.intersection(markers)) >= 3:
            return "IBM HR Analytics"

    if domain_name == "Project Management":
        markers = {
            "project_type",
            "project_cost",
            "project_benefit",
            "project_status",
            "status",
            "duration",
            "budget",
            "project_name"
        }
        if len(columns.intersection(markers)) >= 2:
            return "Project Management Public Dataset"

    return "NexaDecide Standard"


def adapt_bank_marketing_to_nexadecide(df):
    source = normalize_dataframe_columns(df)
    output = pd.DataFrame()

    age = numeric_series(source, ["age"], 30)
    duration = numeric_series(source, ["duration", "call_duration"], 300)
    campaign = numeric_series(source, ["campaign"], 1)
    previous = numeric_series(source, ["previous"], 0)
    balance = numeric_series(source, ["balance"], 0)
    contact = text_series(source, ["contact"], "unknown")
    poutcome = text_series(source, ["poutcome"], "unknown")

    output["budget"] = clamp_numeric((balance.abs() * 2) + (campaign * 5000), 10000, 200000).astype(int)
    output["duration_days"] = clamp_numeric(np.ceil(duration / 60), 5, 60).astype(int)
    output["discount_percent"] = clamp_numeric(5 + (campaign * 2) + (duration / 120), 0, 50).round().astype(int)

    output["campaign_channel"] = contact.str.lower().replace({
        "cellular": "SMS",
        "telephone": "Email",
        "unknown": "Social Media"
    })

    output["campaign_channel"] = output["campaign_channel"].apply(
        lambda value: value if value in ["Email", "Social Media", "SMS", "TV Ads"] else "Social Media"
    )

    engagement = scale_to_1_100(duration)
    previous_bonus = previous.clip(0, 10) * 3
    outcome_bonus = poutcome.str.lower().apply(lambda value: 15 if value == "success" else 0)

    output["customer_engagement"] = clamp_numeric(engagement + previous_bonus + outcome_bonus, 1, 100).astype(int)
    output["previous_purchases"] = clamp_numeric(previous, 0, 20).astype(int)
    output["target_age"] = clamp_numeric(age, 18, 60).astype(int)

    target_col = find_column(source, ["y", "deposit", "subscribed", "success", "target"])

    if target_col is not None:
        output["success"] = yes_no_to_binary(
            source[target_col],
            positive_values=["yes", "y", "true", "1", "success", "subscribed"]
        )
    else:
        output["success"] = (
            (output["customer_engagement"] >= 55)
            & (output["previous_purchases"] >= 1)
        ).astype(int)

    return output


def adapt_ibm_hr_to_nexadecide(df):
    source = normalize_dataframe_columns(df)
    output = pd.DataFrame()

    total_working_years = numeric_series(
        source,
        ["totalworkingyears", "years_at_company", "yearsatcompany"],
        3
    )

    salary_hike = numeric_series(
        source,
        ["percentsalaryhike", "salary_hike_percent"],
        10
    )

    training_times = numeric_series(
        source,
        ["trainingtimeslastyear", "training_hours"],
        2
    )

    job_satisfaction = numeric_series(
        source,
        ["jobsatisfaction", "job_satisfaction"],
        3
    )

    performance = numeric_series(
        source,
        ["performancerating", "performance_score"],
        3
    )

    work_life_balance = numeric_series(
        source,
        ["worklifebalance", "work_life_balance"],
        3
    )

    job_involvement = numeric_series(
        source,
        ["jobinvolvement", "job_involvement"],
        3
    )

    environment_satisfaction = numeric_series(
        source,
        ["environmentsatisfaction", "environment_satisfaction"],
        3
    )

    department = text_series(source, ["department"], "IT")

    output["experience_years"] = clamp_numeric(total_working_years, 0, 25).astype(int)
    output["salary_hike_percent"] = clamp_numeric(salary_hike, 0, 35).astype(int)

    workload_score = 100 - scale_to_1_100((work_life_balance + job_involvement) / 2)
    output["workload_score"] = clamp_numeric(workload_score, 1, 100).astype(int)

    output["training_hours"] = clamp_numeric(training_times * 10, 0, 100).astype(int)

    satisfaction_score = scale_to_1_100((job_satisfaction + environment_satisfaction) / 2)
    output["job_satisfaction"] = clamp_numeric(satisfaction_score, 1, 100).astype(int)

    performance_score = scale_to_1_100(performance)
    output["performance_score"] = clamp_numeric(performance_score, 1, 100).astype(int)

    def map_department(value):
        value = str(value).strip().lower()

        if value in ["research & development", "research_and_development", "r&d"]:
            return "IT"

        if value in ["human resources", "hr"]:
            return "HR"

        if value == "sales":
            return "Sales"

        if value == "finance":
            return "Finance"

        return "Operations"

    output["department"] = department.apply(map_department)

    attrition_col = find_column(source, ["attrition", "left", "turnover", "resigned"])

    if attrition_col is not None:
        attrition_yes = yes_no_to_binary(
            source[attrition_col],
            positive_values=["yes", "y", "true", "1", "left", "resigned"]
        )
        output["retention"] = (1 - attrition_yes).astype(int)
    else:
        output["retention"] = (
            (output["job_satisfaction"] >= 50)
            & (output["workload_score"] <= 70)
        ).astype(int)

    return output


def adapt_project_management_to_nexadecide(df):
    source = normalize_dataframe_columns(df)
    output = pd.DataFrame()

    project_type = text_series(source, ["project_type", "type", "category"], "Business")
    team_size = numeric_series(source, ["team_size", "team", "team_members", "resources"], 8)
    cost = numeric_series(source, ["project_cost", "cost", "budget", "project_budget", "estimated_cost"], 300000)
    duration = numeric_series(source, ["duration", "duration_days", "project_duration", "planned_duration"], 120)
    complexity = numeric_series(source, ["complexity", "complexity_score", "risk_score", "priority"], 50)
    resources = numeric_series(source, ["resource_availability", "availability", "capacity", "resource"], 70)
    delay = numeric_series(source, ["previous_delay_count", "delay_count", "delays", "delay_days"], 0)
    benefit = numeric_series(source, ["project_benefit", "benefit", "roi", "revenue", "profit"], 0)
    status = text_series(source, ["status", "project_status", "completion_status", "outcome"], "unknown")

    output["team_size"] = clamp_numeric(team_size, 2, 20).astype(int)
    output["budget"] = clamp_numeric(cost, 50000, 1000000).astype(int)
    output["duration_days"] = clamp_numeric(duration, 15, 365).astype(int)

    if complexity.max() <= 10:
        output["complexity_score"] = clamp_numeric(complexity * 10, 1, 100).astype(int)
    else:
        output["complexity_score"] = clamp_numeric(complexity, 1, 100).astype(int)

    if resources.max() <= 10:
        output["resource_availability"] = clamp_numeric(resources * 10, 1, 100).astype(int)
    else:
        output["resource_availability"] = clamp_numeric(resources, 1, 100).astype(int)

    output["previous_delay_count"] = clamp_numeric(delay, 0, 10).astype(int)

    def map_project_type(value):
        value = str(value).strip().lower()

        if "software" in value or "it" in value or "technology" in value:
            return "Software"

        if "research" in value or "r&d" in value:
            return "Research"

        if "construction" in value or "civil" in value:
            return "Construction"

        if "event" in value:
            return "Event"

        return "Business"

    output["project_type"] = project_type.apply(map_project_type)

    status_lower = status.str.lower()

    success_status = status_lower.isin([
        "completed",
        "complete",
        "success",
        "successful",
        "closed",
        "done",
        "on track",
        "approved"
    ])

    risky_status = status_lower.isin([
        "failed",
        "cancelled",
        "canceled",
        "delayed",
        "overdue",
        "at risk",
        "risk",
        "blocked"
    ])

    if success_status.any() or risky_status.any():
        output["success"] = success_status.astype(int)
    else:
        output["success"] = (
            (output["resource_availability"] >= 50)
            & (output["complexity_score"] <= 75)
            & (output["previous_delay_count"] <= 3)
            & ((benefit >= cost) | (benefit == 0))
        ).astype(int)

    return output


def adapt_to_nexadecide_schema(df, domain_name):
    source = normalize_dataframe_columns(df)

    if is_standard_schema(source, domain_name):
        required_columns = get_standard_columns(domain_name)
        return {
            "success": True,
            "message": "Dataset already matches NexaDecide schema.",
            "dataset_type": "NexaDecide Standard",
            "data": source[required_columns].copy()
        }

    dataset_type = detect_dataset_type(source, domain_name)

    try:
        if domain_name == "Marketing":
            adapted_df = adapt_bank_marketing_to_nexadecide(source)

        elif domain_name == "HR":
            adapted_df = adapt_ibm_hr_to_nexadecide(source)

        elif domain_name == "Project Management":
            adapted_df = adapt_project_management_to_nexadecide(source)

        else:
            return {
                "success": False,
                "message": f"Unsupported domain: {domain_name}",
                "dataset_type": dataset_type,
                "data": None
            }

        required_columns = get_standard_columns(domain_name)
        adapted_df = adapted_df[required_columns].copy()

        adapted_df = adapted_df.dropna(how="all")
        adapted_df = adapted_df.drop_duplicates()

        return {
            "success": True,
            "message": f"{dataset_type} converted into NexaDecide schema successfully.",
            "dataset_type": dataset_type,
            "data": adapted_df
        }

    except Exception as error:
        return {
            "success": False,
            "message": f"Dataset adaptation failed: {error}",
            "dataset_type": dataset_type,
            "data": None
        }