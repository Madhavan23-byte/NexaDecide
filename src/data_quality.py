import pandas as pd


def calculate_missing_value_score(df):
    """
    Calculates score based on missing value percentage.
    Higher score means better quality.
    """

    total_cells = df.shape[0] * df.shape[1]

    if total_cells == 0:
        return 0, 100

    missing_cells = df.isnull().sum().sum()
    missing_percentage = (missing_cells / total_cells) * 100

    if missing_percentage == 0:
        score = 100
    elif missing_percentage <= 5:
        score = 90
    elif missing_percentage <= 10:
        score = 75
    elif missing_percentage <= 20:
        score = 55
    else:
        score = 30

    return score, round(missing_percentage, 2)


def calculate_duplicate_score(df):
    """
    Calculates score based on duplicate row percentage.
    """

    total_rows = len(df)

    if total_rows == 0:
        return 0, 100

    duplicate_rows = df.duplicated().sum()
    duplicate_percentage = (duplicate_rows / total_rows) * 100

    if duplicate_percentage == 0:
        score = 100
    elif duplicate_percentage <= 3:
        score = 90
    elif duplicate_percentage <= 8:
        score = 75
    elif duplicate_percentage <= 15:
        score = 55
    else:
        score = 30

    return score, round(duplicate_percentage, 2)


def calculate_dataset_size_score(df):
    """
    Calculates score based on number of rows.
    """

    rows = len(df)

    if rows >= 1000:
        score = 100
    elif rows >= 500:
        score = 90
    elif rows >= 250:
        score = 75
    elif rows >= 100:
        score = 60
    elif rows >= 50:
        score = 40
    else:
        score = 20

    return score, rows


def calculate_target_balance_score(df, target_column):
    """
    Calculates target balance quality score for binary classification.
    """

    if target_column not in df.columns:
        return 0, {}, 100

    value_counts = df[target_column].value_counts().to_dict()
    total_rows = len(df)

    if total_rows == 0 or len(value_counts) < 2:
        return 0, value_counts, 100

    class_percentages = {
        str(key): round((value / total_rows) * 100, 2)
        for key, value in value_counts.items()
    }

    smallest_class_percentage = min(class_percentages.values())
    imbalance_percentage = 100 - (smallest_class_percentage * 2)

    if smallest_class_percentage >= 40:
        score = 100
    elif smallest_class_percentage >= 30:
        score = 85
    elif smallest_class_percentage >= 20:
        score = 65
    elif smallest_class_percentage >= 10:
        score = 45
    else:
        score = 25

    return score, class_percentages, round(imbalance_percentage, 2)


def calculate_numeric_outlier_score(df, numeric_columns):
    """
    Detects outliers using IQR method and returns score.
    """

    available_numeric_columns = [
        column for column in numeric_columns
        if column in df.columns
    ]

    if not available_numeric_columns:
        return 80, 0

    total_values = 0
    outlier_count = 0

    for column in available_numeric_columns:
        series = pd.to_numeric(df[column], errors="coerce").dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)

        outliers = series[
            (series < lower_bound) | (series > upper_bound)
        ]

        outlier_count += len(outliers)
        total_values += len(series)

    if total_values == 0:
        return 80, 0

    outlier_percentage = (outlier_count / total_values) * 100

    if outlier_percentage == 0:
        score = 100
    elif outlier_percentage <= 3:
        score = 90
    elif outlier_percentage <= 7:
        score = 75
    elif outlier_percentage <= 15:
        score = 55
    else:
        score = 35

    return score, round(outlier_percentage, 2)


def get_quality_status(score):
    """
    Converts quality score into readable status.
    """

    if score >= 85:
        return "Excellent", "Dataset is strong and suitable for model training."
    elif score >= 70:
        return "Good", "Dataset is usable for training, but minor improvements are recommended."
    elif score >= 55:
        return "Moderate", "Dataset can be used for prototype training, but quality improvements are needed before real-world use."
    elif score >= 40:
        return "Weak", "Dataset quality is low. Training is possible but predictions may be unreliable."
    else:
        return "Poor", "Dataset is not recommended for training until major issues are fixed."


def generate_quality_warnings(
    missing_percentage,
    duplicate_percentage,
    rows,
    target_class_percentages,
    outlier_percentage
):
    """
    Generates readable warnings and positive observations.
    """

    warnings = []
    positives = []

    if missing_percentage == 0:
        positives.append("No missing values were found in the dataset.")
    elif missing_percentage <= 5:
        warnings.append("Small amount of missing values found. The system handled them, but source data should be improved.")
    else:
        warnings.append("High missing value percentage detected. This may reduce model reliability.")

    if duplicate_percentage == 0:
        positives.append("No duplicate rows were found.")
    elif duplicate_percentage <= 3:
        warnings.append("Few duplicate rows found. This is manageable but should be reviewed.")
    else:
        warnings.append("Duplicate row percentage is high. Remove repeated records before production training.")

    if rows >= 1000:
        positives.append("Dataset size is strong for prototype-level training.")
    elif rows >= 250:
        positives.append("Dataset size is acceptable for training.")
    else:
        warnings.append("Dataset size is small. More historical records are recommended for reliable predictions.")

    if target_class_percentages:
        smallest_class = min(target_class_percentages.values())

        if smallest_class >= 40:
            positives.append("Target classes are well balanced.")
        elif smallest_class >= 25:
            warnings.append("Target classes are slightly imbalanced. Model performance should be monitored carefully.")
        else:
            warnings.append("Target classes are highly imbalanced. The model may become biased toward the majority class.")
    else:
        warnings.append("Target distribution could not be evaluated properly.")

    if outlier_percentage == 0:
        positives.append("No major numeric outlier pattern was detected.")
    elif outlier_percentage <= 7:
        warnings.append("Some numeric outliers were detected. Review whether they are valid business cases.")
    else:
        warnings.append("High numeric outlier percentage detected. This may distort model training.")

    return warnings, positives


def calculate_data_quality_report(df, domain_name, target_column, numeric_columns):
    """
    Complete data quality report for uploaded dataset.

    Returns:
    - overall quality score
    - status
    - warnings
    - positive observations
    - component-level scores
    """

    missing_score, missing_percentage = calculate_missing_value_score(df)
    duplicate_score, duplicate_percentage = calculate_duplicate_score(df)
    size_score, rows = calculate_dataset_size_score(df)
    target_score, target_class_percentages, imbalance_percentage = calculate_target_balance_score(
        df,
        target_column
    )
    outlier_score, outlier_percentage = calculate_numeric_outlier_score(
        df,
        numeric_columns
    )

    component_scores = {
        "missing_value_score": missing_score,
        "duplicate_score": duplicate_score,
        "dataset_size_score": size_score,
        "target_balance_score": target_score,
        "outlier_score": outlier_score
    }

    overall_score = round(
        (
            (missing_score * 0.20) +
            (duplicate_score * 0.15) +
            (size_score * 0.20) +
            (target_score * 0.30) +
            (outlier_score * 0.15)
        ),
        2
    )

    status, status_message = get_quality_status(overall_score)

    warnings, positives = generate_quality_warnings(
        missing_percentage=missing_percentage,
        duplicate_percentage=duplicate_percentage,
        rows=rows,
        target_class_percentages=target_class_percentages,
        outlier_percentage=outlier_percentage
    )

    report = {
        "domain": domain_name,
        "overall_score": overall_score,
        "status": status,
        "status_message": status_message,
        "rows": rows,
        "missing_percentage": missing_percentage,
        "duplicate_percentage": duplicate_percentage,
        "target_class_percentages": target_class_percentages,
        "target_imbalance_percentage": imbalance_percentage,
        "outlier_percentage": outlier_percentage,
        "component_scores": component_scores,
        "warnings": warnings,
        "positives": positives
    }

    return report


def quality_report_to_text(quality_report):
    """
    Converts quality report into readable text for reports/logging.
    """

    lines = []

    lines.append(f"Dataset Quality Score: {quality_report['overall_score']}/100")
    lines.append(f"Quality Status: {quality_report['status']}")
    lines.append(f"Status Message: {quality_report['status_message']}")
    lines.append(f"Rows: {quality_report['rows']}")
    lines.append(f"Missing Percentage: {quality_report['missing_percentage']}%")
    lines.append(f"Duplicate Percentage: {quality_report['duplicate_percentage']}%")
    lines.append(f"Outlier Percentage: {quality_report['outlier_percentage']}%")
    lines.append(f"Target Distribution: {quality_report['target_class_percentages']}")

    if quality_report["warnings"]:
        lines.append("\nWarnings:")
        for warning in quality_report["warnings"]:
            lines.append(f"- {warning}")

    if quality_report["positives"]:
        lines.append("\nPositive Observations:")
        for positive in quality_report["positives"]:
            lines.append(f"- {positive}")

    return "\n".join(lines)