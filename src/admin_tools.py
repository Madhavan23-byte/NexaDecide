from pathlib import Path

from src.data_processor import (
    process_uploaded_dataset,
    get_dataset_summary,
    get_domain_config
)

from src.model_trainer import retrain_domain_model

from src.database_manager import add_model_training_record

from src.data_quality import calculate_data_quality_report


def handle_admin_dataset_retraining(uploaded_file, domain_name):
    """
    Complete Admin Panel workflow for real dataset upload and model retraining.

    Steps:
    1. Process uploaded CSV
    2. Validate required columns
    3. Clean missing values and duplicates
    4. Generate data quality report
    5. Retrain selected domain model
    6. Store training history in database
    7. Return clean result for UI display
    """

    if uploaded_file is None:
        return {
            "success": False,
            "message": "No file uploaded.",
            "cleaned_data": None,
            "dataset_summary": None,
            "quality_report": None,
            "training_result": None
        }

    processing_result = process_uploaded_dataset(
        uploaded_file=uploaded_file,
        domain_name=domain_name
    )

    if not processing_result["success"]:
        return {
            "success": False,
            "message": processing_result["message"],
            "cleaned_data": None,
            "dataset_summary": None,
            "quality_report": None,
            "training_result": None
        }

    cleaned_df = processing_result["data"]

    dataset_summary = get_dataset_summary(
        df=cleaned_df,
        domain_name=domain_name
    )

    domain_config = get_domain_config(domain_name)

    quality_report = calculate_data_quality_report(
        df=cleaned_df,
        domain_name=domain_name,
        target_column=domain_config["target_column"],
        numeric_columns=domain_config["numeric_columns"]
    )

    training_result = retrain_domain_model(
        cleaned_df=cleaned_df,
        domain_name=domain_name
    )

    if not training_result["success"]:
        return {
            "success": False,
            "message": training_result["message"],
            "cleaned_data": cleaned_df,
            "dataset_summary": dataset_summary,
            "quality_report": quality_report,
            "training_result": training_result
        }

    metrics = training_result["metrics"]

    add_model_training_record(
        domain=domain_name,
        dataset_name=Path(training_result["dataset_path"]).name,
        rows_count=dataset_summary["rows"],
        accuracy=metrics["accuracy"],
        precision_score=metrics["precision"],
        recall_score=metrics["recall"],
        f1_score=metrics["f1_score"],
        model_path=training_result["model_path"]
    )

    return {
        "success": True,
        "message": "Dataset processed, quality checked, and model retrained successfully.",
        "cleaned_data": cleaned_df,
        "dataset_summary": dataset_summary,
        "quality_report": quality_report,
        "training_result": training_result
    }