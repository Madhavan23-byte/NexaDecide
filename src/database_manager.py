import sqlite3
from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "nexadecide.db"


def get_connection():
    """
    Creates and returns SQLite database connection.
    """
    DATABASE_DIR.mkdir(exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    """
    Creates required database tables if they do not already exist.
    """

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS reports (
            report_id INTEGER PRIMARY KEY AUTOINCREMENT,
            domain TEXT NOT NULL,
            file_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            predicted_probability REAL NOT NULL,
            risk_level TEXT NOT NULL,
            decision_output TEXT NOT NULL,
            generated_on TEXT NOT NULL
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_history (
            prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            domain TEXT NOT NULL,
            input_summary TEXT NOT NULL,
            predicted_probability REAL NOT NULL,
            risk_level TEXT NOT NULL,
            decision_output TEXT NOT NULL,
            recommendation TEXT,
            created_on TEXT NOT NULL
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS model_training_history (
            training_id INTEGER PRIMARY KEY AUTOINCREMENT,
            domain TEXT NOT NULL,
            dataset_name TEXT,
            rows_count INTEGER,
            accuracy REAL,
            precision_score REAL,
            recall_score REAL,
            f1_score REAL,
            model_path TEXT,
            trained_on TEXT NOT NULL
        )
        """
    )

    connection.commit()
    connection.close()


def add_report_record(
    domain,
    file_name,
    file_path,
    predicted_probability,
    risk_level,
    decision_output
):
    """
    Stores generated PDF report metadata in database.
    """

    initialize_database()

    generated_on = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO reports (
            domain,
            file_name,
            file_path,
            predicted_probability,
            risk_level,
            decision_output,
            generated_on
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            domain,
            file_name,
            str(file_path),
            float(predicted_probability),
            risk_level,
            decision_output,
            generated_on
        )
    )

    connection.commit()
    report_id = cursor.lastrowid
    connection.close()

    return report_id


def get_all_reports():
    """
    Returns all stored reports from newest to oldest.
    """

    initialize_database()

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT
            report_id,
            domain,
            file_name,
            file_path,
            predicted_probability,
            risk_level,
            decision_output,
            generated_on
        FROM reports
        ORDER BY generated_on DESC
        """
    )

    rows = cursor.fetchall()
    connection.close()

    return [dict(row) for row in rows]


def get_reports_by_domain(domain):
    """
    Returns stored reports filtered by domain.
    """

    initialize_database()

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT
            report_id,
            domain,
            file_name,
            file_path,
            predicted_probability,
            risk_level,
            decision_output,
            generated_on
        FROM reports
        WHERE domain = ?
        ORDER BY generated_on DESC
        """,
        (domain,)
    )

    rows = cursor.fetchall()
    connection.close()

    return [dict(row) for row in rows]


def get_report_by_id(report_id):
    """
    Returns one report record using report_id.
    """

    initialize_database()

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT
            report_id,
            domain,
            file_name,
            file_path,
            predicted_probability,
            risk_level,
            decision_output,
            generated_on
        FROM reports
        WHERE report_id = ?
        """,
        (report_id,)
    )

    row = cursor.fetchone()
    connection.close()

    if row is None:
        return None

    return dict(row)


def delete_report_record(report_id):
    """
    Deletes report metadata from database.
    This does not delete the actual PDF file.
    """

    initialize_database()

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        DELETE FROM reports
        WHERE report_id = ?
        """,
        (report_id,)
    )

    connection.commit()
    connection.close()


def add_prediction_history(
    domain,
    input_summary,
    predicted_probability,
    risk_level,
    decision_output,
    recommendation
):
    """
    Stores prediction history for future feedback and improvement.
    """

    initialize_database()

    created_on = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO prediction_history (
            domain,
            input_summary,
            predicted_probability,
            risk_level,
            decision_output,
            recommendation,
            created_on
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            domain,
            input_summary,
            float(predicted_probability),
            risk_level,
            decision_output,
            recommendation,
            created_on
        )
    )

    connection.commit()
    prediction_id = cursor.lastrowid
    connection.close()

    return prediction_id


def get_prediction_history(limit=50):
    """
    Returns recent prediction history.
    """

    initialize_database()

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT
            prediction_id,
            domain,
            input_summary,
            predicted_probability,
            risk_level,
            decision_output,
            recommendation,
            created_on
        FROM prediction_history
        ORDER BY created_on DESC
        LIMIT ?
        """,
        (limit,)
    )

    rows = cursor.fetchall()
    connection.close()

    return [dict(row) for row in rows]


def add_model_training_record(
    domain,
    dataset_name,
    rows_count,
    accuracy,
    precision_score,
    recall_score,
    f1_score,
    model_path
):
    """
    Stores model training history for admin tracking.
    """

    initialize_database()

    trained_on = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO model_training_history (
            domain,
            dataset_name,
            rows_count,
            accuracy,
            precision_score,
            recall_score,
            f1_score,
            model_path,
            trained_on
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            domain,
            dataset_name,
            int(rows_count),
            float(accuracy),
            float(precision_score),
            float(recall_score),
            float(f1_score),
            str(model_path),
            trained_on
        )
    )

    connection.commit()
    training_id = cursor.lastrowid
    connection.close()

    return training_id


def get_model_training_history():
    """
    Returns previous model training records.
    """

    initialize_database()

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT
            training_id,
            domain,
            dataset_name,
            rows_count,
            accuracy,
            precision_score,
            recall_score,
            f1_score,
            model_path,
            trained_on
        FROM model_training_history
        ORDER BY trained_on DESC
        """
    )

    rows = cursor.fetchall()
    connection.close()

    return [dict(row) for row in rows]


def get_database_summary():
    """
    Returns basic database summary for Admin Panel.
    """

    initialize_database()

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("SELECT COUNT(*) AS count FROM reports")
    reports_count = cursor.fetchone()["count"]

    cursor.execute("SELECT COUNT(*) AS count FROM prediction_history")
    predictions_count = cursor.fetchone()["count"]

    cursor.execute("SELECT COUNT(*) AS count FROM model_training_history")
    training_count = cursor.fetchone()["count"]

    connection.close()

    return {
        "reports_count": reports_count,
        "predictions_count": predictions_count,
        "training_count": training_count
    }
# =========================================================
# FEEDBACK LOOP: ACTUAL VS PREDICTED TRACKING
# =========================================================

def initialize_feedback_tables():
    """
    Creates feedback table for storing actual outcomes against predictions.
    """

    initialize_database()

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_feedback (
            feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER,
            domain TEXT NOT NULL,
            predicted_probability REAL NOT NULL,
            predicted_output TEXT NOT NULL,
            actual_output TEXT NOT NULL,
            is_correct INTEGER NOT NULL,
            admin_notes TEXT,
            updated_on TEXT NOT NULL,
            FOREIGN KEY (prediction_id) REFERENCES prediction_history(prediction_id)
        )
        """
    )

    connection.commit()
    connection.close()


def add_prediction_feedback(
    prediction_id,
    domain,
    predicted_probability,
    predicted_output,
    actual_output,
    admin_notes=""
):
    """
    Stores actual outcome feedback for a prediction.
    """

    initialize_feedback_tables()

    updated_on = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    predicted_clean = str(predicted_output).strip().lower()
    actual_clean = str(actual_output).strip().lower()

    is_correct = 1 if predicted_clean == actual_clean else 0

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO prediction_feedback (
            prediction_id,
            domain,
            predicted_probability,
            predicted_output,
            actual_output,
            is_correct,
            admin_notes,
            updated_on
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            prediction_id,
            domain,
            float(predicted_probability),
            predicted_output,
            actual_output,
            is_correct,
            admin_notes,
            updated_on
        )
    )

    connection.commit()
    feedback_id = cursor.lastrowid
    connection.close()

    return feedback_id


def get_prediction_feedback():
    """
    Returns all prediction feedback records.
    """

    initialize_feedback_tables()

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT
            feedback_id,
            prediction_id,
            domain,
            predicted_probability,
            predicted_output,
            actual_output,
            is_correct,
            admin_notes,
            updated_on
        FROM prediction_feedback
        ORDER BY updated_on DESC
        """
    )

    rows = cursor.fetchall()
    connection.close()

    return [dict(row) for row in rows]


def get_feedback_accuracy_summary():
    """
    Returns feedback-based accuracy summary.
    """

    initialize_feedback_tables()

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("SELECT COUNT(*) AS count FROM prediction_feedback")
    total_feedback = cursor.fetchone()["count"]

    cursor.execute("SELECT COUNT(*) AS count FROM prediction_feedback WHERE is_correct = 1")
    correct_feedback = cursor.fetchone()["count"]

    cursor.execute("SELECT COUNT(*) AS count FROM prediction_feedback WHERE is_correct = 0")
    incorrect_feedback = cursor.fetchone()["count"]

    connection.close()

    if total_feedback == 0:
        feedback_accuracy = 0
    else:
        feedback_accuracy = round((correct_feedback / total_feedback) * 100, 2)

    return {
        "total_feedback": total_feedback,
        "correct_feedback": correct_feedback,
        "incorrect_feedback": incorrect_feedback,
        "feedback_accuracy": feedback_accuracy
    }


def get_predictions_without_feedback(limit=100):
    """
    Returns prediction records that do not yet have actual outcome feedback.
    """

    initialize_feedback_tables()

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT
            ph.prediction_id,
            ph.domain,
            ph.input_summary,
            ph.predicted_probability,
            ph.risk_level,
            ph.decision_output,
            ph.recommendation,
            ph.created_on
        FROM prediction_history ph
        LEFT JOIN prediction_feedback pf
            ON ph.prediction_id = pf.prediction_id
        WHERE pf.prediction_id IS NULL
        ORDER BY ph.created_on DESC
        LIMIT ?
        """,
        (limit,)
    )

    rows = cursor.fetchall()
    connection.close()

    return [dict(row) for row in rows]