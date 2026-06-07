import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

from src.admin_tools import handle_admin_dataset_retraining


from src.live_source_manager import (
    save_live_source,
    get_live_source,
    get_all_live_sources,
    clear_live_source,
    update_live_sync_status,
    live_sources_to_table
)

from src.live_data_connector import (
    process_live_data_source,
    live_data_help_text
)

from src.data_processor import get_domain_config

from src.data_quality import calculate_data_quality_report

from src.model_trainer import retrain_domain_model

from src.database_manager import add_model_training_record


from src.model_trainer import (
    get_model_version_files,
    get_model_backup_files
)

from src.recommendation_engine import (
    generate_advanced_recommendation,
    recommendation_to_text
)

from src.database_manager import (
    initialize_database,
    add_report_record,
    get_all_reports,
    get_reports_by_domain,
    add_prediction_history,
    get_prediction_history,
    get_database_summary,
    get_model_training_history,
    add_prediction_feedback,
    get_prediction_feedback,
    get_feedback_accuracy_summary,
    get_predictions_without_feedback
)

from src.pdf_report import (
    generate_and_save_pdf_report,
    read_pdf_file
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="NexaDecide",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# INITIAL SETUP
# =========================================================
initialize_database()

ADMIN_PASSWORD = "nexadmin123"

CHART_CONFIG = {
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "pan2d",
        "select2d",
        "lasso2d",
        "zoom2d",
        "autoScale2d",
        "toggleSpikelines",
        "hoverClosestCartesian",
        "hoverCompareCartesian"
    ],
    "toImageButtonOptions": {
        "format": "png",
        "filename": "nexadecide_chart",
        "height": 900,
        "width": 1500,
        "scale": 2
    }
}


if "admin_logged_in" not in st.session_state:
    st.session_state.admin_logged_in = False

if "latest_report_pdf" not in st.session_state:
    st.session_state.latest_report_pdf = None

if "latest_report_file_name" not in st.session_state:
    st.session_state.latest_report_file_name = None

if "latest_report_summary" not in st.session_state:
    st.session_state.latest_report_summary = None


# =========================================================
# DOMAIN CONFIGURATION
# =========================================================
DOMAIN_SETTINGS = {
    "Marketing": {
        "title": "📢 Marketing Decision Simulator",
        "subtitle": "Simulate campaign success using budget, duration, discount, channel, engagement, purchases, and target age.",
        "dataset": "datasets/marketing_data.csv",
        "model": "models/marketing_model.pkl",
        "target": "success",
        "prob_label": "Campaign Success Probability",
        "output_positive": "Success",
        "output_negative": "Failure",
        "button": "Run Marketing Simulation",
        "kpis": [
            ("📊", "Total Campaigns", "count"),
            ("✅", "Success Rate", "target_mean"),
            ("💰", "Average Budget", "budget_mean"),
            ("🏆", "Best Channel", "best_campaign_channel")
        ],
        "inputs": [
            ("budget", "Campaign Budget", "number", 10000, 200000, 80000, 5000),
            ("duration_days", "Campaign Duration Days", "number", 5, 60, 25, 1),
            ("discount_percent", "Discount Percentage", "number", 0, 50, 15, 1),
            ("campaign_channel", "Campaign Channel", "select", ["Email", "Social Media", "SMS", "TV Ads"]),
            ("customer_engagement", "Customer Engagement Score", "number", 1, 100, 60, 1),
            ("previous_purchases", "Previous Purchases", "number", 0, 20, 5, 1),
            ("target_age", "Target Age", "number", 18, 60, 30, 1)
        ],
        "analytics_bar": ("campaign_channel", "success", "Campaign Channel vs Success Rate"),
        "analytics_scatter": ("budget", "customer_engagement", "success", "Budget vs Customer Engagement"),
        "required_columns": "budget,duration_days,discount_percent,campaign_channel,customer_engagement,previous_purchases,target_age,success",
        "actual_options": ["Success", "Failure"]
    },

    "HR": {
        "title": "👥 HR Retention Simulator",
        "subtitle": "Simulate employee retention using experience, salary hike, workload, training, satisfaction, performance, and department.",
        "dataset": "datasets/hr_data.csv",
        "model": "models/hr_model.pkl",
        "target": "retention",
        "prob_label": "Retention Probability",
        "output_positive": "Retained",
        "output_negative": "May Leave",
        "button": "Run HR Simulation",
        "kpis": [
            ("🏢", "Total Employees", "count"),
            ("💼", "Retention Rate", "target_mean"),
            ("😊", "Avg Satisfaction", "job_satisfaction_mean"),
            ("⚡", "Avg Workload", "workload_score_mean")
        ],
        "inputs": [
            ("experience_years", "Experience Years", "number", 0, 25, 5, 1),
            ("salary_hike_percent", "Salary Hike Percentage", "number", 0, 35, 10, 1),
            ("workload_score", "Workload Score", "number", 1, 100, 50, 1),
            ("training_hours", "Training Hours", "number", 0, 100, 40, 1),
            ("job_satisfaction", "Job Satisfaction", "number", 1, 100, 65, 1),
            ("performance_score", "Performance Score", "number", 1, 100, 70, 1),
            ("department", "Department", "select", ["IT", "Sales", "HR", "Finance", "Operations"])
        ],
        "analytics_bar": ("department", "retention", "Department vs Retention Rate"),
        "analytics_scatter": ("job_satisfaction", "workload_score", "retention", "Job Satisfaction vs Workload"),
        "required_columns": "experience_years,salary_hike_percent,workload_score,training_hours,job_satisfaction,performance_score,department,retention",
        "actual_options": ["Retained", "May Leave"]
    },

    "Project Management": {
        "title": "📐 Project Management Simulator",
        "subtitle": "Simulate project success using team size, budget, duration, complexity, resource availability, previous delays, and project type.",
        "dataset": "datasets/project_data.csv",
        "model": "models/project_model.pkl",
        "target": "success",
        "prob_label": "Project Success Probability",
        "output_positive": "Success",
        "output_negative": "Risky",
        "button": "Run Project Simulation",
        "kpis": [
            ("📁", "Total Projects", "count"),
            ("✅", "Success Rate", "target_mean"),
            ("🔧", "Avg Complexity", "complexity_score_mean"),
            ("⚙️", "Avg Resources", "resource_availability_mean")
        ],
        "inputs": [
            ("team_size", "Team Size", "number", 2, 20, 8, 1),
            ("budget", "Project Budget", "number", 50000, 1000000, 300000, 25000),
            ("duration_days", "Project Duration Days", "number", 15, 365, 120, 1),
            ("complexity_score", "Complexity Score", "number", 1, 100, 50, 1),
            ("resource_availability", "Resource Availability", "number", 1, 100, 70, 1),
            ("previous_delay_count", "Previous Delay Count", "number", 0, 10, 2, 1),
            ("project_type", "Project Type", "select", ["Software", "Research", "Construction", "Event", "Business"])
        ],
        "analytics_bar": ("project_type", "success", "Project Type vs Success Rate"),
        "analytics_scatter": ("complexity_score", "resource_availability", "success", "Complexity vs Resource Availability"),
        "required_columns": "team_size,budget,duration_days,complexity_score,resource_availability,previous_delay_count,project_type,success",
        "actual_options": ["Success", "Risky"]
    }
}


# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

        * {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(0, 229, 255, 0.10), transparent 30%),
                radial-gradient(circle at top right, rgba(139, 92, 246, 0.14), transparent 28%),
                linear-gradient(135deg, #050816 0%, #08111f 48%, #050816 100%);
            color: #e5eefb;
        }

        .block-container {
            max-width: 1420px;
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
        }

        h1, h2, h3 {
            color: #f8fafc !important;
            letter-spacing: -0.03em;
        }

        p, label, span {
            color: #cbd5e1;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #060b18 0%, #081224 100%);
            border-right: 1px solid rgba(0, 229, 255, 0.12);
        }

        section[data-testid="stSidebar"] * {
            color: #dbeafe !important;
        }
         
        /* Force sidebar visible in deployed Streamlit app */
section[data-testid="stSidebar"] {
    display: block !important;
    visibility: visible !important;
    min-width: 300px !important;
    width: 300px !important;
    max-width: 300px !important;
    transform: translateX(0px) !important;
    left: 0 !important;
}

section[data-testid="stSidebar"] > div {
    display: block !important;
    visibility: visible !important;
}

[data-testid="stSidebarContent"] {
    display: block !important;
    visibility: visible !important;
}

[data-testid="collapsedControl"] {
    display: block !important;
    visibility: visible !important;
}

        .sidebar-brand {
            background: rgba(13, 20, 40, 0.82);
            border: 1px solid rgba(0, 229, 255, 0.14);
            border-radius: 20px;
            padding: 18px;
            margin-bottom: 18px;
        }

        .sidebar-title {
            font-size: 25px;
            font-weight: 950;
            color: #ffffff;
            line-height: 1.1;
        }

        .sidebar-subtitle {
            color: #94a3b8;
            font-size: 13px;
            margin-top: 8px;
            line-height: 1.5;
        }

        .hero {
            background:
                linear-gradient(135deg, rgba(13, 20, 40, 0.97), rgba(17, 28, 53, 0.86)),
                radial-gradient(circle at right, rgba(0, 229, 255, 0.14), transparent 30%);
            border: 1px solid rgba(0, 229, 255, 0.15);
            border-radius: 30px;
            padding: clamp(28px, 4vw, 42px) clamp(26px, 4vw, 38px);
            margin-bottom: 30px;
            box-shadow: 0 28px 90px rgba(0, 0, 0, 0.42);
            position: relative;
            overflow: hidden;
        }

        .hero::before {
            content: "";
            position: absolute;
            inset: 0;
            background-image:
                linear-gradient(rgba(255,255,255,0.022) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255,255,255,0.022) 1px, transparent 1px);
            background-size: 34px 34px;
            pointer-events: none;
        }

        .hero-title {
            position: relative;
            z-index: 2;
            font-size: clamp(40px, 6vw, 58px);
            font-weight: 950;
            color: #ffffff;
            letter-spacing: -0.05em;
            line-height: 1.08;
            margin-bottom: 10px;
            overflow-wrap: anywhere;
        }

        .hero-subtitle {
            position: relative;
            z-index: 2;
            color: #00e5ff;
            font-size: clamp(17px, 2.2vw, 20px);
            line-height: 1.3;
            font-weight: 800;
            letter-spacing: 0.02em;
            margin-bottom: 24px;
        }

        .hero-tagline {
            position: relative;
            z-index: 2;
            color: #f8fafc;
            font-size: clamp(20px, 2.8vw, 26px);
            line-height: 1.25;
            font-weight: 900;
            letter-spacing: 0.02em;
        }

        .domain-card {
            background: linear-gradient(135deg, rgba(13, 20, 40, 0.92), rgba(17, 28, 53, 0.74));
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 22px;
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 18px 45px rgba(0,0,0,0.28);
        }

        .domain-title {
            color: #ffffff;
            font-size: clamp(23px, 2.6vw, 30px);
            line-height: 1.2;
            font-weight: 950;
            white-space: normal;
            overflow-wrap: anywhere;
        }

        .domain-sub {
            color: #94a3b8;
            font-size: clamp(13px, 1.2vw, 15px);
            margin-top: 8px;
            line-height: 1.55;
            white-space: normal;
            overflow-wrap: anywhere;
        }

        .kpi-card {
            background: linear-gradient(145deg, rgba(21, 32, 64, 0.96), rgba(13, 20, 40, 0.96));
            border: 1px solid rgba(0, 229, 255, 0.13);
            border-radius: 20px;
            padding: 20px;
            min-height: 132px;
            text-align: center;
            box-shadow: 0 16px 42px rgba(0,0,0,0.28);
            overflow: visible;
        }

        .kpi-icon {
            font-size: 24px;
        }

        .kpi-value {
            color: white;
            font-size: clamp(22px, 2.2vw, 30px);
            line-height: 1.15;
            font-weight: 950;
            margin-top: 8px;
            white-space: normal;
            overflow-wrap: anywhere;
        }

        .kpi-label {
            color: #94a3b8;
            font-size: clamp(10px, 1vw, 12px);
            line-height: 1.3;
            text-transform: uppercase;
            letter-spacing: 0.10em;
            font-weight: 800;
            margin-top: 4px;
            white-space: normal;
            overflow-wrap: anywhere;
        }

        .panel {
            background: rgba(13, 20, 40, 0.84);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 22px;
            padding: 26px;
            margin-bottom: 28px;
            box-shadow: 0 18px 45px rgba(0,0,0,0.25);
        }

        .section-label {
            font-size: 12px;
            font-weight: 900;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: #00e5ff;
            margin-bottom: 18px;
        }

        .prediction-card {
            border-radius: 20px;
            padding: 28px;
            margin-bottom: 20px;
            background: linear-gradient(135deg, rgba(0,229,255,0.08), rgba(139,92,246,0.08));
            border: 1px solid rgba(0,229,255,0.18);
            min-height: 160px;
            overflow: visible;
        }

        .decision-card {
            border-radius: 20px;
            padding: 24px;
            margin-bottom: 20px;
            background: linear-gradient(135deg, rgba(16,185,129,0.10), rgba(0,229,255,0.08));
            border: 1px solid rgba(16,185,129,0.22);
            min-height: 160px;
            overflow: visible;
        }

        .insight-box {
            background: rgba(13,20,40,0.82);
            border: 1px solid rgba(0,229,255,0.14);
            border-radius: 18px;
            padding: 18px;
            margin-bottom: 16px;
        }

        .insight-title {
            color: #ffffff;
            font-size: 18px;
            font-weight: 900;
            margin-bottom: 10px;
        }

        .insight-list {
            color: #cbd5e1;
            line-height: 1.7;
            font-size: 14px;
        }

        .prob-label {
            color: #94a3b8;
            font-size: clamp(10px, 1vw, 12px);
            line-height: 1.35;
            text-transform: uppercase;
            letter-spacing: 0.14em;
            font-weight: 800;
            white-space: normal;
            overflow-wrap: anywhere;
        }

        .prob-value {
            color: #ffffff;
            font-size: clamp(34px, 5vw, 52px);
            line-height: 1.05;
            font-weight: 950;
            margin-top: 8px;
            white-space: normal;
            overflow-wrap: anywhere;
        }

        .decision-value {
            color: #ffffff;
            font-size: clamp(28px, 4vw, 40px);
            line-height: 1.12;
            font-weight: 950;
            margin-top: 8px;
            white-space: normal;
            overflow-wrap: anywhere;
        }

        .risk-badge {
            display: inline-block;
            padding: 8px 14px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 900;
            margin-top: 14px;
        }

        .risk-low {
            background: rgba(16,185,129,0.14);
            color: #34d399;
            border: 1px solid rgba(16,185,129,0.30);
        }

        .risk-medium {
            background: rgba(245,158,11,0.14);
            color: #fbbf24;
            border: 1px solid rgba(245,158,11,0.30);
        }

        .risk-high {
            background: rgba(251,113,133,0.14);
            color: #fb7185;
            border: 1px solid rgba(251,113,133,0.30);
        }

        .rec-box {
            background: rgba(139,92,246,0.08);
            border: 1px solid rgba(139,92,246,0.22);
            border-radius: 16px;
            padding: 18px;
            color: #dbeafe;
            line-height: 1.7;
            margin-top: 20px;
        }

        .report-ready {
            background: linear-gradient(135deg, rgba(16,185,129,0.14), rgba(0,229,255,0.10));
            border: 1px solid rgba(16,185,129,0.26);
            border-radius: 22px;
            padding: clamp(20px, 3vw, 26px);
            margin-bottom: 24px;
        }

        .report-title {
            font-size: clamp(24px, 3vw, 32px);
            line-height: 1.2;
            font-weight: 950;
            color: #ffffff;
            white-space: normal;
            overflow-wrap: anywhere;
        }

        .report-sub {
            color: #94a3b8;
            font-size: clamp(13px, 1.2vw, 15px);
            line-height: 1.55;
            margin-top: 8px;
            white-space: normal;
            overflow-wrap: anywhere;
        }

        .footer-box {
            background: rgba(13,20,40,0.78);
            border: 1px solid rgba(148,163,184,0.14);
            border-radius: 20px;
            padding: 22px;
            margin-top: 30px;
            color: #94a3b8;
            line-height: 1.7;
            text-align: center;
            font-size: 13px;
        }

        .custom-summary-card {
            background: linear-gradient(145deg, rgba(21, 32, 64, 0.96), rgba(13, 20, 40, 0.96));
            border: 1px solid rgba(0, 229, 255, 0.18);
            border-radius: 20px;
            padding: 22px;
            min-height: 145px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: 0 16px 42px rgba(0,0,0,0.28);
            overflow: visible;
        }

        .custom-summary-label {
            color: #cbd5e1;
            font-size: 15px;
            font-weight: 700;
            line-height: 1.35;
            margin-bottom: 12px;
            white-space: normal;
            overflow-wrap: anywhere;
        }

        .custom-summary-value {
            color: #ffffff;
            font-size: clamp(28px, 3.1vw, 42px);
            font-weight: 950;
            line-height: 1.12;
            white-space: normal;
            overflow-wrap: anywhere;
            word-break: normal;
        }

        .custom-summary-value.small-fit {
            font-size: clamp(24px, 2.6vw, 36px);
        }

        .dark-table-wrap {
            background: rgba(13, 20, 40, 0.92);
            border: 1px solid rgba(0, 229, 255, 0.18);
            border-radius: 18px;
            padding: 12px;
            overflow-x: auto;
            margin-top: 14px;
            margin-bottom: 20px;
        }

        .dark-table {
            width: 100%;
            border-collapse: collapse;
            color: #e5eefb;
            font-size: 14px;
            min-width: 900px;
        }

        .dark-table th {
            background: rgba(0, 229, 255, 0.12);
            color: #ffffff;
            font-weight: 900;
            text-align: left;
            padding: 13px 14px;
            border-bottom: 1px solid rgba(0, 229, 255, 0.18);
            white-space: nowrap;
        }

        .dark-table td {
            padding: 12px 14px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.12);
            color: #dbeafe;
            vertical-align: top;
        }

        .dark-table tr:nth-child(even) td {
            background: rgba(255, 255, 255, 0.025);
        }

        .dark-table tr:hover td {
            background: rgba(0, 229, 255, 0.06);
        }

        .status-correct {
            color: #34d399;
            font-weight: 900;
        }

        .status-incorrect {
            color: #fb7185;
            font-weight: 900;
        }

        div[data-baseweb="select"],
        div[data-baseweb="select"] *,
        .stSelectbox,
        .stSelectbox * {
            cursor: pointer !important;
            user-select: none !important;
        }

        .stSelectbox div[data-baseweb="select"] > div {
            background: rgba(13,20,40,0.96) !important;
            border: 1px solid rgba(0,229,255,0.18) !important;
            border-radius: 12px !important;
            color: #ffffff !important;
        }

        div[data-baseweb="popover"] {
            background: #0d1428 !important;
            border: 1px solid rgba(0,229,255,0.18) !important;
            border-radius: 12px !important;
            box-shadow: 0 18px 50px rgba(0,0,0,0.45) !important;
        }

        div[data-baseweb="popover"] ul {
            background: #0d1428 !important;
            border-radius: 12px !important;
        }

        div[data-baseweb="option"],
        li[role="option"] {
            background: #0d1428 !important;
            color: #e5eefb !important;
            cursor: pointer !important;
        }

        div[data-baseweb="option"]:hover,
        li[role="option"]:hover {
            background: #1a2850 !important;
            color: #ffffff !important;
        }

        div[data-baseweb="option"][aria-selected="true"],
        li[role="option"][aria-selected="true"] {
            background: rgba(0,229,255,0.18) !important;
            color: #ffffff !important;
        }

        .stNumberInput input,
        .stTextInput input,
        .stTextArea textarea {
            background: rgba(13,20,40,0.96) !important;
            color: #ffffff !important;
            border: 1px solid rgba(0,229,255,0.18) !important;
            border-radius: 12px !important;
        }

        .stTextArea textarea {
            min-height: 140px !important;
            caret-color: #00e5ff !important;
        }

        .stTextArea textarea:focus {
            border: 2px solid rgba(0, 229, 255, 0.75) !important;
            box-shadow: 0 0 0 3px rgba(0, 229, 255, 0.12) !important;
        }

        .stTextArea textarea::placeholder {
            color: #8fa3c7 !important;
            opacity: 1 !important;
        }

        div[data-testid="InputInstructions"] {
            color: #a7b7d3 !important;
            font-size: 12px !important;
            font-weight: 700 !important;
            line-height: 1.4 !important;
            margin-top: 7px !important;
            margin-bottom: 6px !important;
            padding-left: 4px !important;
            opacity: 1 !important;
            visibility: visible !important;
            position: relative !important;
            z-index: 999 !important;
        }

        div[data-testid="stFileUploaderDropzone"] {
            background: rgba(13, 20, 40, 0.96) !important;
            border: 1px dashed rgba(0, 229, 255, 0.35) !important;
            border-radius: 16px !important;
            padding: 22px !important;
            min-height: 112px !important;
            display: flex !important;
            align-items: center !important;
        }

        div[data-testid="stFileUploaderDropzone"] * {
            color: #e5eefb !important;
        }

        div[data-testid="stFileUploaderDropzone"] small {
            color: #94a3b8 !important;
        }

        div[data-testid="stFileUploaderFile"] {
            background: rgba(17, 28, 53, 0.96) !important;
            border: 1px solid rgba(0, 229, 255, 0.22) !important;
            border-radius: 14px !important;
            padding: 8px !important;
        }

        div[data-testid="stFileUploaderFile"] * {
            color: #e5eefb !important;
        }

        div[data-testid="stJson"] {
            background: rgba(13, 20, 40, 0.96) !important;
            border: 1px solid rgba(0, 229, 255, 0.16) !important;
            border-radius: 14px !important;
            padding: 14px !important;
        }

        div[data-testid="stJson"] * {
            color: #e5eefb !important;
        }

        .stButton > button,
        .stFormSubmitButton > button {
            cursor: pointer !important;
            background: linear-gradient(135deg, #00e5ff, #8b5cf6) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 14px !important;
            min-height: 52px;
            font-weight: 900 !important;
            transition: 0.22s ease;
        }

        .stButton > button:hover,
        .stFormSubmitButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 18px 44px rgba(0,229,255,0.22);
        }

        .stDownloadButton > button {
            cursor: pointer !important;
            background: linear-gradient(135deg, #10b981, #00e5ff) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 14px !important;
            min-height: 52px;
            font-weight: 900 !important;
            transition: 0.22s ease;
        }

        .stDownloadButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 18px 44px rgba(16,185,129,0.22);
        }

        .stTabs [data-baseweb="tab"] {
            cursor: pointer !important;
            font-weight: 800;
        }

        .stDataFrame {
            border-radius: 16px;
            overflow: hidden;
        }

        div[data-testid="stMetric"] {
            background: rgba(13,20,40,0.90);
            border: 1px solid rgba(0,229,255,0.12);
            border-radius: 16px;
            padding: 16px;
            min-height: 132px;
            overflow: visible;
        }

        div[data-testid="stMetricValue"] {
            color: #ffffff !important;
            font-weight: 900 !important;
            font-size: clamp(30px, 4.2vw, 52px) !important;
            line-height: 1.05 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            word-break: normal !important;
            overflow-wrap: anywhere !important;
            max-width: 100% !important;
        }

        div[data-testid="stMetricLabel"] {
            color: #94a3b8 !important;
            font-size: clamp(13px, 1.1vw, 16px) !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            word-break: normal !important;
            overflow-wrap: anywhere !important;
        }


        /* =========================================================
           FINAL ADMIN UI POLISH FIX
           Fixes:
           - Quality Score / Excellent text wrapping badly
           - Metric value truncation
           - Target distribution white JSON box
           - Model versioning path readability
        ========================================================= */

        .quality-card {
            background: linear-gradient(145deg, rgba(21, 32, 64, 0.96), rgba(13, 20, 40, 0.96));
            border: 1px solid rgba(0, 229, 255, 0.18);
            border-radius: 20px;
            padding: 22px;
            min-height: 145px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: 0 16px 42px rgba(0,0,0,0.28);
        }

        .quality-label {
            color: #cbd5e1;
            font-size: 15px;
            font-weight: 800;
            line-height: 1.3;
            margin-bottom: 12px;
        }

        .quality-value {
            color: #ffffff;
            font-size: clamp(30px, 3vw, 42px);
            font-weight: 950;
            line-height: 1.08;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: clip;
        }

        .quality-value.medium {
            font-size: clamp(26px, 2.6vw, 36px);
            white-space: normal;
            overflow-wrap: normal;
            word-break: keep-all;
        }

        .version-path-card {
            background: rgba(13, 20, 40, 0.96);
            border: 1px solid rgba(0, 229, 255, 0.18);
            border-radius: 18px;
            padding: 18px;
            min-height: 120px;
            margin-bottom: 18px;
            box-shadow: 0 16px 42px rgba(0,0,0,0.22);
        }

        .version-path-label {
            color: #00e5ff;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            font-weight: 900;
            margin-bottom: 10px;
        }

        .version-path-value {
            color: #dbeafe;
            font-size: 14px;
            line-height: 1.55;
            overflow-wrap: anywhere;
            word-break: break-word;
        }

        .compact-metric-card {
            background: linear-gradient(145deg, rgba(21, 32, 64, 0.96), rgba(13, 20, 40, 0.96));
            border: 1px solid rgba(0, 229, 255, 0.18);
            border-radius: 20px;
            padding: 20px;
            min-height: 130px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }

        .compact-metric-label {
            color: #cbd5e1;
            font-size: 15px;
            font-weight: 800;
            margin-bottom: 10px;
        }

        .compact-metric-value {
            color: #ffffff;
            font-size: clamp(30px, 3.4vw, 46px);
            font-weight: 950;
            line-height: 1.08;
            white-space: nowrap;
        }



        /* =========================================================
           GLOBAL TEXT VISIBILITY FIX - FINAL SAFE VERSION
           Applies to all cards/metric/value boxes across the website.
        ========================================================= */

        .kpi-card,
        .custom-summary-card,
        .quality-card,
        .compact-metric-card,
        .prediction-card,
        .decision-card,
        .version-path-card,
        div[data-testid="stMetric"] {
            overflow: visible !important;
            min-width: 0 !important;
            word-break: normal !important;
            overflow-wrap: anywhere !important;
        }

        .kpi-card *,
        .custom-summary-card *,
        .quality-card *,
        .compact-metric-card *,
        .prediction-card *,
        .decision-card *,
        .version-path-card *,
        div[data-testid="stMetric"] * {
            max-width: 100% !important;
            overflow: visible !important;
            text-overflow: unset !important;
            white-space: normal !important;
            word-break: normal !important;
            overflow-wrap: anywhere !important;
            box-sizing: border-box !important;
        }

        .kpi-card,
        .custom-summary-card,
        .quality-card,
        .compact-metric-card {
            min-height: 155px !important;
            padding: 20px !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
        }

        .kpi-label,
        .custom-summary-label,
        .quality-label,
        .compact-metric-label,
        .prob-label,
        div[data-testid="stMetricLabel"] {
            color: #cbd5e1 !important;
            font-size: clamp(12px, 1vw, 15px) !important;
            line-height: 1.35 !important;
            font-weight: 800 !important;
            margin-bottom: 10px !important;
            letter-spacing: normal !important;
            white-space: normal !important;
        }

        .kpi-value,
        .custom-summary-value,
        .quality-value,
        .compact-metric-value,
        div[data-testid="stMetricValue"] {
            color: #ffffff !important;
            font-size: clamp(22px, 2.35vw, 36px) !important;
            line-height: 1.15 !important;
            font-weight: 950 !important;
            white-space: normal !important;
            overflow-wrap: anywhere !important;
            word-break: normal !important;
            text-overflow: unset !important;
        }

        .quality-value {
            font-size: clamp(22px, 2.25vw, 34px) !important;
        }

        .quality-value.medium,
        .custom-summary-value.small-fit {
            font-size: clamp(21px, 2vw, 31px) !important;
            line-height: 1.15 !important;
        }

        .compact-metric-value {
            font-size: clamp(22px, 2.35vw, 34px) !important;
        }

        .prob-value {
            font-size: clamp(30px, 4vw, 48px) !important;
            line-height: 1.08 !important;
            white-space: normal !important;
            overflow-wrap: anywhere !important;
        }

        .decision-value {
            font-size: clamp(26px, 3.4vw, 38px) !important;
            line-height: 1.12 !important;
            white-space: normal !important;
            overflow-wrap: anywhere !important;
        }

        .version-path-value {
            font-size: clamp(12px, 1.1vw, 14px) !important;
            line-height: 1.55 !important;
            white-space: normal !important;
            overflow-wrap: anywhere !important;
            word-break: break-word !important;
        }

        .hero-title {
            font-size: clamp(38px, 5.5vw, 56px) !important;
            line-height: 1.08 !important;
            white-space: normal !important;
            overflow-wrap: anywhere !important;
        }

        .report-title,
        .domain-title,
        h1, h2, h3 {
            white-space: normal !important;
            overflow-wrap: anywhere !important;
            line-height: 1.18 !important;
        }

        @media (max-width: 1200px) {
            .kpi-value,
            .custom-summary-value,
            .quality-value,
            .compact-metric-value,
            div[data-testid="stMetricValue"] {
                font-size: clamp(21px, 2.1vw, 31px) !important;
            }

            .kpi-label,
            .custom-summary-label,
            .quality-label,
            .compact-metric-label,
            div[data-testid="stMetricLabel"] {
                font-size: 12px !important;
            }
        }

        @media (max-width: 900px) {
            .kpi-card,
            .custom-summary-card,
            .quality-card,
            .compact-metric-card {
                min-height: 130px !important;
            }

            .kpi-value,
            .custom-summary-value,
            .quality-value,
            .compact-metric-value,
            div[data-testid="stMetricValue"] {
                font-size: 26px !important;
            }
        }



        /* =========================================================
           LIVE DATA INTEGRATION COLOR POLISH
           Fixes:
           - Required columns white code box
           - Low contrast expander/code text
           - Textarea border/background
           - Streamlit alert colors
           - Better live data section readability
        ========================================================= */

        div[data-testid="stExpander"] {
            background: rgba(13, 20, 40, 0.82) !important;
            border: 1px solid rgba(0, 229, 255, 0.14) !important;
            border-radius: 16px !important;
            overflow: hidden !important;
        }

        div[data-testid="stExpander"] details {
            background: transparent !important;
        }

        div[data-testid="stExpander"] summary {
            background: rgba(17, 28, 53, 0.88) !important;
            color: #e5eefb !important;
            font-weight: 800 !important;
            border-radius: 14px !important;
            padding: 14px 18px !important;
        }

        div[data-testid="stExpander"] summary * {
            color: #e5eefb !important;
        }

        div[data-testid="stExpander"] div[role="button"] {
            color: #e5eefb !important;
        }

        .stCodeBlock,
        div[data-testid="stCodeBlock"] {
            background: rgba(13, 20, 40, 0.96) !important;
            border: 1px solid rgba(0, 229, 255, 0.18) !important;
            border-radius: 16px !important;
            overflow-x: auto !important;
        }

        .stCodeBlock pre,
        div[data-testid="stCodeBlock"] pre {
            background: rgba(13, 20, 40, 0.96) !important;
            color: #dbeafe !important;
            border-radius: 16px !important;
            padding: 16px !important;
            white-space: pre-wrap !important;
            word-break: break-word !important;
            overflow-wrap: anywhere !important;
        }

        .stCodeBlock code,
        div[data-testid="stCodeBlock"] code {
            color: #dbeafe !important;
            background: transparent !important;
            font-size: 14px !important;
            line-height: 1.55 !important;
        }

        pre {
            background: rgba(13, 20, 40, 0.96) !important;
            color: #dbeafe !important;
            border: 1px solid rgba(0, 229, 255, 0.18) !important;
            border-radius: 16px !important;
            padding: 16px !important;
            white-space: pre-wrap !important;
            word-break: break-word !important;
        }

        code {
            color: #dbeafe !important;
            background: transparent !important;
        }

        .stTextArea textarea {
            background: rgba(13, 20, 40, 0.98) !important;
            color: #ffffff !important;
            border: 1px solid rgba(0, 229, 255, 0.30) !important;
            border-radius: 16px !important;
            min-height: 120px !important;
            caret-color: #00e5ff !important;
            box-shadow: none !important;
        }

        .stTextArea textarea:focus {
            border: 2px solid rgba(0, 229, 255, 0.75) !important;
            box-shadow: 0 0 0 3px rgba(0, 229, 255, 0.12) !important;
        }

        .stTextArea textarea::placeholder {
            color: #9fb2d4 !important;
            opacity: 1 !important;
        }

        div[data-testid="stAlert"] {
            background: rgba(13, 20, 40, 0.92) !important;
            color: #e5eefb !important;
            border: 1px solid rgba(0, 229, 255, 0.16) !important;
            border-radius: 16px !important;
        }

        div[data-testid="stAlert"] * {
            color: #e5eefb !important;
        }

        div[data-testid="stNotification"] {
            background: rgba(13, 20, 40, 0.96) !important;
            color: #e5eefb !important;
            border: 1px solid rgba(0, 229, 255, 0.16) !important;
            border-radius: 16px !important;
        }

        div[data-testid="stMarkdownContainer"] p {
            color: #cbd5e1 !important;
            line-height: 1.6 !important;
        }

        .live-status-note {
            background: linear-gradient(135deg, rgba(0, 229, 255, 0.08), rgba(139, 92, 246, 0.08));
            border: 1px solid rgba(0, 229, 255, 0.18);
            border-radius: 18px;
            padding: 18px;
            color: #dbeafe;
            line-height: 1.7;
            margin: 18px 0;
        }

        .live-status-note b {
            color: #ffffff;
        }


        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# LOADING FUNCTIONS
# =========================================================
@st.cache_resource(show_spinner=False)
def load_model(path):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_csv(path):
    return pd.read_csv(path)



def get_active_dataset_path(domain, default_dataset_path):
    """
    Returns latest retrained/live dataset path if available.
    Otherwise returns default synthetic dataset path.

    This makes Data Intelligence graphs update after:
    - Admin dataset upload & retrain
    - Live data sync & retrain
    """

    domain_file_map = {
        "Marketing": "Marketing_latest_uploaded_data.csv",
        "HR": "HR_latest_uploaded_data.csv",
        "Project Management": "Project_Management_latest_uploaded_data.csv"
    }

    latest_file_name = domain_file_map.get(domain)

    if latest_file_name is None:
        return default_dataset_path

    latest_dataset_path = Path("uploaded_data") / latest_file_name

    if latest_dataset_path.exists():
        return str(latest_dataset_path)

    return default_dataset_path


# =========================================================
# UI HELPERS
# =========================================================
def show_hero():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-title">NexaDecide</div>
            <div class="hero-subtitle">AI Decision Intelligence Platform</div>
            <div class="hero-tagline">Simulate. Predict. Decide.</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_domain_header(title, subtitle):
    st.markdown(
        f"""
        <div class="domain-card">
            <div class="domain-title">{title}</div>
            <div class="domain-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def kpi_card(icon, value, label):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-icon">{icon}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def custom_summary_card(label, value, small=False):
    size_class = "small-fit" if small else ""

    st.markdown(
        f"""
        <div class="custom-summary-card">
            <div class="custom-summary-label">{label}</div>
            <div class="custom-summary-value {size_class}">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_dark_table(df, max_rows=50):
    if df is None or df.empty:
        st.info("No records found.")
        return

    display_df = df.head(max_rows).copy()

    if "is_correct" in display_df.columns:
        display_df["result"] = display_df["is_correct"].apply(
            lambda value: "Correct" if int(value) == 1 else "Incorrect"
        )

    html_table = display_df.to_html(
        index=False,
        escape=True,
        classes="dark-table"
    )

    html_table = html_table.replace(
        "<td>Correct</td>",
        '<td><span class="status-correct">Correct</span></td>'
    )

    html_table = html_table.replace(
        "<td>Incorrect</td>",
        '<td><span class="status-incorrect">Incorrect</span></td>'
    )

    st.markdown(
        f"""
        <div class="dark-table-wrap">
            {html_table}
        </div>
        """,
        unsafe_allow_html=True
    )


def get_risk_level(probability):
    if probability >= 75:
        return "Low Risk", "🟢", "risk-low"
    if probability >= 50:
        return "Medium Risk", "🟡", "risk-medium"
    return "High Risk", "🔴", "risk-high"


def show_insight_list(title, items):
    if not items:
        st.markdown(
            f"""
            <div class="insight-box">
                <div class="insight-title">{title}</div>
                <div class="insight-list">No major items detected.</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        return

    html_items = "".join([f"<li>{item}</li>" for item in items])

    st.markdown(
        f"""
        <div class="insight-box">
            <div class="insight-title">{title}</div>
            <ul class="insight-list">{html_items}</ul>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_quality_report(quality_report):
    if quality_report is None:
        st.info("No data quality report available.")
        return

    st.markdown("### Data Quality Intelligence")

    q1, q2, q3, q4 = st.columns(4)

    with q1:
        quality_card("Quality Score", f"{quality_report['overall_score']} / 100")

    with q2:
        quality_card("Quality Status", quality_report["status"], medium=True)

    with q3:
        quality_card("Missing Data", f"{quality_report['missing_percentage']}%")

    with q4:
        quality_card("Outliers", f"{quality_report['outlier_percentage']}%")

    st.markdown(
        f"""
        <div class="rec-box">
            <b>Dataset Quality Message:</b><br>
            {quality_report["status_message"]}
        </div>
        """,
        unsafe_allow_html=True
    )

    q5, q6 = st.columns(2)

    with q5:
        show_insight_list("⚠️ Data Quality Warnings", quality_report["warnings"])

    with q6:
        show_insight_list("✅ Positive Data Observations", quality_report["positives"])

    st.markdown("### Component-Level Quality Scores")

    component_df = pd.DataFrame(
        [
            {"Component": key, "Score": value}
            for key, value in quality_report["component_scores"].items()
        ]
    )

    show_dark_table(component_df)

    st.markdown("### Target Class Distribution")

    target_distribution_df = pd.DataFrame(
        [
            {"Class": key, "Percentage": value}
            for key, value in quality_report["target_class_percentages"].items()
        ]
    )

    show_dark_table(target_distribution_df)


def show_prediction_result(domain, prediction, probability, recommendation_result):
    settings = DOMAIN_SETTINGS[domain]
    risk_text, risk_icon, risk_class = get_risk_level(probability)
    output = settings["output_positive"] if prediction == 1 else settings["output_negative"]

    c1, c2 = st.columns([1, 1])

    with c1:
        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="prob-label">{settings['prob_label']}</div>
                <div class="prob-value">{probability:.2f}%</div>
                <span class="risk-badge {risk_class}">{risk_icon} {risk_text}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            f"""
            <div class="decision-card">
                <div class="prob-label">Predicted Output</div>
                <div class="decision-value">{output}</div>
                <div style="margin-top:14px;color:#cbd5e1;font-size:14px;line-height:1.6;">
                    This is the final predicted class generated by the trained machine learning model.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        f"""
        <div class="rec-box">
            <b>Decision Summary:</b><br>
            {recommendation_result["final_summary"]}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown('<div class="panel"><div class="section-label">Explainable AI & Action Plan</div>', unsafe_allow_html=True)

    a1, a2 = st.columns(2)

    with a1:
        show_insight_list("⚠️ Risk Factors", recommendation_result["risk_factors"])
        show_insight_list("✅ Positive Factors", recommendation_result["positive_factors"])

    with a2:
        show_insight_list("🎯 Recommended Action Plan", recommendation_result["action_plan"])
        show_insight_list("📌 Business Rules Triggered", recommendation_result["business_rules"])

    st.markdown("</div>", unsafe_allow_html=True)

    return risk_text, output



def quality_card(label, value, medium=False):
    value_class = "medium" if medium else ""

    st.markdown(
        f"""
        <div class="quality-card">
            <div class="quality-label">{label}</div>
            <div class="quality-value {value_class}">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def version_path_card(label, value):
    st.markdown(
        f"""
        <div class="version-path-card">
            <div class="version-path-label">{label}</div>
            <div class="version-path-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def compact_metric_card(label, value):
    st.markdown(
        f"""
        <div class="compact-metric-card">
            <div class="compact-metric-label">{label}</div>
            <div class="compact-metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# MODEL AND CHART HELPERS
# =========================================================
def predict_result(model_package, input_data):
    model = model_package["model"]
    encoders = model_package["encoders"]
    features = model_package["features"]

    input_df = pd.DataFrame([input_data])

    for col, encoder in encoders.items():
        if col in input_df.columns:
            input_df[col] = encoder.transform(input_df[col].astype(str))

    input_df = input_df[features]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1] * 100

    return prediction, probability


def styled_fig(fig, title):
    fig.update_layout(
        title=title,
        height=500,
        paper_bgcolor="#0d1428",
        plot_bgcolor="#111827",
        font=dict(color="#ffffff", size=14),
        title_font=dict(color="#ffffff", size=21),
        margin=dict(l=105, r=85, t=90, b=85),
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.12)",
            tickfont=dict(size=13, color="#ffffff"),
            title_font=dict(size=15, color="#ffffff"),
            automargin=True,
            zerolinecolor="rgba(255,255,255,0.18)"
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.12)",
            tickfont=dict(size=13, color="#ffffff"),
            title_font=dict(size=15, color="#ffffff"),
            automargin=True,
            zerolinecolor="rgba(255,255,255,0.18)"
        ),
        legend=dict(
            bgcolor="#0d1428",
            bordercolor="rgba(255,255,255,0.22)",
            borderwidth=1,
            font=dict(size=13, color="#ffffff")
        )
    )
    return fig


def show_scenario_chart(scenario_df, title):
    fig = px.bar(
        scenario_df,
        x="Scenario",
        y="Probability",
        text="Probability",
        color="Scenario",
        color_discrete_sequence=["#00e5ff", "#8b5cf6", "#fb7185"]
    )

    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        textfont=dict(size=17, color="#ffffff"),
        cliponaxis=False
    )

    fig.update_layout(
        yaxis=dict(range=[0, 118], ticksuffix="%"),
        showlegend=False,
        bargap=0.38
    )

    fig = styled_fig(fig, title)
    st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)


def analytics_bar(data, x_col, y_col, title):
    grouped = data.groupby(x_col)[y_col].mean().reset_index()
    grouped = grouped.sort_values(by=y_col, ascending=True)

    fig = px.bar(
        grouped,
        x=y_col,
        y=x_col,
        orientation="h",
        color=x_col,
        text=y_col,
        color_discrete_sequence=["#00e5ff", "#8b5cf6", "#10b981", "#f59e0b", "#fb7185"]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside",
        textfont=dict(size=15, color="#ffffff"),
        cliponaxis=False
    )

    fig.update_layout(
        showlegend=False,
        xaxis=dict(range=[0, max(grouped[y_col].max() * 1.25, 1)]),
        margin=dict(l=150, r=95, t=85, b=70)
    )

    fig = styled_fig(fig, title)
    st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)


def analytics_scatter(data, x_col, y_col, hue_col, title):
    fig = px.scatter(
        data,
        x=x_col,
        y=y_col,
        color=hue_col,
        opacity=0.80,
        color_discrete_sequence=["#00e5ff", "#fb7185"]
    )

    fig.update_traces(
        marker=dict(size=7, line=dict(width=0.6, color="#ffffff"))
    )

    fig.update_layout(
        margin=dict(l=95, r=70, t=85, b=80)
    )

    fig = styled_fig(fig, title)
    st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)


def show_model_metrics(model_package):
    metrics = model_package["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", metrics["accuracy"])
    c2.metric("Precision", metrics["precision"])
    c3.metric("Recall", metrics["recall"])
    c4.metric("F1 Score", metrics["f1_score"])


# =========================================================
# BUSINESS LOGIC
# =========================================================
def make_scenarios(domain, current_input):
    if domain == "Marketing":
        optimized = {
            **current_input,
            "budget": min(current_input["budget"] + 30000, 200000),
            "duration_days": min(current_input["duration_days"] + 10, 60),
            "discount_percent": min(current_input["discount_percent"] + 10, 50),
            "campaign_channel": "Social Media",
            "customer_engagement": min(current_input["customer_engagement"] + 20, 100),
            "previous_purchases": min(current_input["previous_purchases"] + 3, 20)
        }
        risky = {
            **current_input,
            "budget": max(current_input["budget"] - 30000, 10000),
            "duration_days": max(current_input["duration_days"] - 10, 5),
            "discount_percent": max(current_input["discount_percent"] - 10, 0),
            "customer_engagement": max(current_input["customer_engagement"] - 25, 1),
            "previous_purchases": max(current_input["previous_purchases"] - 3, 0)
        }
        return [("Current", current_input), ("Optimized", optimized), ("Risky", risky)]

    if domain == "HR":
        improved = {
            **current_input,
            "salary_hike_percent": min(current_input["salary_hike_percent"] + 8, 35),
            "workload_score": max(current_input["workload_score"] - 20, 1),
            "training_hours": min(current_input["training_hours"] + 25, 100),
            "job_satisfaction": min(current_input["job_satisfaction"] + 20, 100),
            "performance_score": min(current_input["performance_score"] + 10, 100)
        }
        risky = {
            **current_input,
            "salary_hike_percent": max(current_input["salary_hike_percent"] - 5, 0),
            "workload_score": min(current_input["workload_score"] + 25, 100),
            "training_hours": max(current_input["training_hours"] - 20, 0),
            "job_satisfaction": max(current_input["job_satisfaction"] - 25, 1),
            "performance_score": max(current_input["performance_score"] - 15, 1)
        }
        return [("Current", current_input), ("Improved", improved), ("Risky", risky)]

    better = {
        **current_input,
        "team_size": min(current_input["team_size"] + 3, 20),
        "budget": min(current_input["budget"] + 150000, 1000000),
        "duration_days": min(current_input["duration_days"] + 30, 365),
        "complexity_score": max(current_input["complexity_score"] - 20, 1),
        "resource_availability": min(current_input["resource_availability"] + 20, 100),
        "previous_delay_count": max(current_input["previous_delay_count"] - 2, 0)
    }
    risky = {
        **current_input,
        "team_size": max(current_input["team_size"] - 3, 2),
        "budget": max(current_input["budget"] - 150000, 50000),
        "duration_days": max(current_input["duration_days"] - 30, 15),
        "complexity_score": min(current_input["complexity_score"] + 25, 100),
        "resource_availability": max(current_input["resource_availability"] - 25, 1),
        "previous_delay_count": min(current_input["previous_delay_count"] + 3, 10)
    }
    return [("Current", current_input), ("Better", better), ("Risky", risky)]


def save_prediction_and_report(
    domain,
    input_values,
    probability,
    risk_text,
    decision_output,
    recommendation_text,
    scenario_df,
    model_package
):
    report_result = generate_and_save_pdf_report(
        domain=domain,
        input_values=input_values,
        probability=probability,
        risk_level=risk_text,
        decision_output=decision_output,
        recommendation=recommendation_text,
        scenario_df=scenario_df,
        metrics=model_package["metrics"]
    )

    add_report_record(
        domain=domain,
        file_name=report_result["file_name"],
        file_path=report_result["file_path"],
        predicted_probability=probability,
        risk_level=risk_text,
        decision_output=decision_output
    )

    add_prediction_history(
        domain=domain,
        input_summary=json.dumps(input_values),
        predicted_probability=probability,
        risk_level=risk_text,
        decision_output=decision_output,
        recommendation=recommendation_text
    )

    st.session_state.latest_report_pdf = report_result["pdf_bytes"]
    st.session_state.latest_report_file_name = report_result["file_name"]
    st.session_state.latest_report_summary = {
        "domain": domain,
        "probability": probability,
        "risk_level": risk_text,
        "decision_output": decision_output
    }


# =========================================================
# PAGE FUNCTIONS
# =========================================================
def report_summary_card(label, value):
    st.markdown(
        f"""
        <div class="kpi-card" style="display:flex;flex-direction:column;justify-content:center;min-height:155px;">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_report_center():
    st.markdown(
        """
        <div class="report-ready">
            <div class="report-title">📄 Report Center</div>
            <div class="report-sub">
                Latest generated report quick access. Full report history is available only inside Admin Panel.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.session_state.latest_report_pdf is None:
        st.info("No latest report in this session. Run a prediction first or open Admin Panel for stored reports.")
        return

    summary = st.session_state.latest_report_summary

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        report_summary_card("Domain", summary["domain"])

    with c2:
        report_summary_card("Probability", f"{summary['probability']:.2f}%")

    with c3:
        report_summary_card("Risk Level", summary["risk_level"])

    with c4:
        report_summary_card("Output", summary["decision_output"])

    st.markdown(
        '<div class="panel"><div class="section-label">Download Latest Session PDF</div>',
        unsafe_allow_html=True
    )

    st.download_button(
        label="Download Latest PDF Report",
        data=st.session_state.latest_report_pdf,
        file_name=st.session_state.latest_report_file_name,
        mime="application/pdf",
        width="stretch"
    )

    st.markdown("</div>", unsafe_allow_html=True)


def show_admin_panel():
    st.markdown(
        """
        <div class="report-ready">
            <div class="report-title">🔐 Admin Panel</div>
            <div class="report-sub">
                Admin-only area for stored reports, prediction history, dataset upload, model retraining, and actual outcome feedback.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if not st.session_state.admin_logged_in:
        st.markdown('<div class="panel"><div class="section-label">Admin Login</div>', unsafe_allow_html=True)

        with st.form("admin_login_form", clear_on_submit=False):
            password = st.text_input("Enter admin password", type="password")
            login_submit = st.form_submit_button("Login as Admin", width="stretch")

        if login_submit:
            if password == ADMIN_PASSWORD:
                st.session_state.admin_logged_in = True
                st.success("Admin login successful.")
                st.rerun()
            else:
                st.error("Invalid admin password.")

        st.markdown("</div>", unsafe_allow_html=True)
        return

    summary = get_database_summary()

    c1, c2, c3 = st.columns(3)
    c1.metric("Stored Reports", summary["reports_count"])
    c2.metric("Prediction Records", summary["predictions_count"])
    c3.metric("Training Records", summary["training_count"])

    admin_tab1, admin_tab2, admin_tab3, admin_tab4, admin_tab5, admin_tab6 = st.tabs(
        [
            "Stored Reports",
            "Prediction History",
            "Dataset Upload & Retrain",
            "Training History",
            "Feedback Loop",
            "Live Data Integration"
        ]
    )

    with admin_tab1:
        st.markdown('<div class="panel"><div class="section-label">Stored PDF Reports</div>', unsafe_allow_html=True)

        filter_domain = st.selectbox(
            "Filter reports by domain",
            ["All", "Marketing", "HR", "Project Management"]
        )

        reports = get_all_reports() if filter_domain == "All" else get_reports_by_domain(filter_domain)

        if not reports:
            st.info("No stored reports found.")
        else:
            reports_df = pd.DataFrame(reports)
            show_dark_table(reports_df)

            selected_report_id = st.selectbox(
                "Select report ID to download",
                reports_df["report_id"].tolist()
            )

            selected_report = reports_df[
                reports_df["report_id"] == selected_report_id
            ].iloc[0].to_dict()

            pdf_bytes = read_pdf_file(selected_report["file_path"])

            if pdf_bytes is None:
                st.error("PDF file not found in reports folder.")
            else:
                st.download_button(
                    label=f"Download {selected_report['file_name']}",
                    data=pdf_bytes,
                    file_name=selected_report["file_name"],
                    mime="application/pdf",
                    width="stretch"
                )

        st.markdown("</div>", unsafe_allow_html=True)

    with admin_tab2:
        st.markdown('<div class="panel"><div class="section-label">Recent Prediction History</div>', unsafe_allow_html=True)

        history = get_prediction_history(limit=50)

        if history:
            show_dark_table(pd.DataFrame(history))
        else:
            st.info("No prediction history found.")

        st.markdown("</div>", unsafe_allow_html=True)

    with admin_tab3:
        st.markdown('<div class="panel"><div class="section-label">Upload Real Dataset & Retrain Model</div>', unsafe_allow_html=True)

        st.write(
            """
            Upload a real business CSV dataset for the selected domain.
            The system validates columns, cleans missing values, removes duplicates,
            checks dataset quality, retrains the selected domain model, saves the updated model, and stores training history.
            """
        )

        retrain_domain = st.selectbox(
            "Select domain for retraining",
            ["Marketing", "HR", "Project Management"],
            key="admin_retrain_domain"
        )

        uploaded_file = st.file_uploader(
            "Upload CSV dataset",
            type=["csv"],
            key="admin_dataset_upload"
        )

        with st.expander("Required CSV columns"):
            st.code(DOMAIN_SETTINGS[retrain_domain]["required_columns"])

        retrain_clicked = st.button("Validate Dataset, Check Quality & Retrain Model", width="stretch")

        if retrain_clicked:
            if uploaded_file is None:
                st.error("Please upload a CSV file first.")
            else:
                with st.spinner("Processing dataset, checking data quality, and retraining model..."):
                    result = handle_admin_dataset_retraining(
                        uploaded_file=uploaded_file,
                        domain_name=retrain_domain
                    )

                if not result["success"]:
                    st.error(result["message"])
                else:
                    st.success(result["message"])

                    dataset_summary = result["dataset_summary"]
                    quality_report = result["quality_report"]
                    training_result = result["training_result"]
                    metrics = training_result["metrics"]

                    st.markdown("### Dataset Summary")
                    s1, s2, s3, s4 = st.columns(4)
                    s1.metric("Rows", dataset_summary["rows"])
                    s2.metric("Columns", dataset_summary["columns"])
                    s3.metric("Missing Values", dataset_summary["missing_values"])
                    s4.metric("Duplicate Rows", dataset_summary["duplicate_rows"])

                    show_quality_report(quality_report)

                    st.markdown("### New Model Metrics")
                    m1, m2, m3, m4 = st.columns(4)

                    with m1:
                        compact_metric_card("Accuracy", metrics["accuracy"])

                    with m2:
                        compact_metric_card("Precision", metrics["precision"])

                    with m3:
                        compact_metric_card("Recall", metrics["recall"])

                    with m4:
                        compact_metric_card("F1 Score", metrics["f1_score"])

                    st.markdown("### Cleaned Dataset Preview")
                    show_dark_table(result["cleaned_data"].head(20))

                    st.markdown("### Model Versioning Details")

                    v1, v2 = st.columns(2)

                    with v1:
                        version_path_card("Active Model Path", training_result["active_model_path"])
                        version_path_card("Versioned Model Path", training_result["versioned_model_path"])

                    with v2:
                        version_path_card("Versioned Dataset Path", training_result["versioned_dataset_path"])

                        if training_result["backup_model_path"] is None:
                            version_path_card("Previous Model Backup", "No previous active model was found for backup.")
                        else:
                            version_path_card("Previous Model Backup Path", training_result["backup_model_path"])

                    st.cache_resource.clear()
                    st.cache_data.clear()

        st.markdown("</div>", unsafe_allow_html=True)

    with admin_tab4:
        st.markdown('<div class="panel"><div class="section-label">Model Training History</div>', unsafe_allow_html=True)

        training_history = get_model_training_history()

        if training_history:
            show_dark_table(pd.DataFrame(training_history))
        else:
            st.info("No model training history found.")

        st.markdown("### Saved Model Version Files")

        version_files = get_model_version_files()

        if version_files:
            show_dark_table(pd.DataFrame(version_files))
        else:
            st.info("No model version files found yet. Retrain a model to create versioned model files.")

        st.markdown("### Backup Model Files")

        backup_files = get_model_backup_files()

        if backup_files:
            show_dark_table(pd.DataFrame(backup_files))
        else:
            st.info("No backup model files found yet. Backup files are created before replacing an existing active model.")

        st.markdown("</div>", unsafe_allow_html=True)

    with admin_tab5:
        st.markdown('<div class="panel"><div class="section-label">Actual vs Predicted Feedback Loop</div>', unsafe_allow_html=True)

        feedback_summary = get_feedback_accuracy_summary()

        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Total Feedback", feedback_summary["total_feedback"])
        f2.metric("Correct Predictions", feedback_summary["correct_feedback"])
        f3.metric("Incorrect Predictions", feedback_summary["incorrect_feedback"])
        f4.metric("Feedback Accuracy", f"{feedback_summary['feedback_accuracy']}%")

        st.markdown("### Pending Predictions Without Feedback")

        pending_predictions = get_predictions_without_feedback(limit=100)

        if not pending_predictions:
            st.info("No pending predictions found. Run predictions first or all predictions already have feedback.")
        else:
            pending_df = pd.DataFrame(pending_predictions)
            show_dark_table(pending_df)

            selected_prediction_id = st.selectbox(
                "Select prediction ID for feedback",
                pending_df["prediction_id"].tolist(),
                key="feedback_prediction_id"
            )

            selected_prediction = pending_df[
                pending_df["prediction_id"] == selected_prediction_id
            ].iloc[0].to_dict()

            selected_domain = selected_prediction["domain"]
            predicted_output = selected_prediction["decision_output"]
            actual_options = DOMAIN_SETTINGS[selected_domain]["actual_options"]

            st.markdown("### Selected Prediction Details")

            d1, d2, d3 = st.columns(3)

            with d1:
                custom_summary_card("Domain", selected_domain, small=True)

            with d2:
                custom_summary_card("Predicted Output", predicted_output, small=True)

            with d3:
                custom_summary_card("Probability", f"{selected_prediction['predicted_probability']:.2f}%")

            st.write("**Recommendation:**")
            st.write(selected_prediction["recommendation"])

            with st.form("feedback_form", clear_on_submit=True):
                actual_output = st.selectbox(
                    "Enter actual real-world outcome",
                    actual_options
                )

                admin_notes = st.text_area(
                    "Admin notes / reason",
                    placeholder="Example: Campaign failed because engagement was low despite higher budget."
                )

                submit_feedback = st.form_submit_button(
                    "Save Actual Outcome Feedback",
                    width="stretch"
                )

            if submit_feedback:
                feedback_id = add_prediction_feedback(
                    prediction_id=int(selected_prediction_id),
                    domain=selected_domain,
                    predicted_probability=float(selected_prediction["predicted_probability"]),
                    predicted_output=predicted_output,
                    actual_output=actual_output,
                    admin_notes=admin_notes
                )

                st.success(f"Feedback saved successfully. Feedback ID: {feedback_id}")
                st.rerun()

        st.markdown("### Feedback Records")

        feedback_records = get_prediction_feedback()

        if feedback_records:
            feedback_df = pd.DataFrame(feedback_records)
            show_dark_table(feedback_df)
        else:
            st.info("No feedback records stored yet.")

        st.markdown("</div>", unsafe_allow_html=True)




    with admin_tab6:
        st.markdown(
            '<div class="panel"><div class="section-label">Live Data Source Manager</div>',
            unsafe_allow_html=True
        )

        st.write(
            """
            Configure live business data sources once and reuse them for automatic data fetching.
            After a source is saved, NexaDecide can fetch the latest data, validate it, check quality,
            retrain the model, save a new model version, and make the simulator use the updated model.
            """
        )

        st.markdown("### Live Source Status")

        live_source_status_df = pd.DataFrame(live_sources_to_table())
        show_dark_table(live_source_status_df)

        st.markdown("### One-Time Live Source Setup")

        setup_domain = st.selectbox(
            "Select domain to configure",
            ["Marketing", "HR", "Project Management"],
            key="live_source_setup_domain"
        )

        existing_source = get_live_source(setup_domain)

        current_status = "Connected" if existing_source.get("source_url") else "Not Connected"

        s1, s2, s3 = st.columns(3)

        with s1:
            compact_metric_card("Source Status", current_status)

        with s2:
            compact_metric_card("Last Sync Rows", existing_source.get("last_rows_fetched", 0))

        with s3:
            compact_metric_card("Last Quality Score", existing_source.get("last_quality_score", 0))

        if existing_source.get("source_url"):
            version_path_card("Saved Live Source URL", existing_source["source_url"])
        else:
            st.warning("No saved live source found for this domain. Configure it once below.")

        live_url = st.text_area(
            "Set or update live data source URL",
            value=existing_source.get("source_url", ""),
            placeholder="Paste public CSV URL or Google Sheets link only once. After saving, users do not need to paste it again.",
            key="live_source_url_input"
        )

        with st.expander("Required columns for selected domain"):
            st.code(DOMAIN_SETTINGS[setup_domain]["required_columns"])

        setup_col1, setup_col2 = st.columns(2)

        with setup_col1:
            save_source_clicked = st.button(
                "Save / Update Live Source",
                width="stretch"
            )

        with setup_col2:
            clear_source_clicked = st.button(
                "Clear Saved Source",
                width="stretch"
            )

        if save_source_clicked:
            if not live_url.strip():
                st.error("Please enter a live data source URL before saving.")
            else:
                saved_info = save_live_source(
                    domain_name=setup_domain,
                    source_url=live_url
                )
                st.success(f"Live source saved for {setup_domain}.")
                version_path_card("Saved Source URL", saved_info["source_url"])
                st.rerun()

        if clear_source_clicked:
            clear_live_source(setup_domain)
            st.warning(f"Saved live source cleared for {setup_domain}.")
            st.rerun()

        st.markdown("### Automatic Live Sync")

        st.write(
            """
            Use this section to fetch the latest data from the already saved source.
            No URL is required here after setup. The system uses the saved source automatically.
            """
        )

        sync_domain = st.selectbox(
            "Select domain to sync from saved source",
            ["Marketing", "HR", "Project Management"],
            key="live_sync_domain"
        )

        saved_sync_source = get_live_source(sync_domain)

        if saved_sync_source.get("source_url"):
            version_path_card("Using Saved Source", saved_sync_source["source_url"])
        else:
            st.error("No saved source available for this domain. Please configure the source once above.")

        sync_col1, sync_col2 = st.columns(2)

        with sync_col1:
            sync_selected_clicked = st.button(
                "Fetch Latest Data & Retrain Selected Domain",
                width="stretch"
            )

        with sync_col2:
            sync_all_clicked = st.button(
                "Fetch Latest Data & Retrain All Saved Sources",
                width="stretch"
            )

        def run_live_sync_for_domain(domain_to_sync):
            source_info = get_live_source(domain_to_sync)
            source_url = source_info.get("source_url", "")

            if not source_url:
                return {
                    "success": False,
                    "domain": domain_to_sync,
                    "message": "No saved source URL found.",
                    "training_result": None,
                    "quality_report": None,
                    "live_result": None
                }

            live_result = process_live_data_source(
                url=source_url,
                domain_name=domain_to_sync
            )

            if not live_result["success"]:
                update_live_sync_status(
                    domain_name=domain_to_sync,
                    status="Fetch/validation failed",
                    rows_fetched=0,
                    quality_score=0
                )

                return {
                    "success": False,
                    "domain": domain_to_sync,
                    "message": live_result["message"],
                    "training_result": None,
                    "quality_report": None,
                    "live_result": live_result
                }

            cleaned_live_df = live_result["cleaned_data"]
            domain_config = get_domain_config(domain_to_sync)

            quality_report = calculate_data_quality_report(
                df=cleaned_live_df,
                domain_name=domain_to_sync,
                target_column=domain_config["target_column"],
                numeric_columns=domain_config["numeric_columns"]
            )

            training_result = retrain_domain_model(
                cleaned_df=cleaned_live_df,
                domain_name=domain_to_sync
            )

            if not training_result["success"]:
                update_live_sync_status(
                    domain_name=domain_to_sync,
                    status="Training failed",
                    rows_fetched=int(cleaned_live_df.shape[0]),
                    quality_score=quality_report["overall_score"]
                )

                return {
                    "success": False,
                    "domain": domain_to_sync,
                    "message": training_result["message"],
                    "training_result": training_result,
                    "quality_report": quality_report,
                    "live_result": live_result
                }

            metrics = training_result["metrics"]

            add_model_training_record(
                domain=domain_to_sync,
                dataset_name=str(training_result["versioned_dataset_path"]).split("\\")[-1].split("/")[-1],
                rows_count=int(cleaned_live_df.shape[0]),
                accuracy=metrics["accuracy"],
                precision_score=metrics["precision"],
                recall_score=metrics["recall"],
                f1_score=metrics["f1_score"],
                model_path=training_result["active_model_path"]
            )

            update_live_sync_status(
                domain_name=domain_to_sync,
                status="Synced and retrained successfully",
                rows_fetched=int(cleaned_live_df.shape[0]),
                quality_score=quality_report["overall_score"]
            )

            return {
                "success": True,
                "domain": domain_to_sync,
                "message": "Live data synced and model retrained successfully.",
                "training_result": training_result,
                "quality_report": quality_report,
                "live_result": live_result
            }

        if sync_selected_clicked:
            if not saved_sync_source.get("source_url"):
                st.error("Please configure a saved live source before syncing.")
            else:
                with st.spinner(f"Fetching latest live data and retraining {sync_domain} model..."):
                    sync_result = run_live_sync_for_domain(sync_domain)

                st.session_state.latest_live_sync_result = sync_result

                if sync_result["success"]:
                    st.success(f"{sync_domain} live sync completed successfully.")
                    st.cache_resource.clear()
                    st.cache_data.clear()
                else:
                    st.error(sync_result["message"])

        if sync_all_clicked:
            all_sources = get_all_live_sources()
            sync_results = []

            with st.spinner("Fetching latest live data and retraining all configured domains..."):
                for domain_name, source_info in all_sources.items():
                    if source_info.get("source_url"):
                        sync_results.append(run_live_sync_for_domain(domain_name))

            st.session_state.latest_live_sync_all_results = sync_results

            if not sync_results:
                st.warning("No saved live sources found. Configure at least one source first.")
            else:
                success_count = len([result for result in sync_results if result["success"]])
                st.success(f"Live sync completed. Successful domains: {success_count}/{len(sync_results)}")
                st.cache_resource.clear()
                st.cache_data.clear()

        if "latest_live_sync_result" in st.session_state:
            sync_result = st.session_state.latest_live_sync_result

            st.markdown("### Latest Selected Domain Sync Result")

            r1, r2, r3, r4 = st.columns(4)

            with r1:
                compact_metric_card("Domain", sync_result["domain"])

            with r2:
                compact_metric_card("Status", "Success" if sync_result["success"] else "Failed")

            if sync_result["quality_report"] is not None:
                with r3:
                    compact_metric_card("Rows", sync_result["live_result"]["summary"]["rows"])

                with r4:
                    compact_metric_card("Quality", sync_result["quality_report"]["overall_score"])

                show_quality_report(sync_result["quality_report"])

            if sync_result["live_result"] is not None and sync_result["live_result"]["success"]:
                preview_tab1, preview_tab2 = st.tabs(
                    ["Latest Raw Live Data", "Latest Cleaned Live Data"]
                )

                with preview_tab1:
                    show_dark_table(sync_result["live_result"]["raw_data"].head(20))

                with preview_tab2:
                    show_dark_table(sync_result["live_result"]["cleaned_data"].head(20))

            if sync_result["training_result"] is not None and sync_result["training_result"]["success"]:
                training_result = sync_result["training_result"]
                metrics = training_result["metrics"]

                st.markdown("### Latest Live Model Metrics")

                lm1, lm2, lm3, lm4 = st.columns(4)

                with lm1:
                    compact_metric_card("Accuracy", metrics["accuracy"])

                with lm2:
                    compact_metric_card("Precision", metrics["precision"])

                with lm3:
                    compact_metric_card("Recall", metrics["recall"])

                with lm4:
                    compact_metric_card("F1 Score", metrics["f1_score"])

                st.markdown("### Latest Live Model Versioning")

                lv1, lv2 = st.columns(2)

                with lv1:
                    version_path_card("Active Model Path", training_result["active_model_path"])
                    version_path_card("Versioned Model Path", training_result["versioned_model_path"])

                with lv2:
                    version_path_card("Versioned Dataset Path", training_result["versioned_dataset_path"])

                    if training_result["backup_model_path"] is None:
                        version_path_card("Previous Model Backup", "No previous active model was found for backup.")
                    else:
                        version_path_card("Previous Model Backup Path", training_result["backup_model_path"])

        if "latest_live_sync_all_results" in st.session_state:
            st.markdown("### Latest All-Domain Sync Summary")

            all_sync_df = pd.DataFrame(
                [
                    {
                        "domain": result["domain"],
                        "success": result["success"],
                        "message": result["message"]
                    }
                    for result in st.session_state.latest_live_sync_all_results
                ]
            )

            show_dark_table(all_sync_df)

        st.markdown("</div>", unsafe_allow_html=True)


    if st.button("Logout Admin", width="stretch"):
        st.session_state.admin_logged_in = False
        st.rerun()


def render_input_form(domain):
    settings = DOMAIN_SETTINGS[domain]
    values = {}

    c1, c2, c3 = st.columns(3)
    columns = [c1, c2, c3]

    for index, item in enumerate(settings["inputs"]):
        col = columns[index % 3]

        with col:
            if item[2] == "number":
                key, label, _, min_value, max_value, default_value, step = item
                values[key] = st.number_input(
                    label,
                    min_value=min_value,
                    max_value=max_value,
                    value=default_value,
                    step=step
                )
            else:
                key, label, _, options = item
                values[key] = st.selectbox(label, options)

    return values


def show_kpis(domain, df):
    settings = DOMAIN_SETTINGS[domain]
    target = settings["target"]
    cols = st.columns(4)

    for col, (icon, label, mode) in zip(cols, settings["kpis"]):
        with col:
            if mode == "count":
                value = len(df)
            elif mode == "target_mean":
                value = f"{df[target].mean() * 100:.2f}%"
            elif mode == "budget_mean":
                value = f"₹{df['budget'].mean():,.0f}"
            elif mode == "best_campaign_channel":
                value = df.groupby("campaign_channel")[target].mean().idxmax()
            elif mode == "job_satisfaction_mean":
                value = f"{df['job_satisfaction'].mean():.2f}"
            elif mode == "workload_score_mean":
                value = f"{df['workload_score'].mean():.2f}"
            elif mode == "complexity_score_mean":
                value = f"{df['complexity_score'].mean():.2f}"
            elif mode == "resource_availability_mean":
                value = f"{df['resource_availability'].mean():.2f}"
            else:
                value = "-"

            kpi_card(icon, value, label)


def show_simulator_page(domain):
    settings = DOMAIN_SETTINGS[domain]
    df = load_csv(get_active_dataset_path(domain, settings["dataset"]))
    model_path = settings["model"]

    show_domain_header(settings["title"], settings["subtitle"])
    show_kpis(domain, df)

    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Simulation Console", "Data Intelligence", "Model Core"])

    with tab1:
        st.markdown('<div class="panel"><div class="section-label">Input Parameters</div>', unsafe_allow_html=True)

        current_input = render_input_form(domain)
        run = st.button(settings["button"], width="stretch")

        st.markdown("</div>", unsafe_allow_html=True)

        if run:
            model_package = load_model(model_path)

            pred, prob = predict_result(model_package, current_input)

            recommendation_result = generate_advanced_recommendation(
                domain=domain,
                input_data=current_input,
                probability=prob
            )

            recommendation_text = recommendation_to_text(recommendation_result)

            st.markdown('<div class="panel"><div class="section-label">Prediction Output</div>', unsafe_allow_html=True)

            risk_text, decision_output = show_prediction_result(
                domain=domain,
                prediction=pred,
                probability=prob,
                recommendation_result=recommendation_result
            )

            st.markdown("</div>", unsafe_allow_html=True)

            scenario_rows = []

            for scenario_name, scenario_input in make_scenarios(domain, current_input):
                _, scenario_prob = predict_result(model_package, scenario_input)
                scenario_rows.append({
                    "Scenario": scenario_name,
                    "Probability": scenario_prob
                })

            scenario_df = pd.DataFrame(scenario_rows)

            st.markdown('<div class="panel"><div class="section-label">Scenario Comparison</div>', unsafe_allow_html=True)
            show_dark_table(scenario_df)
            show_scenario_chart(scenario_df, f"{domain} Scenario Comparison")
            st.markdown("</div>", unsafe_allow_html=True)

            save_prediction_and_report(
                domain=domain,
                input_values=current_input,
                probability=prob,
                risk_text=risk_text,
                decision_output=decision_output,
                recommendation_text=recommendation_text,
                scenario_df=scenario_df,
                model_package=model_package
            )

            st.success("PDF report permanently saved. Admin can view it in Admin Panel.")

    with tab2:
        st.markdown('<div class="panel"><div class="section-label">Dataset Preview</div>', unsafe_allow_html=True)
        show_dark_table(df.head(10))
        st.markdown("</div>", unsafe_allow_html=True)

        bar_x, bar_y, bar_title = settings["analytics_bar"]
        scatter_x, scatter_y, scatter_hue, scatter_title = settings["analytics_scatter"]

        g1, g2 = st.columns(2)

        with g1:
            analytics_bar(df, bar_x, bar_y, bar_title)

        with g2:
            analytics_scatter(df, scatter_x, scatter_y, scatter_hue, scatter_title)

    with tab3:
        st.markdown('<div class="panel"><div class="section-label">Model Performance</div>', unsafe_allow_html=True)

        if st.button(f"Load {domain} Model Performance", width="stretch"):
            model_package = load_model(model_path)
            show_model_metrics(model_package)
        else:
            st.info("Click the button to load model performance metrics.")

        st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# MAIN APP
# =========================================================
show_hero()

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-title">NexaDecide</div>
            <div class="sidebar-subtitle">
                Multi-domain decision simulation prototype.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        ["Simulator", "Report Center", "Admin Panel"]
    )

    domain = st.selectbox(
        "Decision Domain",
        ["Marketing", "HR", "Project Management"]
    )


if page == "Report Center":
    show_report_center()

elif page == "Admin Panel":
    show_admin_panel()

else:
    show_simulator_page(domain)


# st.markdown(
#     """
#     <div class="footer-box">
#         <b>NexaDecide Prototype Note:</b><br>
#         Historical analytics graphs are static because they are generated from stored dataset records.
#         Scenario comparison graphs are dynamic and change based on user-entered what-if values.
#         Generated PDF reports are permanently stored and are accessible only through Admin Panel.
#         Admin can upload real datasets, retrain domain models, and update actual outcomes through the feedback loop.
#         Advanced recommendations are generated using ML probability, input-based reasoning, and domain-specific business rules.
#         Data Quality Intelligence evaluates uploaded datasets before model retraining.
#         This is a real-world-ready prototype foundation, not a fully deployed production system.
#     </div>
#     """,
#     unsafe_allow_html=True
# )