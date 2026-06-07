import json
from pathlib import Path
from datetime import datetime


# =========================================================
# LIVE SOURCE MANAGER
# Stores saved live data source URLs permanently.
# Users do not need to paste URL every time.
# Admin configures source once, then system can sync latest data.
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = BASE_DIR / "config"
LIVE_SOURCE_FILE = CONFIG_DIR / "live_sources.json"


DEFAULT_LIVE_SOURCES = {
    "Marketing": {
        "source_url": "",
        "source_type": "Public CSV / Google Sheets",
        "last_saved_on": "",
        "last_sync_on": "",
        "last_sync_status": "Not configured",
        "last_rows_fetched": 0,
        "last_quality_score": 0
    },
    "HR": {
        "source_url": "",
        "source_type": "Public CSV / Google Sheets",
        "last_saved_on": "",
        "last_sync_on": "",
        "last_sync_status": "Not configured",
        "last_rows_fetched": 0,
        "last_quality_score": 0
    },
    "Project Management": {
        "source_url": "",
        "source_type": "Public CSV / Google Sheets",
        "last_saved_on": "",
        "last_sync_on": "",
        "last_sync_status": "Not configured",
        "last_rows_fetched": 0,
        "last_quality_score": 0
    }
}


def get_current_time_text():
    """
    Returns current local timestamp as readable text.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_live_source_file():
    """
    Creates config/live_sources.json if it does not exist.
    """
    CONFIG_DIR.mkdir(exist_ok=True)

    if not LIVE_SOURCE_FILE.exists():
        with open(LIVE_SOURCE_FILE, "w", encoding="utf-8") as file:
            json.dump(DEFAULT_LIVE_SOURCES, file, indent=4)


def load_live_sources():
    """
    Loads all saved live sources from config/live_sources.json.
    Also repairs missing domain keys if needed.
    """
    ensure_live_source_file()

    try:
        with open(LIVE_SOURCE_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError:
        data = DEFAULT_LIVE_SOURCES.copy()
        save_live_sources(data)
        return data

    changed = False

    for domain, default_data in DEFAULT_LIVE_SOURCES.items():
        if domain not in data:
            data[domain] = default_data.copy()
            changed = True
        else:
            for key, value in default_data.items():
                if key not in data[domain]:
                    data[domain][key] = value
                    changed = True

    if changed:
        save_live_sources(data)

    return data


def save_live_sources(data):
    """
    Saves all live source details into config/live_sources.json.
    """
    CONFIG_DIR.mkdir(exist_ok=True)

    with open(LIVE_SOURCE_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def save_live_source(domain_name, source_url):
    """
    Saves or updates live data source URL for a domain.
    Admin does this only once or when changing source.
    """
    data = load_live_sources()

    if domain_name not in data:
        data[domain_name] = DEFAULT_LIVE_SOURCES[domain_name].copy()

    data[domain_name]["source_url"] = source_url.strip()
    data[domain_name]["source_type"] = "Public CSV / Google Sheets"
    data[domain_name]["last_saved_on"] = get_current_time_text()

    if data[domain_name]["last_sync_status"] == "Not configured":
        data[domain_name]["last_sync_status"] = "Configured, not synced"

    save_live_sources(data)

    return data[domain_name]


def get_live_source(domain_name):
    """
    Returns saved live source details for one domain.
    """
    data = load_live_sources()

    if domain_name not in data:
        return DEFAULT_LIVE_SOURCES[domain_name].copy()

    return data[domain_name]


def get_all_live_sources():
    """
    Returns all saved live source details.
    """
    return load_live_sources()


def clear_live_source(domain_name):
    """
    Clears saved live source details for a domain.
    """
    data = load_live_sources()

    if domain_name in DEFAULT_LIVE_SOURCES:
        data[domain_name] = DEFAULT_LIVE_SOURCES[domain_name].copy()

    save_live_sources(data)

    return data[domain_name]


def update_live_sync_status(
    domain_name,
    status,
    rows_fetched=0,
    quality_score=0
):
    """
    Updates last sync information after live data fetch/retrain.
    """
    data = load_live_sources()

    if domain_name not in data:
        data[domain_name] = DEFAULT_LIVE_SOURCES[domain_name].copy()

    data[domain_name]["last_sync_on"] = get_current_time_text()
    data[domain_name]["last_sync_status"] = status
    data[domain_name]["last_rows_fetched"] = int(rows_fetched)
    data[domain_name]["last_quality_score"] = float(quality_score)

    save_live_sources(data)

    return data[domain_name]


def live_sources_to_table():
    """
    Converts saved live sources into table-friendly list of dictionaries.
    """
    data = load_live_sources()

    rows = []

    for domain, info in data.items():
        source_status = "Connected" if info.get("source_url") else "Not Connected"

        rows.append(
            {
                "domain": domain,
                "source_status": source_status,
                "last_saved_on": info.get("last_saved_on", ""),
                "last_sync_on": info.get("last_sync_on", ""),
                "last_sync_status": info.get("last_sync_status", ""),
                "last_rows_fetched": info.get("last_rows_fetched", 0),
                "last_quality_score": info.get("last_quality_score", 0)
            }
        )

    return rows


def has_saved_source(domain_name):
    """
    Returns True if a saved URL exists for the selected domain.
    """
    source = get_live_source(domain_name)
    return bool(source.get("source_url"))


def get_saved_source_url(domain_name):
    """
    Returns only the saved source URL for a domain.
    """
    source = get_live_source(domain_name)
    return source.get("source_url", "")