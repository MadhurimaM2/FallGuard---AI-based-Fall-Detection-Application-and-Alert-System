
import sqlite3
import json
from pathlib import Path
from datetime import datetime


# --------------------------------------------------
# DATABASE LOCATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "fallguard_history.db"


# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_name TEXT NOT NULL,
                analyzed_at TEXT NOT NULL,
                horizontal_runs INTEGER,
                potential_fall INTEGER,
                confirmed_fall INTEGER,
                evaluation_json TEXT,
                reports_json TEXT
            )
        """)

        conn.commit()


# --------------------------------------------------
# SAVE ANALYSIS
# --------------------------------------------------

def save_analysis(video_name, summary, evaluation_df, reports):

    evaluation_json = evaluation_df.to_json(
        orient="records",
        date_format="iso"
    )

    reports_json = json.dumps(reports)

    analyzed_at = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO analyses (
                video_name,
                analyzed_at,
                horizontal_runs,
                potential_fall,
                confirmed_fall,
                evaluation_json,
                reports_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            video_name,
            analyzed_at,
            int(summary["horizontal_runs"]),
            int(bool(summary["potential_fall_detected"])),
            int(bool(summary["confirmed_fall_detected"])),
            evaluation_json,
            reports_json
        ))

        conn.commit()


# --------------------------------------------------
# RETRIEVE ALL ANALYSES
# --------------------------------------------------

def get_all_analyses():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT *
            FROM analyses
            ORDER BY id DESC
        """).fetchall()

    return [dict(row) for row in rows]


# --------------------------------------------------
# RETRIEVE ONE ANALYSIS
# --------------------------------------------------

def get_analysis_by_id(analysis_id):

    with get_connection() as conn:

        row = conn.execute("""
            SELECT *
            FROM analyses
            WHERE id = ?
        """, (analysis_id,)).fetchone()

    return dict(row) if row else None


def clear_analyses():

    with get_connection() as conn:

        conn.execute("DELETE FROM analyses")

        conn.commit()
