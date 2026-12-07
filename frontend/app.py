
import streamlit as st
import pandas as pd
import tempfile
import os
import hashlib
import json
from pathlib import Path

from src.backend.config import DEVICE
from src.backend.video_processor import load_pose_model, process_video
from src.backend.fall_detector import evaluate_fall_detection
from src.backend.incident_report import generate_incident_report

from frontend.database import (
    initialize_database,
    save_analysis,
    get_all_analyses,
    clear_analyses
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="FallGuard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #F1F5F8;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

.main-header {
    background: linear-gradient(120deg, #142D43, #20566A);
    padding: 28px 32px;
    border-radius: 14px;
    margin-bottom: 22px;
}

.main-header h1 {
    color: #FFFFFF;
    margin: 0;
    font-size: 34px;
}

.main-header p {
    color: #D5E8ED;
    margin-top: 8px;
    margin-bottom: 0;
    font-size: 15px;
}

.metric-card {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E0E8ED;
    min-height: 112px;
}

.metric-label {
    color: #647887;
    font-size: 14px;
    font-weight: 500;
}

.metric-value {
    color: #183B50;
    font-size: 30px;
    font-weight: 700;
    margin-top: 8px;
}

.section-heading {
    color: #183B50;
    font-size: 21px;
    font-weight: 650;
    margin-top: 12px;
    margin-bottom: 14px;
}

div.stButton > button[kind="primary"] {
    background-color: #167C75;
    border: none;
    color: white;
    border-radius: 8px;
    font-weight: 600;
}

div.stButton > button[kind="primary"]:hover {
    background-color: #11645F;
    color: white;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
}

.stTabs [data-baseweb="tab"] {
    background-color: #E4EBF0;
    border-radius: 8px 8px 0 0;
    padding: 12px 22px;
    color: #385469;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background-color: #FFFFFF;
    color: #167C75;
}

div[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border-radius: 10px;
    border: 1px solid #DFE7EC;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# INITIALIZE A FRESH APPLICATION SESSION
# ============================================================

@st.cache_resource
def start_application():

    initialize_database()
    clear_analyses()

    return True


start_application()


# ============================================================
# SESSION STATE
# ============================================================

if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None

if "uploaded_file_id" not in st.session_state:
    st.session_state.uploaded_file_id = None


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="main-header">
    <h1>🛡️ FallGuard</h1>
    <p>AI-based Fall Detection Application and Alert System</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# LOAD YOLO MODEL
# ============================================================

@st.cache_resource
def get_pose_model():
    return load_pose_model()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def show_metric(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def get_status(row):

    if row["confirmed_fall"]:
        return "Confirmed Fall"

    elif row["potential_fall"]:
        return "Potential Fall"

    return "No Fall Detected"


def display_evaluation(evaluation_df):

    if evaluation_df.empty:
        st.info("No horizontal posture events were identified.")

    else:
        st.dataframe(
            evaluation_df,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# MAIN TABS
# ============================================================

video_tab, dashboard_tab = st.tabs([
    "🎥 Video Analysis",
    "📊 Dashboard & Summary"
])


# ============================================================
# TAB 1 - VIDEO ANALYSIS
# ============================================================

with video_tab:

    st.markdown(
        '<div class="section-heading">Video Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a video to analyze human posture, movement, "
        "and potential fall incidents."
    )

    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=["mp4", "avi", "mov"],
        key="video_uploader"
    )

    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()

        current_file_id = hashlib.md5(file_bytes).hexdigest()

        # Clear the current screen's old results when a different
        # video is uploaded. Previous records remain in SQLite.
        if current_file_id != st.session_state.uploaded_file_id:

            st.session_state.analysis_results = None
            st.session_state.uploaded_file_id = current_file_id

        st.video(file_bytes)

        col1, col2 = st.columns(2)

        with col1:
            st.write(f"**File:** {uploaded_file.name}")

        with col2:
            st.write(
                f"**Size:** {uploaded_file.size / (1024 * 1024):.2f} MB"
            )

        if st.button(
            "Analyze Video",
            type="primary",
            use_container_width=True
        ):

            temp_path = None

            try:

                suffix = Path(uploaded_file.name).suffix

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(file_bytes)
                    temp_path = temp_file.name

                with st.spinner(
                    "Loading YOLO model and analyzing video..."
                ):

                    pose_model = get_pose_model()

                    features_df = process_video(
                        video_name=uploaded_file.name,
                        video_path=temp_path,
                        pose_model=pose_model,
                        device=DEVICE
                    )

                    if features_df.empty:

                        st.session_state.analysis_results = {
                            "status": "no_features",
                            "message": (
                                "No valid person detections or posture "
                                "features were found in this video."
                            )
                        }

                    else:

                        (
                            evaluation_features_df,
                            evaluation_df,
                            summary_df
                        ) = evaluate_fall_detection(features_df)

                        summary = summary_df.iloc[0]

                        # Generate reports for confirmed falls only
                        reports = []

                        confirmed_incidents = evaluation_df[
                            evaluation_df["confirmed_fall"]
                        ]

                        for index, incident in confirmed_incidents.iterrows():

                            report = generate_incident_report(incident)

                            reports.append({
                                "number": index + 1,
                                "report": report
                            })

                        # Save analysis to SQLite
                        save_analysis(
                            video_name=uploaded_file.name,
                            summary=summary,
                            evaluation_df=evaluation_df,
                            reports=reports
                        )

                        # Preserve current results across reruns
                        st.session_state.analysis_results = {
                            "status": "completed",
                            "summary": summary_df,
                            "evaluation": evaluation_df,
                            "reports": reports
                        }

            except Exception as e:

                st.error(f"An error occurred during analysis: {e}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

        # ----------------------------------------------------
        # DISPLAY CURRENT ANALYSIS
        # ----------------------------------------------------

        results = st.session_state.analysis_results

        if results is not None:

            if results["status"] == "no_features":

                st.warning(results["message"])

            elif results["status"] == "completed":

                summary = results["summary"].iloc[0]
                evaluation_df = results["evaluation"]
                reports = results["reports"]

                st.success("Video analysis completed successfully!")

                st.markdown(
                    '<div class="section-heading">Detection Summary</div>',
                    unsafe_allow_html=True
                )

                col1, col2, col3 = st.columns(3)

                with col1:
                    show_metric(
                        "Horizontal Runs",
                        int(summary["horizontal_runs"])
                    )

                with col2:
                    show_metric(
                        "Potential Fall",
                        "Yes" if summary["potential_fall_detected"] else "No"
                    )

                with col3:
                    show_metric(
                        "Confirmed Fall",
                        "Yes" if summary["confirmed_fall_detected"] else "No"
                    )

                st.markdown(
                    '<div class="section-heading">Fall Detection Results</div>',
                    unsafe_allow_html=True
                )

                if summary["confirmed_fall_detected"]:

                    st.error("⚠️ Confirmed Fall Detected")

                elif summary["potential_fall_detected"]:

                    st.warning(
                        "Potential fall detected, but not confirmed."
                    )

                else:

                    st.success("No fall detected.")

                # Detailed evaluation
                st.markdown(
                    '<div class="section-heading">Detailed Evaluation</div>',
                    unsafe_allow_html=True
                )

                display_evaluation(evaluation_df)

                # CSV download
                st.download_button(
                    label="⬇️ Download Evaluation Results (CSV)",
                    data=evaluation_df.to_csv(index=False),
                    file_name="fallguard_evaluation.csv",
                    mime="text/csv",
                    key="current_csv_download"
                )

                # Incident reports
                if reports:

                    st.markdown(
                        '<div class="section-heading">Incident Reports</div>',
                        unsafe_allow_html=True
                    )

                    for item in reports:

                        with st.expander(
                            f"Incident Report {item['number']}"
                        ):

                            st.text(item["report"])

                            st.download_button(
                                label="⬇️ Download Incident Report",
                                data=item["report"],
                                file_name=(
                                    f"{Path(uploaded_file.name).stem}_"
                                    f"incident_report_{item['number']}.txt"
                                ),
                                mime="text/plain",
                                key=f"current_report_{item['number']}"
                            )

                else:

                    st.info(
                        "No confirmed falls were detected. "
                        "Therefore, no incident report was generated."
                    )

    else:

        st.info("Upload a video to begin fall detection analysis.")


# ============================================================
# TAB 2 - DASHBOARD AND INCIDENT HISTORY
# ============================================================

with dashboard_tab:

    st.markdown(
        '<div class="section-heading">Dashboard Overview</div>',
        unsafe_allow_html=True
    )

    # Retrieve all saved analyses
    history = get_all_analyses()

    if not history:

        st.info(
            "No video analyses are available yet. "
            "Analyze your first video in the Video Analysis tab."
        )

    else:

        history_df = pd.DataFrame(history)

        total_videos = len(history_df)

        confirmed_count = int(history_df["confirmed_fall"].sum())

        potential_count = int(
            (
                (history_df["potential_fall"] == 1)
                & (history_df["confirmed_fall"] == 0)
            ).sum()
        )

        no_fall_count = int(
            (
                (history_df["potential_fall"] == 0)
                & (history_df["confirmed_fall"] == 0)
            ).sum()
        )

        # ----------------------------------------------------
        # DASHBOARD METRICS
        # ----------------------------------------------------

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            show_metric("Videos Analyzed", total_videos)

        with col2:
            show_metric("Confirmed Falls", confirmed_count)

        with col3:
            show_metric("Potential Falls", potential_count)

        with col4:
            show_metric("No Falls Detected", no_fall_count)

        # ----------------------------------------------------
        # SUMMARY CHART
        # ----------------------------------------------------

        st.markdown(
            '<div class="section-heading">Analysis Summary</div>',
            unsafe_allow_html=True
        )

        chart_df = pd.DataFrame({
            "Detection Status": [
                "Confirmed Falls",
                "Potential Falls",
                "No Falls Detected"
            ],
            "Number of Videos": [
                confirmed_count,
                potential_count,
                no_fall_count
            ]
        }).set_index("Detection Status")

        st.bar_chart(chart_df)

        st.caption(
            "Potential Falls counts videos with potential fall detections "
            "that were not confirmed. Confirmed falls are counted separately."
        )

        # ----------------------------------------------------
        # INCIDENT HISTORY
        # ----------------------------------------------------

        st.markdown(
            '<div class="section-heading">Video Analysis History</div>',
            unsafe_allow_html=True
        )

        display_history = history_df.copy()

        display_history["Status"] = display_history.apply(
            get_status,
            axis=1
        )

        display_history = display_history.rename(
            columns={
                "id": "Analysis ID",
                "video_name": "Video Name",
                "analyzed_at": "Analysis Date",
                "horizontal_runs": "Horizontal Runs"
            }
        )

        st.dataframe(
            display_history[
                [
                    "Analysis ID",
                    "Video Name",
                    "Analysis Date",
                    "Horizontal Runs",
                    "Status"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # INDIVIDUAL HISTORICAL RECORDS
        # ----------------------------------------------------

        st.markdown(
            '<div class="section-heading">Incident Details & Reports</div>',
            unsafe_allow_html=True
        )

        for record in history:

            status = get_status(record)

            with st.expander(
                f"#{record['id']} | {record['video_name']} | {status}"
            ):

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Horizontal Runs",
                        record["horizontal_runs"]
                    )

                with col2:
                    st.metric(
                        "Potential Fall",
                        "Yes" if record["potential_fall"] else "No"
                    )

                with col3:
                    st.metric(
                        "Confirmed Fall",
                        "Yes" if record["confirmed_fall"] else "No"
                    )

                # Retrieve historical evaluation
                evaluation_records = json.loads(
                    record["evaluation_json"]
                )

                historical_evaluation = pd.DataFrame(
                    evaluation_records
                )

                st.write("**Detailed Evaluation**")

                display_evaluation(historical_evaluation)

                st.download_button(
                    label="⬇️ Download Evaluation CSV",
                    data=historical_evaluation.to_csv(index=False),
                    file_name=(
                        f"{Path(record['video_name']).stem}_"
                        f"evaluation.csv"
                    ),
                    mime="text/csv",
                    key=f"history_csv_{record['id']}"
                )

                # Retrieve historical reports
                historical_reports = json.loads(
                    record["reports_json"]
                )

                if historical_reports:

                    st.write("**Incident Reports**")

                    for item in historical_reports:

                        st.text(item["report"])

                        st.download_button(
                            label="⬇️ Download Incident Report",
                            data=item["report"],
                            file_name=(
                                f"{Path(record['video_name']).stem}_"
                                f"incident_report_{item['number']}.txt"
                            ),
                            mime="text/plain",
                            key=(
                                f"history_report_{record['id']}_"
                                f"{item['number']}"
                            )
                        )

                else:

                    st.caption(
                        "No confirmed fall report was generated for this video."
                    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "FallGuard | AI-based Fall Detection Application and Alert System"
)
