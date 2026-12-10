# FallGuard – AI-based Fall Detection Application and Alert System

## Project Overview

**FallGuard** is an AI-powered computer vision project designed to detect potential human falls from video footage using pose estimation, person tracking, and temporal movement analysis.

The system uses a pretrained **YOLO11n-Pose** model to extract human body keypoints and bounding boxes from video frames. It analyzes posture transitions, body orientation, and movement patterns to distinguish normal activities such as walking, bending, sitting, and lying down from potential fall incidents.

Unlike approaches that classify a person as having fallen simply because they are in a horizontal position, FallGuard evaluates multiple conditions, including rapid posture transition, horizontal posture persistence, and subsequent movement inactivity, before confirming a fall.

The backend is developed and tested on an **NVIDIA Jetson Orin** device using GPU-accelerated inference. A dedicated Docker container (`jetson_fallguard`) and Conda environment (`fallguard_env`) are used for development and execution.

Additionally, FallGuard integrates **Ollama with Llama 3.2 1B** to generate plain-language explanations of confirmed fall incidents. The detection decision remains controlled by the Python-based detection logic.

## Project Objectives

- Detect human falls from video footage using pose estimation and movement analysis.
- Extract human body keypoints and bounding boxes using YOLO11n-Pose model.
- Track individuals across video frames using ByteTrack.
- Engineer posture and movement-related features from extracted keypoints.
- Distinguish potential falls from normal activities such as walking, bending, sitting, and lying down.
- Evaluate multiple temporal conditions to reduce false fall alerts.
- Identify potential falls and classify confirmed fall incidents.
- Generate consolidated evaluation results across multiple video inputs.
- Generate structured incident reports for confirmed falls.
- Integrate a locally running Large Language Model (LLM) to provide understandable explanations of detected incidents.
- Develop an edge-based fall detection system using NVIDIA Jetson.

## Technology Stack

- **Hardware:** NVIDIA Jetson Orin Nano
- **Programming Language:** Python
- **Pose Estimation:** YOLO11n-Pose (pretrained model)
- **Person Tracking:** ByteTrack
- **Deep Learning:** PyTorch
- **Computer Vision:** OpenCV
- **Numerical Computing:** NumPy
- **Data Analysis and Logging:** Pandas, CSV
- **AI-Based Incident Explanation:** Ollama, Llama 3.2 1B
- **Development Environment:** JupyterLab, Conda, Docker
- **Frontend:** Streamlit
- **Local Analysis History:** SQLite

### Environment and Container

- **Hardware target:** NVIDIA Jetson Orin Nano
- **Docker container name:** `jetson_fallguard`
- **Conda environment:** `fallguard_env`
- **Docker image:** `nvcr.io/nvidia/l4t-ml:r36.2.0-py3`

## Backend Implementation

The initial backend implementation was developed and validated in the `FallGuard_Backend.ipynb` notebook.

Following successful notebook-level testing, the implementation was refactored into five reusable Python modules under `src/backend/`.

### 1. Model Loading and Configuration

The pretrained YOLO11n-Pose model is loaded using the Ultralytics library. The model is configured to use the available CUDA-enabled GPU for inference.

YOLO11n-Pose extracts 17 human body keypoints per detected individual, including:

- Nose
- Eyes and ears
- Shoulders
- Elbows and wrists
- Hips
- Knees
- Ankles

The model provides keypoint coordinates, confidence scores, and person bounding boxes for subsequent feature extraction.

Project paths, model configuration, device selection, smoothing parameters, detection thresholds, video inputs, and Ollama settings are maintained in a centralized configuration module.

### 2. Video-Based Pose Estimation and Person Tracking

The system processes video files frame by frame using YOLO11n-Pose.

ByteTrack is used to maintain tracking IDs across frames, allowing the system to analyze the movement of individual tracked persons over time.

For each tracked person, the system extracts:

- Video identifier
- Frame number
- Timestamp
- Tracking ID
- Bounding box coordinates
- Human body keypoint coordinates
- Keypoint confidence scores

The extracted pose records are stored for subsequent posture and movement feature calculations.

### 3. Posture Feature Engineering

Posture-related features are calculated using the extracted shoulder and hip keypoints.

The following features are generated:

- **Torso Angle:** Calculated using the relative positions of the shoulder midpoint and hip midpoint.
- **Bounding Box Width and Height:** Used to describe the person's detected spatial dimensions.
- **Bounding Box Aspect Ratio:** Ratio of bounding box width to height, helping distinguish upright and horizontal body orientations.
- **Average Keypoint Confidence:** Measures the confidence of the required shoulder and hip keypoint detections.
- **Hip Coordinates:** Used to capture the person's position across video frames.
- **Shoulder Coordinates:** Used to calculate body orientation relative to the hips.

Frames with insufficient confidence in the required shoulder and hip keypoints are excluded from posture feature calculations.

### 4. Movement Feature Engineering

Movement features are calculated for each tracked person using consecutive video frames.

The system evaluates:

- Hip vertical position.
- Hip velocity.
- Normalized hip velocity.
- Keypoint displacement.
- Overall keypoint movement.

Movement calculations consider the displacement of selected body keypoints across consecutive frames.

Hip movement is normalized using the person's bounding box height to reduce the influence of differences in apparent body size.

Movement measurements are calculated only when consecutive frame observations are available.

### 5. Feature Integration and Temporal Smoothing

Posture and movement features are combined using video name, tracking ID, frame number, and timestamp.

A rolling median smoothing operation is applied using a **500 ms window** to reduce short-term fluctuations and improve the consistency of posture and movement measurements.

The resulting feature dataset is used by the fall detection module for temporal evaluation.

### 6. Decision Rules: Potential Fall and Confirmed Fall Detection

FallGuard uses a multi-condition, rule-based approach to identify fall incidents.

The system does not classify a person as having fallen solely because a horizontal posture is detected.

Instead, three conditions must be evaluated.

**Default Detection Parameters**

The following thresholds are defined centrally in `config.py`.

| Parameter | Default Value | Purpose |
|---|---:|---|
| Upright torso angle | Below 30° | Identifies an upright posture |
| Horizontal torso angle | At least 60° | Identifies a horizontal posture |
| Horizontal bounding box ratio | At least 1.0 | Supports horizontal posture identification |
| Transition time threshold | 1.0 second | Maximum duration for an upright-to-horizontal transition |
| Horizontal persistence threshold | 2.0 seconds | Minimum duration of horizontal posture |
| Hip inactivity threshold | 0.547 | Threshold for low normalized hip velocity |
| Keypoint inactivity threshold | 2.293 | Threshold for low keypoint movement |
| Low-movement proportion threshold | 0.60 (60%) | Minimum proportion of low-movement observations |
| Movement observation window | 1 second | Window used to evaluate movement inactivity |
| Feature smoothing window | 500 ms | Reduces fluctuations in extracted features |

The inactivity thresholds were derived using a quartile-based comparison of movement observations from the lying and falling test videos. For each movement feature, we calculated the 25th percentile (Q25) and 75th percentile (Q75) for both categories.

The upper quartile of the lying observations (Q75) and the lower quartile of the falling observations (Q25) defined a separation interval between the two distributions. The midpoint of this interval was selected as the initial inactivity threshold:

- **Normalized hip velocity:** Midpoint between the lying Q75 (0.458) and falling Q25 (0.636), giving a threshold of **0.547**. Velocity below this point are more consistent with lying and those above this point are more consistent with falling observations.
- **Keypoint movement:** Midpoint between the lying Q75 (1.364) and falling Q25 (3.221), giving a threshold of **2.293**.

These thresholds provide data-informed separation points for distinguishing relatively inactive periods from periods with greater movement. It is a known limitation that they are preliminary thresholds derived from the available test videos and may require further validation using a larger and more diverse dataset.

**Decision Rule 1: Horizontal Posture Identification**

A horizontal posture is identified when both conditions are satisfied:

- Smoothed torso angle is at least 60°.
- Smoothed bounding box aspect ratio is at least 1.0.

Consecutive horizontal observations are grouped into horizontal posture intervals for each tracked person.

**Decision Rule 2: Potential Fall Detection**

A potential fall is identified when the system detects a transition from an upright posture to a horizontal posture within the configured transition time threshold.

The transition duration is calculated using the timestamp of the previous upright observation and the beginning of the horizontal posture interval.

If the transition occurs within 1.0 second, the event is flagged as a potential fall.

**Decision Rule 3: Horizontal Posture Persistence**

The system calculates how long the person remains in the horizontal posture.

If the horizontal posture persists for at least 2.0 seconds, the persistence condition is satisfied.

This condition helps distinguish brief horizontal movements from more sustained horizontal postures.

**Decision Rule 4: Low Movement Afterward**

After the required horizontal persistence duration, the system evaluates movement inactivity using a rolling 1-second observation window.

Low movement is identified when both conditions are satisfied:

- Absolute smoothed hip velocity is below 0.547.
- Smoothed keypoint movement is below 2.293.

The system calculates the proportion of low-movement observations within the rolling window.

The movement condition is satisfied when the maximum evaluated low-movement proportion reaches at least 60%.

**Final Fall Classification**

A fall is classified as confirmed only when all three conditions are satisfied:

1. A rapid upright-to-horizontal transition is detected.
2. Horizontal posture persists for at least 2.0 seconds.
3. The required low-movement condition is satisfied afterward.

The system maintains separate indicators for potential fall detection, horizontal persistence, and low movement, allowing each condition to be evaluated independently.

### 7. Consolidated Evaluation and Summary

The fall detection module evaluates horizontal posture intervals separately for each video and tracking ID.

The evaluation output includes:

- Video name
- Tracking ID
- Horizontal posture interval identifier
- Horizontal posture start and end timestamps
- Horizontal posture duration
- Transition duration
- Potential fall status
- Persistence condition status
- Maximum rolling low-movement proportion
- Low-movement condition status
- Confirmed fall status

A consolidated summary is generated for all processed videos.

The summary includes:

- Video name
- Number of horizontal posture intervals
- Whether a potential fall was detected
- Whether a confirmed fall was detected

This allows the system to compare results across multiple activities and identify which video inputs satisfy the complete fall detection criteria.

### 8. AI-Based Incident Reporting

FallGuard integrates Ollama with the locally running **Llama 3.2 1B** model to generate plain-language explanations of confirmed fall incidents.

The AI component is invoked only for confirmed fall events.

Python performs all posture and movement calculations, evaluates the configured detection conditions and determines whether the incident is a confirmed fall. Ollama receives the verified detection evidence and generates a short explanation. Python assembles the final structured incident report.

The LLM is not responsible for deciding whether a fall occurred and cannot override the Python detection result.

**Incident Report Components**

The generated report includes:

- Incident status
- Video reference
- Tracked person ID
- Approximate event timeline
- Evidence supporting the alert
- Rapid posture transition details
- Horizontal posture persistence details
- Low-movement evaluation
- AI-generated explanation
- Brief incident summary
- Disclaimer

The AI-generated explanation is restricted to a short, non-technical description of the observed evidence. Basic safeguards are implemented to reject unsuitable AI responses. If Ollama is unavailable or produces an unsuitable explanation, a predefined fallback explanation is used. The final report is assembled using Python and includes the verified numerical measurements and detection thresholds.

## Frontend Implementation

The FallGuard frontend is implemented using **Streamlit** and is integrated with the existing modular backend under `src/backend/`. The frontend provides a browser-based interface for uploading recorded videos, running fall detection, viewing evaluation results, and accessing incident reports.

### 1. Video Analysis

The Video Analysis tab allows users to:

- Upload video files in MP4, AVI, or MOV format.
- Preview the uploaded video before analysis.
- Run the existing YOLO-based pose estimation and fall detection pipeline.
- View the number of horizontal posture runs.
- View potential fall and confirmed fall indicators.
- Review the detailed fall evaluation results.
- Download evaluation results as a CSV file.
- View and download generated incident reports as TXT files for confirmed falls.

### 2. Dashboard and Analysis Summary

The Dashboard & Summary tab provides an overview of videos analyzed during the current application session.

It displays:

- Total videos analyzed.
- Number of videos with confirmed fall detections.
- Number of videos with potential fall detections that were not confirmed.
- Number of videos with no potential fall detections.
- A summary chart and a table of analyzed videos.
- Expandable historical analysis details, including evaluation results and available incident reports.
- CSV and TXT download options for historical results and reports.

### 3. Local Analysis Storage

A lightweight SQLite database is used to retain analysis summaries, detailed evaluation results, and generated incident reports while the Streamlit application is running.

The database is stored locally as `fallguard_history.db` in the project root. It does not store the original uploaded video files.

For the current application workflow, previous analysis records are cleared when a new Streamlit application session starts. Analyses remain available while the application is running, including when users switch tabs or download results.

### 4. User Interface

The application uses a two-tab layout:

- **Video Analysis:** video upload, processing, fall detection results, and downloads.
- **Dashboard & Summary:** session-level analysis summaries, video history, evaluation details, and incident report downloads.

## Application Demo

Watch the complete demonstration of the AI-Based Fall Detection Application and Alert System:

https://drive.google.com/file/d/1p2dp0u1TKX9QGfYVdUihGuuB40AQMS1H/view?usp=drive_link

## Application Screenshots

### 1. Video Upload and Analysis

<table>
  <tr>
    <td width="33%">
      <img src="App_screenshots/FallGuard_1.png" width="100%">
      <p align="center">FallGuard Video Analysis</p>
    </td>
    <td width="33%">
      <img src="App_screenshots/Lying_Video Upload.png" width="100%">
      <p align="center">Video Preview and Model Loading</p>
    </td>
  </tr>
  <tr>
    <td width="33%">
      <img src="App_screenshots/Lying_Video_Analysis.png" width="100%">
      <p align="center">Video 1 Analysis</p>
    </td>
    <td width="33%">
      <img src="App_screenshots/Falling_Video_1_Analysis.png" width="100%">
      <p align="center">Video 2 Analysis</p>
    </td>
    <td width="34%">
      <img src="App_screenshots/Falling_Video_2_Analysis.png" width="100%">
      <p align="center">Video 3 Analysis</p>
    </td>
  </tr>
</table>

### 2. Fall Detection and Evaluation Results

<table>
  <tr>
    <td width="33%">
      <img src="App_screenshots/Lying_Video_Results.png" width="100%">
      <p align="center">Video 1 Results</p>
    </td>
    <td width="33%">
      <img src="App_screenshots/Falling_Video_1_Results.png" width="100%">
      <p align="center">Video 2 Results</p>
    </td>
    <td width="34%">
      <img src="App_screenshots/Falling_Video_2_Results.png" width="100%">
      <p align="center">Video 3 Results</p>
    </td>
  </tr>
  <tr>
    <td width="33%">
      <img src="App_screenshots/Incident_Report_part1.png" width="100%">
      <p align="center">Incident Report_part1</p>
    </td>
    <td width="33%">
      <img src="App_screenshots/Incident_Report_part2.png" width="100%">
      <p align="center">Incident Report_part2</p>
    </td>
    <td width="34%">
      <img src="App_screenshots/Incident_Report_part3.png" width="100%">
      <p align="center">Incident Report_part3</p>
    </td>
  </tr>
</table>

### 3. Dashboard Summary

<table>
  <tr>
    <td width="33%">
      <img src="App_screenshots/Dashboard Summary.png" width="100%">
      <p align="center">Dashboard Summary</p>
    </td>
    <td width="33%">
      <img src="App_screenshots/Summary_Falling_1.png" width="100%">
      <p align="center">Individual Video Summary</p>
    </td>
    <td width="34%">
      <img src="App_screenshots/Video_Analysis_History.png" width="100%">
      <p align="center">Video_Analysis_History</p>
    </td>
  </tr>
</table>

## Known Limitations

- Detection accuracy depends on the visibility and confidence of the extracted human body keypoints.
- Camera positioning, lighting, occlusion, and video quality can affect pose estimation and tracking.
- The current detection thresholds are configured using the available test videos and may require further evaluation across more diverse environments.
- The system depends on consistent person tracking across consecutive frames.
- Changes in camera perspective and apparent body orientation may affect torso-angle and bounding-box-based posture measurements.
- The system is currently validated using recorded video samples rather than a continuous live camera feed.
- The LLM-generated explanation depends on the availability of the Ollama service.
- The system is an experimental fall detection prototype and assistant, it should not be treated as a substitute for human supervision, medical assessment, or emergency response.

## Repository Structure

```text
FallGuard/
│
├── data/                              # Test video inputs
│   ├── test_video_walking.mp4
│   ├── test_video_bending.mp4
│   ├── test_video_sitting.mp4
│   ├── test_video_lying.mp4
│   ├── test_video_falling.mp4
│   └── test_video_falling_2.mp4
│
├── models/
│   └── yolo11n-pose.pt                # Local only
│
├── notebooks/
│   └── FallGuard_Backend.ipynb        # Original backend development
│
├── outputs/
│   └── backend/                       # Selective generated outputs
│
├── src/
│   └── backend/
│       ├── __init__.py
│       ├── config.py
│       ├── feature_extractor.py
│       ├── fall_detector.py
│       ├── video_processor.py
│       └── incident_report.py
│
├── frontend/
│   ├── app.py                          # Streamlit application
│   └── database.py                     # SQLite history functions
│
├── fallguard_history.db                # Local runtime database (Git-ignored)
│
├── README.md
├── requirements.txt
└── .gitignore
```

### Backend Modules

- `__init__.py`: Marks the backend directory as a Python package.
- `config.py`: Centralizes project paths, YOLO model configuration, inference device, video inputs, smoothing parameters, fall detection thresholds, and Ollama settings.
- `feature_extractor.py`: Calculates posture and movement features from extracted pose records, integrates the features, and applies rolling median smoothing.
- `fall_detector.py`: Identifies horizontal posture intervals, evaluates potential fall transitions, checks horizontal persistence and low movement, and generates consolidated fall evaluation results.
- `video_processor.py`: Loads the YOLO pose model, extracts pose records using ByteTrack, processes individual videos, calculates features, and executes the complete multi-video fall evaluation pipeline.
- `incident_report.py`: Generates structured incident reports for confirmed falls and integrates Ollama to produce plain-language explanations of verified detection evidence.

## Running the Backend

The validated backend workflow uses the existing Jetson Docker and Conda environment.

### 1. Start the Docker container

From the Jetson host terminal:

```bash
docker start jetson_fallguard
docker exec -it jetson_fallguard bash
```

### 2. Activate the Conda environment

Inside the Docker container:

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate fallguard_env
```

Navigate to the project directory:

```bash
cd /home/jetson_fallguard
```

### 3. Verify the backend modules

Compile the backend modules:

```bash
python -m compileall -q src/backend
```

A successful compilation produces no error output.

### 4. Load the YOLO model

The YOLO11n-Pose weights should be placed at:

```text
models/yolo11n-pose.pt
```

The model path and inference device are configured in:

```text
src/backend/config.py
```

### 5. Execute the backend

The modular backend exposes reusable functions for loading the pose model, processing videos, evaluating fall detection, and generating incident reports.

The complete video-processing workflow is implemented through:

```python
from src.backend.video_processor import (
    load_pose_model,
    process_videos
)
```

Incident reports can be generated using:

```python
from src.backend.incident_report import (
    generate_incident_report
)
```

The video processing workflow and incident-report generation have been successfully executed and tested on Jetson.

### 6. Ollama Configuration

Ensure that Ollama is running and that the `llama3.2:1b` model is available.

The Ollama endpoint and model name are configured in:

```text
src/backend/config.py
```

Update the endpoint if the Docker network configuration changes.

## Running the Frontend

The Streamlit frontend runs inside the existing `jetson_fallguard` Docker container and uses the `fallguard_env` Conda environment.

### 1. Start the Docker container

From the Jetson host terminal:

```bash
docker start jetson_fallguard
docker exec -it jetson_fallguard bash
```

### 2. Activate the Conda environment

Inside the Docker container:

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate fallguard_env
cd /home/jetson_fallguard
```

### 3. Start the Streamlit application

In the current Jetson environment, use the following command to start Streamlit:

```bash
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python -m streamlit run frontend/app.py --server.address 0.0.0.0 --server.port 8501
```

The environment variable selects the Python implementation of Protobuf, which works around the Protobuf import issue encountered in this environment.

Open the Streamlit application from a browser using the Jetson host address and port made accessible through the configured network or SSH port forwarding:

```text
http://<jetson-host-address>:8501
```

Keep the terminal running while using the application. Stop Streamlit with `Ctrl + C`.

### 4. Application workflow

1. Open the **Video Analysis** tab.
2. Upload an MP4, AVI, or MOV video.
3. Select **Analyze Video**.
4. Review the detection summary and detailed evaluation.
5. Download the evaluation CSV and, when a confirmed fall is detected, the incident report TXT file.
6. Open **Dashboard & Summary** to review all videos analyzed during the current application session.

## Future Development

Potential future improvements include:

- Explore real-time fall detection using live camera feeds.
- Provide visual representations of pose estimation and fall detection results.
- Evaluate detection performance using a larger and more diverse collection of video samples.
- Investigate improvements to pose estimation and tracking under challenging lighting, camera angles, and occlusion.
- Evaluate the system across different environments and camera perspectives.

## Disclaimer

FallGuard is an experimental computer vision-based fall detection prototype. Its alerts are based on video analysis and should not be considered medical diagnoses or confirmation of injury. The system is intended as an assistive monitoring tool and should not replace human supervision, professional medical assessment, or emergency response.

### Video Sources
https://www.pexels.com/search/videos

https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos


### Project Presentation
Here is a link to the project presentation:

https://drive.google.com/file/d/16b0DgiqlIATqC5wSzz-uF3D8AvaU8giq/view?usp=drive_link
