
import os
import io
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

CHANNELS = ["Ia", "Ib", "Ic", "Va", "Vb", "Vc"]
CLASS_NAMES = ["Normal", "A-G", "B-C", "A-B-G", "A-B-C", "A-B-C-G"]
WINDOW_SIZE = 128
REVIEW_THRESHOLD = 0.60

st.set_page_config(
    page_title="GridGuard AI",
    page_icon="⚡",
    layout="wide"
)

@st.cache_resource
def load_system():

    detection_model = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "fault_detection_cnn.keras")
    )

    classification_model = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "fault_classification_cnn.keras")
    )

    detection_data = np.load(
        os.path.join(DATA_DIR, "detection_windows.npz")
    )

    classification_data = np.load(
        os.path.join(DATA_DIR, "classification_windows.npz")
    )

    det_mean = detection_data["mean"]
    det_std = detection_data["std"]

    cls_mean = classification_data["mean"]
    cls_std = classification_data["std"]

    if list(detection_data["channel_names"]) != CHANNELS:
        raise ValueError("Detection channel order mismatch.")

    if list(classification_data["channel_names"]) != CHANNELS:
        raise ValueError("Classification channel order mismatch.")

    if np.any(det_std <= 0) or np.any(cls_std <= 0):
        raise ValueError("Invalid normalization standard deviation.")

    return (
        detection_model,
        classification_model,
        det_mean,
        det_std,
        cls_mean,
        cls_std
    )


def create_windows(df):

    values = df[CHANNELS].to_numpy(dtype=np.float32)

    total = len(values) // WINDOW_SIZE
    usable = total * WINDOW_SIZE

    if total == 0:
        raise ValueError(
            "At least 128 complete measurement rows are required."
        )

    windows = values[:usable].reshape(
        total, WINDOW_SIZE, len(CHANNELS)
    )

    discarded = len(values) - usable

    return windows, discarded


def save_results(results_df, filename, mode):

    os.makedirs(RESULT_DIR, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    safe_name = os.path.basename(filename).replace(".csv", "")

    run_id = f"{timestamp}_{safe_name}"

    results_df = results_df.copy()
    results_df.insert(0, "Run ID", run_id)
    results_df.insert(1, "Source File", filename)
    results_df.insert(2, "Analysis Mode", mode)

    result_path = os.path.join(
        RESULT_DIR, f"{run_id}_results.csv"
    )

    results_df.to_csv(result_path, index=False)

    history_path = os.path.join(
        RESULT_DIR, "prediction_history.csv"
    )

    if os.path.exists(history_path):
        old_history = pd.read_csv(history_path)
        history = pd.concat(
            [old_history, results_df],
            ignore_index=True
        )
    else:
        history = results_df

    history.to_csv(history_path, index=False)

    return results_df, result_path


# ------------------------------
# HEADER
# ------------------------------

st.title("⚡ GridGuard AI")
st.subheader("Electrical Fault Detection and Classification")

st.caption(
    "Research prototype | Six-channel electrical measurements | "
    "128-sample analysis windows"
)

try:

    (
        detection_model,
        classification_model,
        det_mean,
        det_std,
        cls_mean,
        cls_std
    ) = load_system()

except Exception as error:

    st.error(f"System loading error: {error}")
    st.stop()


# ------------------------------
# SIDEBAR
# ------------------------------

st.sidebar.title("GridGuard AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "AI Analysis",
        "Prediction History",
        "About the System"
    ]
)

st.sidebar.divider()

st.sidebar.success("Fault Detection CNN: Ready")
st.sidebar.success("Fault Classification CNN: Ready")

st.sidebar.caption("Input: Ia, Ib, Ic, Va, Vb, Vc")

# ------------------------------
# AI ANALYSIS
# ------------------------------

if page == "AI Analysis":

    mode = st.radio(
        "Select analysis task",
        [
            "Fault Detection",
            "Six-Class Fault Classification"
        ],
        horizontal=True
    )

    st.info(
        "Select the analysis task, not the expected fault label. "
        "The selected CNN generates its own predictions."
    )

    uploaded_file = st.file_uploader(
        "Upload electrical measurements",
        type=["csv"],
        help="CSV must contain Ia, Ib, Ic, Va, Vb and Vc."
    )

    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()

        try:

            original_df = pd.read_csv(
                io.BytesIO(file_bytes)
            )

            missing = [
                c for c in CHANNELS
                if c not in original_df.columns
            ]

            if missing:
                st.error(
                    "Missing required channels: "
                    + ", ".join(missing)
                )
                st.stop()

            signal_df = original_df[CHANNELS].apply(
                pd.to_numeric,
                errors="coerce"
            )

            if signal_df.isna().any().any():
                st.error(
                    "CSV contains missing or non-numeric values."
                )
                st.stop()

            if not np.isfinite(signal_df.to_numpy()).all():
                st.error("CSV contains infinite values.")
                st.stop()

            windows, discarded = create_windows(signal_df)

            st.success(
                f"Loaded {len(signal_df):,} rows and "
                f"created {len(windows)} complete windows."
            )

            if discarded:
                st.warning(
                    f"{discarded} final rows were unused because "
                    "they did not complete a 128-sample window."
                )

            with st.expander("Preview input measurements", expanded=False):

                st.dataframe(
                    signal_df.head(20),
                    use_container_width=True
                )

            with st.expander("View six electrical signals", expanded=True):

                fig, axes = plt.subplots(
                    3, 2, figsize=(14, 9)
                )

                for i, channel in enumerate(CHANNELS):

                    ax = axes.flatten()[i]

                    ax.plot(signal_df[channel].values)
                    ax.set_title(channel)
                    ax.set_xlabel("Sample index")
                    ax.set_ylabel("Measurement")
                    ax.grid(alpha=0.3)

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            if st.button(
                "Run AI Analysis",
                type="primary",
                use_container_width=True
            ):

                progress = st.progress(0)

                if mode == "Fault Detection":

                    normalized = (
                        windows - det_mean
                    ) / det_std

                    probabilities = detection_model.predict(
                        normalized,
                        verbose=0
                    ).reshape(-1)

                    rows = []

                    for i, probability in enumerate(probabilities):

                        predicted = (
                            "Fault" if probability >= 0.5
                            else "Normal"
                        )

                        confidence = max(
                            probability, 1 - probability
                        )

                        rows.append({
                            "Window": i + 1,
                            "Start Row": i * WINDOW_SIZE + 1,
                            "End Row": (i + 1) * WINDOW_SIZE,
                            "Prediction": predicted,
                            "Normal Probability": 1 - probability,
                            "Fault Probability": probability,
                            "Confidence": confidence,
                            "Review Required": (
                                confidence < REVIEW_THRESHOLD
                            )
                        })

                        progress.progress(
                            (i + 1) / len(probabilities)
                        )

                else:

                    normalized = (
                        windows - cls_mean
                    ) / cls_std

                    probabilities = classification_model.predict(
                        normalized,
                        verbose=0
                    )

                    rows = []

                    for i, prob in enumerate(probabilities):

                        predicted_index = int(np.argmax(prob))

                        confidence = float(
                            prob[predicted_index]
                        )

                        row = {
                            "Window": i + 1,
                            "Start Row": i * WINDOW_SIZE + 1,
                            "End Row": (i + 1) * WINDOW_SIZE,
                            "Prediction": CLASS_NAMES[predicted_index],
                            "Confidence": confidence,
                            "Review Required": (
                                confidence < REVIEW_THRESHOLD
                            )
                        }

                        for name, value in zip(CLASS_NAMES, prob):
                            row[f"P_{name}"] = float(value)

                        rows.append(row)

                        progress.progress(
                            (i + 1) / len(probabilities)
                        )

                results_df = pd.DataFrame(rows)

                saved_results, saved_path = save_results(
                    results_df,
                    uploaded_file.name,
                    mode
                )

                st.session_state["last_run"] = {
                    "hash": file_hash,
                    "mode": mode,
                    "results": saved_results,
                    "path": saved_path
                }

                st.success("Analysis completed and saved to Google Drive.")

            # Display only results for the current uploaded file and mode
            last_run = st.session_state.get("last_run")

            if (
                last_run is not None
                and last_run["hash"] == file_hash
                and last_run["mode"] == mode
            ):

                results = last_run["results"]

                st.divider()
                st.header("AI Prediction Results")

                total = len(results)
                review_count = int(
                    results["Review Required"].sum()
                )

                c1, c2, c3 = st.columns(3)

                c1.metric("Analyzed Windows", total)
                c2.metric("Flagged for Review", review_count)
                c3.metric(
                    "Average Confidence",
                    f"{results['Confidence'].mean():.1%}"
                )

                if review_count:
                    st.warning(
                        f"{review_count} window(s) have confidence "
                        f"below the provisional {REVIEW_THRESHOLD:.0%} "
                        "review threshold. Check the original signals."
                    )

                if mode == "Fault Detection":

                    normal_count = int(
                        (results["Prediction"] == "Normal").sum()
                    )

                    fault_count = int(
                        (results["Prediction"] == "Fault").sum()
                    )

                    a, b = st.columns(2)
                    a.metric("Normal Windows", normal_count)
                    b.metric("Fault Windows", fault_count)

                st.subheader("Window-by-Window Results")

                st.dataframe(
                    results.drop(
                        columns=["Run ID", "Source File", "Analysis Mode"],
                        errors="ignore"
                    ),
                    use_container_width=True
                )

                csv_data = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Prediction Report",
                    csv_data,
                    file_name="GridGuard_AI_Predictions.csv",
                    mime="text/csv"
                )

                st.caption(
                    f"Permanent report: {last_run['path']}"
                )

        except Exception as error:

            st.error(f"Input or analysis error: {error}")


# ------------------------------
# PREDICTION HISTORY
# ------------------------------

elif page == "Prediction History":

    st.header("Prediction History")

    history_path = os.path.join(
        RESULT_DIR, "prediction_history.csv"
    )

    if os.path.exists(history_path):

        history = pd.read_csv(history_path)

        st.metric("Stored prediction records", len(history))

        st.dataframe(
            history,
            use_container_width=True
        )

        st.download_button(
            "Download Complete History",
            history.to_csv(index=False).encode("utf-8"),
            file_name="GridGuard_AI_History.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No analysis history exists yet. "
            "Upload a CSV and run an analysis first."
        )


# ------------------------------
# ABOUT
# ------------------------------

elif page == "About the System":

    st.header("About GridGuard AI")

    st.write("""
    GridGuard AI is a research prototype for electrical
    fault detection and classification.

    It contains two independent CNN models:

    **1. Fault Detection CNN**
    - Normal versus Fault
    - Uses detection-specific normalization

    **2. Six-Class Classification CNN**
    - Normal
    - A-G
    - B-C
    - A-B-G
    - A-B-C
    - A-B-C-G
    - Uses classification-specific normalization

    Both models process six channels:
    Ia, Ib, Ic, Va, Vb and Vc.

    Each analysis window contains 128 samples.

    The current models use a small public simulated dataset.
    They have not been validated using independent Ghazikot
    feeder events or live micro-PMU measurements.

    The 60% review flag is a provisional interface rule,
    not a calibrated probability guarantee.

    This application is not an operational protection relay.
    """)
