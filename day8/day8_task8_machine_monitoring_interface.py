
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# MACHINESENSE AI
# DAY 8 TASK 8 - CLOUD READY DASHBOARD
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

PREDICTION_FILE = BASE_DIR / "multimachine_cloud_predictions.csv"
ALERT_FILE = BASE_DIR / "multimachine_cloud_alerts.csv"

NOTIFICATION_FILE = BASE_DIR / "multimachine_cloud_notifications.csv"

HEALTH_FILE = BASE_DIR / "multimachine_cloud_health_status.csv"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MACHINESENSE AI",
    page_icon="M",
    layout="wide"
)


# ============================================================
# HEADER
# ============================================================

st.title("MACHINESENSE AI")

st.subheader(
    "Industrial Machine Monitoring Interface"
)

st.caption(
    "Sensor Monitoring | Frozen ML Predictions | "
    "Alert History | Machine Health Notifications"
)

st.info(
    "Dataset includes original stored records and additional simulated "
    "multi-machine test readings. These are not live factory sensor feeds."
)

st.divider()


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(ttl=5)
def load_data():

    required_files = [
        PREDICTION_FILE,
        ALERT_FILE,
        NOTIFICATION_FILE,
        HEALTH_FILE
    ]

    for file in required_files:

        if not file.exists():

            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    predictions = pd.read_csv(PREDICTION_FILE)

    alerts = pd.read_csv(ALERT_FILE)

    notifications = pd.read_csv(NOTIFICATION_FILE)

    health = pd.read_csv(HEALTH_FILE)

    return predictions, alerts, notifications, health


try:

    predictions, alerts, notifications, health = load_data()

except Exception as error:

    st.error(
        f"Data loading failed: {error}"
    )

    st.stop()


# ============================================================
# PREDICTION DATA VALIDATION
# ============================================================

required_prediction_columns = [
    "Timestamp",
    "Machine_ID",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Anomaly_Score",
    "Threshold",
    "Prediction",
    "Prediction_Status",
    "Model_Version"
]

missing_columns = [
    column
    for column in required_prediction_columns
    if column not in predictions.columns
]

if missing_columns:

    st.error(
        f"Missing prediction columns: {missing_columns}"
    )

    st.stop()


# ============================================================
# DATA TYPE CONVERSION
# ============================================================

predictions["Timestamp"] = pd.to_datetime(
    predictions["Timestamp"],
    format="ISO8601",
    errors="coerce",
    utc=True
)

numeric_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Anomaly_Score",
    "Threshold",
    "Prediction"
]

for column in numeric_columns:

    predictions[column] = pd.to_numeric(
        predictions[column],
        errors="coerce"
    )


predictions = predictions.dropna(
    subset=[
        "Timestamp",
        "Machine_ID",
        "Anomaly_Score",
        "Prediction"
    ]
).copy()


if predictions.empty:

    st.error(
        "No valid prediction records found."
    )

    st.stop()


predictions = predictions.sort_values(
    "Timestamp"
)


# ============================================================
# OTHER DATASET VALIDATION
# ============================================================

dataset_requirements = [
    (
        "Alert",
        alerts,
        [
            "Machine_ID",
            "Timestamp",
            "Acknowledgement_Status"
        ]
    ),
    (
        "Notification",
        notifications,
        [
            "Machine_ID",
            "Timestamp",
            "Severity"
        ]
    ),
    (
        "Health",
        health,
        [
            "Machine_ID",
            "Health_Status",
            "Severity",
            "Latest_Anomaly_Score",
            "Health_Message"
        ]
    )
]

for name, dataframe, required in dataset_requirements:

    missing = [
        column
        for column in required
        if column not in dataframe.columns
    ]

    if missing:

        st.error(
            f"{name} dataset missing columns: {missing}"
        )

        st.stop()


# ============================================================
# SIDEBAR MONITORING CONTROLS
# ============================================================

st.sidebar.title("Monitoring Controls")

machines = sorted(
    predictions["Machine_ID"]
    .dropna()
    .unique()
    .tolist()
)

if not machines:

    st.error(
        "No machine records available."
    )

    st.stop()


selected_machines = st.sidebar.multiselect(
    "Select Machines",
    options=machines,
    default=machines
)

if not selected_machines:
    st.warning("Select at least one machine to view monitoring data.")
    st.stop()


if st.sidebar.button(
    "Refresh Data Now",
    width="stretch"
):

    st.cache_data.clear()

    st.rerun()


st.sidebar.caption(
    "Click Refresh Data Now to reload the monitoring CSV files."
)

st.sidebar.divider()

st.sidebar.info(
    "MACHINESENSE AI monitors stored sensor prediction records."
)


# ============================================================
# FILTER SELECTED MACHINE
# ============================================================

machine_data = predictions[
    predictions["Machine_ID"].isin(selected_machines)
].copy()

if machine_data.empty:
    st.warning("No readings available for the selected machines.")
    st.stop()

machine_data = machine_data.sort_values("Timestamp")
latest = machine_data.iloc[-1]

machine_alerts = alerts[
    alerts["Machine_ID"].isin(selected_machines)
].copy()

machine_notifications = notifications[
    notifications["Machine_ID"].isin(selected_machines)
].copy()

machine_health = health[
    health["Machine_ID"].isin(selected_machines)
].copy()


# ============================================================
# MACHINE OVERVIEW
# ============================================================

st.header("Machine Overview")

total_readings = len(machine_data)

normal_count = int(
    (machine_data["Prediction"] == 0).sum()
)

anomaly_count = int(
    (machine_data["Prediction"] == 1).sum()
)

anomaly_rate = (
    anomaly_count / total_readings * 100
    if total_readings > 0
    else 0
)


col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Readings",
    f"{total_readings:,}"
)

col2.metric(
    "Normal Predictions",
    f"{normal_count:,}"
)

col3.metric(
    "Anomaly Indicators",
    f"{anomaly_count:,}"
)

col4.metric(
    "Anomaly Rate",
    f"{anomaly_rate:.2f}%"
)


# ============================================================
# MACHINE HEALTH STATUS
# ============================================================

st.divider()

st.header(
    "Latest Machine Health Status"
)


if not machine_health.empty:

    health_display = machine_health.copy()

    health_display["Latest_Timestamp"] = pd.to_datetime(
        health_display["Latest_Timestamp"],
        format="ISO8601",
        errors="coerce",
        utc=True
    )

    st.dataframe(
        health_display.sort_values(
            "Latest_Timestamp",
            ascending=False
        ),
        width="stretch"
    )

else:
    st.warning("No health status records are available for the selected machines.")


# ============================================================
# LATEST SENSOR READINGS
# ============================================================

st.divider()

st.header(
    "Latest Sensor Readings"
)


sensor_values = [
    (
        "Air Temperature",
        "Air temperature [K]",
        "K"
    ),
    (
        "Process Temperature",
        "Process temperature [K]",
        "K"
    ),
    (
        "Rotational Speed",
        "Rotational speed [rpm]",
        "RPM"
    ),
    (
        "Torque",
        "Torque [Nm]",
        "Nm"
    ),
    (
        "Tool Wear",
        "Tool wear [min]",
        "min"
    )
]


latest_per_machine = (
    machine_data.sort_values("Timestamp")
    .groupby("Machine_ID", as_index=False)
    .tail(1)
    .sort_values("Machine_ID")
)

latest_sensor_display = latest_per_machine[
    ["Machine_ID", "Timestamp"]
    + [column for _, column, _ in sensor_values]
].copy()

st.dataframe(
    latest_sensor_display,
    width="stretch"
)

st.caption(
    f"Latest selected reading timestamp: {latest['Timestamp']}"
)


# ============================================================
# SENSOR TREND ANALYSIS
# ============================================================

st.divider()

st.header(
    "Sensor Trend Analysis"
)


chart_data = machine_data.tail(200)


sensor_charts = [
    (
        "Air temperature [K]",
        "Air Temperature",
        "K"
    ),
    (
        "Process temperature [K]",
        "Process Temperature",
        "K"
    ),
    (
        "Rotational speed [rpm]",
        "Rotational Speed",
        "RPM"
    ),
    (
        "Torque [Nm]",
        "Torque",
        "Nm"
    ),
    (
        "Tool wear [min]",
        "Tool Wear",
        "min"
    )
]


for column, title, unit in sensor_charts:

    valid_chart_data = chart_data.dropna(
        subset=[column]
    )

    if valid_chart_data.empty:

        st.warning(
            f"No valid data available for {title}."
        )

        continue


    fig = px.line(
        valid_chart_data,
        x="Timestamp",
        y=column,
        color="Machine_ID",
        title=f"{title} Trend by Machine",
        labels={
            column: unit,
            "Timestamp": "Timestamp"
        }
    )


    fig.update_layout(
        height=300,
        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        )
    )


    st.plotly_chart(
        fig,
        width="stretch"
    )


# ============================================================
# ML ANOMALY SCORE MONITORING
# ============================================================

st.divider()

st.header(
    "ML Anomaly Score Monitoring"
)


score_data = chart_data.dropna(
    subset=[
        "Anomaly_Score",
        "Threshold"
    ]
)


if not score_data.empty:

    fig = px.line(
        score_data,
        x="Timestamp",
        y="Anomaly_Score",
        color="Machine_ID",
        title="Anomaly Score vs Model Threshold by Machine",
        labels={
            "Anomaly_Score": "Anomaly Score",
            "Timestamp": "Timestamp"
        }
    )


    fig.add_scatter(
        x=score_data["Timestamp"],
        y=score_data["Threshold"],
        mode="lines",
        name="Model Threshold",
        line=dict(
            dash="dash"
        )
    )


    st.plotly_chart(
        fig,
        width="stretch"
    )


else:

    st.info(
        "No anomaly score data available."
    )


# ============================================================
# ALERT HISTORY
# ============================================================

st.divider()

st.header(
    "Alert History"
)


col1, col2, col3 = st.columns(3)


col1.metric(
    "Total Alerts",
    len(machine_alerts)
)


if not machine_alerts.empty:

    unacknowledged = (
        machine_alerts["Acknowledgement_Status"]
        .astype(str)
        .str.upper()
        == "UNACKNOWLEDGED"
    ).sum()

else:

    unacknowledged = 0


col2.metric(
    "Unacknowledged Alerts",
    int(unacknowledged)
)


col3.metric(
    "Notifications",
    len(machine_notifications)
)


if not machine_alerts.empty:

    alert_display = machine_alerts.copy()

    alert_display["Timestamp"] = pd.to_datetime(
        alert_display["Timestamp"],
        format="ISO8601",
        errors="coerce",
        utc=True
    )

    st.dataframe(
        alert_display.sort_values(
            "Timestamp",
            ascending=False
        ).head(20),
        width="stretch"
    )


else:

    st.info(
        "No alerts available for this machine."
    )


# ============================================================
# NOTIFICATION SEVERITY
# ============================================================

st.divider()

st.header(
    "Notification Severity"
)


if not machine_notifications.empty:

    severity_counts = (
        machine_notifications["Severity"]
        .value_counts()
        .rename_axis("Severity")
        .reset_index(name="Count")
    )


    fig = px.bar(
        severity_counts,
        x="Severity",
        y="Count",
        title="Notification Severity Distribution"
    )


    st.plotly_chart(
        fig,
        width="stretch"
    )


    notification_display = machine_notifications.copy()

    notification_display["Timestamp"] = pd.to_datetime(
        notification_display["Timestamp"],
        format="ISO8601",
        errors="coerce",
        utc=True
    )


    st.dataframe(
        notification_display.sort_values(
            "Timestamp",
            ascending=False
        ).head(20),
        width="stretch"
    )


else:

    st.info(
        "No notifications available."
    )


# ============================================================
# RECENT ML PREDICTIONS
# ============================================================

st.divider()

st.header(
    "Recent ML Predictions"
)


display_columns = [
    "Timestamp",
    "Machine_ID",
    "Prediction_Status",
    "Anomaly_Score",
    "Threshold",
    "Model_Version"
]


st.dataframe(
    machine_data.sort_values(
        "Timestamp",
        ascending=False
    )[display_columns].head(30),
    width="stretch"
)


# ============================================================
# MODEL INFORMATION
# ============================================================

st.divider()

st.header(
    "Model Information"
)


st.write(
    "**Model version:**",
    str(latest["Model_Version"])
)


st.write(
    "**Prediction interpretation:**"
)

st.write(
    "- 0 = Normal prediction"
)

st.write(
    "- 1 = Anomaly indicator"
)


st.warning(
    "These are model-generated anomaly indicators, "
    "not confirmed physical machine failures. "
    "Severity categories are heuristic project labels. "
    "This interface uses simulated sensor data and "
    "is not a production-approved safety monitoring system."
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "MACHINESENSE AI | DAY 8 TASK 8 | "
    "Machine Monitoring Interface"
)
