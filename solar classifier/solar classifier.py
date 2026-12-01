
# ============================================================
# SOLAR ACTIVITY CLASSIFICATION USING HIDDEN MARKOV MODEL
# Dataset: NOAA GOES X-ray Measurements
# Algorithm: Gaussian Hidden Markov Model
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import urllib.request

from hmmlearn.hmm import GaussianHMM

# ------------------------------------------------------------
# STEP 1: DOWNLOAD REAL SOLAR DATA FROM NOAA
# ------------------------------------------------------------

print("\nDownloading solar X-ray data from NOAA...")

URL = (
    "https://services.swpc.noaa.gov/json/goes/primary/"
    "xrays-7-day.json"
)

try:
    with urllib.request.urlopen(URL, timeout=30) as response:
        data = pd.read_json(response)

    print("Data downloaded successfully!")

except Exception as e:
    print("Unable to download data:", e)
    raise SystemExit

# ------------------------------------------------------------
# STEP 2: SELECT THE REQUIRED X-RAY MEASUREMENTS
# ------------------------------------------------------------

# Select the 0.1-0.8 nm energy band.

data = data[
    data["energy"].astype(str).str.contains(
        "0.1-0.8", case=False, na=False
    )
].copy()

# Convert timestamps and measurements.

data["time_tag"] = pd.to_datetime(
    data["time_tag"], errors="coerce", utc=True
)

data["flux"] = pd.to_numeric(
    data["flux"], errors="coerce"
)

# Use observed_flux when corrected flux is unavailable.

if "observed_flux" in data.columns:
    observed = pd.to_numeric(
        data["observed_flux"], errors="coerce"
    )

    data["flux"] = data["flux"].fillna(observed)

# Remove invalid measurements.

data = data.dropna(subset=["time_tag", "flux"])

data = data[
    (data["flux"] > 0) &
    np.isfinite(data["flux"])
]

# Sort measurements chronologically.

data = data.sort_values("time_tag")
data = data.drop_duplicates(subset=["time_tag"])

if len(data) < 100:
    print("Not enough valid measurements to train the HMM.")
    raise SystemExit

print("\nNumber of valid observations:", len(data))

# ------------------------------------------------------------
# STEP 3: DATA PREPROCESSING
# ------------------------------------------------------------

# Logarithmic transformation:
# Solar X-ray flux values can vary across several orders
# of magnitude, so log10 makes the data easier to model.

data["log_flux"] = np.log10(data["flux"])

# Convert the measurements into a NumPy array.

X = data["log_flux"].values.reshape(-1, 1)

# Standardise the feature.

mean_value = X.mean()
std_value = X.std()

if std_value == 0:
    print("The measurements have no variation.")
    raise SystemExit

X_scaled = (X - mean_value) / std_value

# ------------------------------------------------------------
# STEP 4: TRAIN THE GAUSSIAN HIDDEN MARKOV MODEL
# ------------------------------------------------------------

print("\nTraining Gaussian Hidden Markov Model...")

model = GaussianHMM(
    n_components=3,
    covariance_type="diag",
    n_iter=200,
    random_state=42,
    min_covar=0.01
)

model.fit(X_scaled)

print("HMM training completed!")

print("Model converged:", model.monitor_.converged)

# ------------------------------------------------------------
# STEP 5: PREDICT HIDDEN ACTIVITY STATES
# ------------------------------------------------------------

# Viterbi algorithm identifies the most likely
# sequence of hidden states.

hidden_states = model.predict(X_scaled)

data["Hidden_State"] = hidden_states

# ------------------------------------------------------------
# STEP 6: INTERPRET THE THREE HIDDEN STATES
# ------------------------------------------------------------

# The HMM produces numerical state IDs.
# We sort them by their mean log-flux values.
# Lowest mean = Low activity.
# Highest mean = High activity.

state_means = model.means_.flatten()

sorted_states = np.argsort(state_means)

state_names = {
    sorted_states[0]: "Low Activity",
    sorted_states[1]: "Moderate Activity",
    sorted_states[2]: "High Activity"
}

data["Activity_Level"] = data["Hidden_State"].map(
    state_names
)

print("\nActivity State Interpretation:")

for state in sorted_states:
    print(
        state_names[state],
        "-> Mean log flux:",
        round(state_means[state], 4)
    )

# ------------------------------------------------------------
# STEP 7: DISPLAY STATE DISTRIBUTION
# ------------------------------------------------------------

print("\nSolar Activity Distribution:")

distribution = data["Activity_Level"].value_counts()

for activity, count in distribution.items():
    percentage = (count / len(data)) * 100

    print(
        activity,
        ":",
        count,
        "observations (",
        round(percentage, 2),
        "% )"
    )

# ------------------------------------------------------------
# STEP 8: DISPLAY TRANSITION PROBABILITY MATRIX
# ------------------------------------------------------------

print("\nTransition Probability Matrix:")

transition_matrix = pd.DataFrame(
    model.transmat_,
    index=[f"State {i}" for i in range(3)],
    columns=[f"State {i}" for i in range(3)]
)

print(transition_matrix.round(4))

# ------------------------------------------------------------
# STEP 9: SAVE RESULTS
# ------------------------------------------------------------

data.to_csv(
    "solar_activity_results.csv",
    index=False
)

transition_matrix.to_csv(
    "transition_probability_matrix.csv"
)

print("\nResults saved successfully!")

# ------------------------------------------------------------
# STEP 10: VISUALISE SOLAR X-RAY MEASUREMENTS
# ------------------------------------------------------------

plt.figure(figsize=(13, 5))

plt.plot(
    data["time_tag"],
    data["flux"],
    linewidth=0.8
)

plt.yscale("log")

plt.title("Solar X-Ray Flux Measurements - NOAA GOES")
plt.xlabel("Time")
plt.ylabel("X-Ray Flux (W/m²)")

plt.xticks(rotation=30)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("solar_xray_measurements.png", dpi=300)

plt.show()

# ------------------------------------------------------------
# STEP 11: VISUALISE HMM CLASSIFICATION
# ------------------------------------------------------------

plt.figure(figsize=(13, 5))

activity_numeric = data["Hidden_State"].map(
    {
        state: rank
        for rank, state in enumerate(sorted_states)
    }
)

plt.scatter(
    data["time_tag"],
    activity_numeric,
    s=8
)

plt.yticks(
    [0, 1, 2],
    ["Low Activity", "Moderate Activity", "High Activity"]
)

plt.title("Solar Activity Classification Using HMM")
plt.xlabel("Time")
plt.ylabel("Predicted Activity State")

plt.xticks(rotation=30)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("solar_activity_classification.png", dpi=300)

plt.show()

# ------------------------------------------------------------
# STEP 12: VISUALISE TRANSITION PROBABILITIES
# ------------------------------------------------------------

plt.figure(figsize=(7, 6))

plt.imshow(
    model.transmat_,
    interpolation="nearest",
    cmap="Blues",
    vmin=0,
    vmax=1
)

plt.colorbar(label="Transition Probability")

plt.xticks(
    range(3),
    ["Low", "Moderate", "High"]
)

plt.yticks(
    range(3),
    ["Low", "Moderate", "High"]
)

plt.title("HMM State Transition Probability Matrix")

for i in range(3):
    for j in range(3):
        plt.text(
            j, i,
            f"{model.transmat_[i, j]:.3f}",
            ha="center",
            va="center"
        )

plt.xlabel("Next Activity State")
plt.ylabel("Current Activity State")

plt.tight_layout()

plt.savefig("transition_matrix.png", dpi=300)

plt.show()

