
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from thermotwin.inference import (
    predict_temperature,
    predict_temperature_grid
)


st.title("ThermoTwin")
st.subheader("Physics-Informed Thermal Digital Twin")

st.write(
    "Explore temperature predictions from our trained "
    "Physics-Informed Neural Network."
)

# User controls
x = st.slider(
    "Position (metres)",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.01
)

time = st.slider(
    "Time (seconds)",
    min_value=0.0,
    max_value=200.0,
    value=0.0,
    step=1.0
)

# Predict temperature at the selected point
temperature = predict_temperature(x, time)

st.metric(
    "Predicted temperature",
    f"{temperature:.2f} °C"
)

# Predict temperature across the entire material
positions = np.linspace(0, 1, 81)

temperatures = predict_temperature_grid(
    positions,
    time
)

# Visualize the temperature distribution

# Load the numerical reference solution
reference_path = (
    Path(__file__).resolve().parent
    / "data"
    / "reference_temperature_field.npz"
)

with np.load(reference_path) as reference:
    x_grid = reference["x"]
    time_grid = reference["time"]
    T_reference = reference["temperature_field"]

# Interpolate reference temperatures to the selected time
reference_profile = np.array([
    np.interp(time, time_grid, T_reference[:, i])
    for i in range(len(x_grid))
])

# Compare PINN predictions with numerical reference
assert np.allclose(positions, x_grid), (
    "Prediction grid and reference grid must match."
)

errors = np.asarray(temperatures) - reference_profile

mae = np.mean(np.abs(errors))

rmse = np.sqrt(np.mean(errors**2))

max_error = np.max(np.abs(errors))


# Find where the largest prediction error occurs
max_error_index = np.argmax(np.abs(errors))


# Check boundary predictions against the reference
left_error = temperatures[0] - reference_profile[0]
right_error = temperatures[-1] - reference_profile[-1]

st.write("### Boundary Diagnostics")

st.write(
    f"Left boundary prediction: {temperatures[0]:.4f} °C"
)

st.write(
    f"Right boundary prediction: {temperatures[-1]:.4f} °C"
)

st.write(
    f"Left boundary error: {left_error:+.4f} °C"
)

st.write(
    f"Right boundary error: {right_error:+.4f} °C"
)


max_error_position = positions[max_error_index]

st.write(
    f"Largest error occurs at x = {max_error_position:.3f} m"
)

print("Maximum error position:", max_error_position)
print("PINN temperature:", temperatures[max_error_index])
print("Reference temperature:", reference_profile[max_error_index])


st.subheader("Model Evaluation")

col1, col2, col3 = st.columns(3)

col1.metric("MAE", f"{mae:.4f} °C")
col2.metric("RMSE", f"{rmse:.4f} °C")
col3.metric("Max Error", f"{max_error:.4f} °C")


fig, ax = plt.subplots(figsize=(8, 4))

ax.plot(
    positions,
    temperatures,
    label="PINN prediction"
)
ax.plot(
    x_grid,
    reference_profile,
    linestyle="--",
    label="Numerical reference"
)

ax.axvline(
    x,
    linestyle="--",
    label="Selected position"
)

ax.set_xlabel("Position (m)")
ax.set_ylabel("Temperature (°C)")
ax.set_title(f"Temperature distribution at t = {time:.1f} s")
ax.grid(alpha=0.3)
ax.legend()

st.pyplot(fig)
plt.close(fig)

st.caption(
    "Research prototype trained on synthetic heat-equation data. "
    "Not validated for industrial operation."
)
