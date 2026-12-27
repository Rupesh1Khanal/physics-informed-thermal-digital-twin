
import torch
from pathlib import Path

from thermotwin.inference import predict_temperature
from thermotwin.model import TemperaturePINN

# Locate the saved model

project_dir = Path(__file__).resolve().parents[1]
model_path = project_dir / "models" / "thermotwin_pinn.pt"


# Load checkpoint without training
checkpoint = torch.load(
    model_path,
    map_location="cpu",
    weights_only=True
)

print("Checkpoint loaded successfully!")

print("Best epoch:", checkpoint["best_epoch"])
print("Validation loss:", checkpoint["best_val_loss"])

print("Saved normalization parameters:")
for name in ["x_min", "x_max", "t_min", "t_max", "T_min", "T_max"]:
    print(f"{name}: {checkpoint[name]}")

print("Number of saved parameter tensors:",
      len(checkpoint["model_state_dict"]))


# Load our trained weights
model = TemperaturePINN()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Choose a position and time
x = 0.5       # metres
time = 0.0    # seconds

# Normalize the inputs
x_norm = (x - checkpoint["x_min"]) / (
    checkpoint["x_max"] - checkpoint["x_min"]
)

t_norm = (time - checkpoint["t_min"]) / (
    checkpoint["t_max"] - checkpoint["t_min"]
)

inputs = torch.tensor(
    [[x_norm, t_norm]],
    dtype=torch.float32
)

# Predict temperature
with torch.no_grad():
    T_norm = model(inputs).item()

# Convert normalized prediction back to Celsius
T_pred = (
    T_norm * (checkpoint["T_max"] - checkpoint["T_min"])
    + checkpoint["T_min"]
)

print(f"Position: {x} m")
print(f"Time: {time} s")
print(f"Predicted temperature: {T_pred:.4f} °C")


import numpy as np

# Load our numerical reference solution
reference = np.load(
    project_dir / "data" / "reference_temperature_field.npz"
)

x_values = reference["x"]
time_values = reference["time"]
T_reference = reference["temperature_field"]

# Find the nearest reference grid location
x_idx = np.argmin(np.abs(x_values - x))
t_idx = np.argmin(np.abs(time_values - time))

# Extract the reference temperature
T_true = T_reference[t_idx, x_idx]

# Calculate absolute prediction error
error = abs(T_pred - T_true)

print("\n--- Prediction Validation ---")
print(f"Reference position: {x_values[x_idx]:.4f} m")
print(f"Reference time: {time_values[t_idx]:.4f} s")
print(f"PINN prediction: {T_pred:.4f} °C")
print(f"Reference temperature: {T_true:.4f} °C")
print(f"Absolute error: {error:.4f} °C")


# Test the reusable function
temperature = predict_temperature(0.5, 0.0)

print("\n--- Reusable Function Test ---")
print(f"Predicted temperature: {temperature:.4f} °C")
