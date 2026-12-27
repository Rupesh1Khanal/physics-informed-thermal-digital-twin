
import numpy as np
from pathlib import Path

from thermotwin.inference import (
    predict_temperature,
    predict_temperature_grid
)
# Load numerical reference

project_dir = Path(__file__).resolve().parents[1]
data_path = project_dir / "data" / "reference_temperature_field.npz"

reference = np.load(data_path)

x_grid = reference["x"]
t_grid = reference["time"]
T_true = reference["temperature_field"]

# Test different positions and times
test_points = [
    (0.5, 0.0),
    (0.25, 50.0),
    (0.5, 100.0),
    (0.75, 150.0),
    (0.5, 200.0)
]

errors = []

for x, t in test_points:

    # Select nearest reference grid point
    ix = np.argmin(np.abs(x_grid - x))
    it = np.argmin(np.abs(t_grid - t))

    x_eval = float(x_grid[ix])
    t_eval = float(t_grid[it])

    # Predict at exactly the reference grid point
    prediction = predict_temperature(x_eval, t_eval)

    actual = T_true[it, ix]
    error = abs(prediction - actual)

    errors.append(error)

    print(
        f"x={x_eval:.3f} m, t={t_eval:.2f} s | "
        f"PINN={prediction:.4f} °C | "
        f"Reference={actual:.4f} °C | "
        f"Error={error:.4f} °C"
    )

print("\nMean absolute error (5 points):",
      round(np.mean(errors), 4), "°C")


# Compare individual and batch predictions

positions = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
test_time = 50.0

# Predict one position at a time
single_predictions = np.array([
    predict_temperature(float(x), test_time)
    for x in positions
])

# Predict all positions together
batch_predictions = predict_temperature_grid(
    positions,
    test_time
)

# Check output shape
assert batch_predictions.shape == (5,)

# Check numerical agreement
assert np.allclose(
    single_predictions,
    batch_predictions,
    atol=1e-4,
    rtol=1e-6
), "Batch and single predictions do not match!"

print("Batch inference test PASSED!")
