
from pathlib import Path
from functools import lru_cache

import torch

import numpy as np

from thermotwin.model import TemperaturePINN


@lru_cache(maxsize=1)
def load_model():
    """Load the trained PINN and its normalization settings."""

    project_dir = Path(__file__).resolve().parent.parent

    model_path = (
        project_dir / "models" / "thermotwin_pinn.pt"
    )

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model = TemperaturePINN()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint


def predict_temperature(x, time):
    """Predict temperature in °C at position x (m) and time (s)."""

    model, checkpoint = load_model()

    # Reject inputs outside the trained domain
    if not checkpoint["x_min"] <= x <= checkpoint["x_max"]:
        raise ValueError("Position is outside the trained domain.")

    if not checkpoint["t_min"] <= time <= checkpoint["t_max"]:
        raise ValueError("Time is outside the trained domain.")

    # Normalize position and time
    x_norm = (
        (x - checkpoint["x_min"])
        / (checkpoint["x_max"] - checkpoint["x_min"])
    )

    t_norm = (
        (time - checkpoint["t_min"])
        / (checkpoint["t_max"] - checkpoint["t_min"])
    )

    inputs = torch.tensor(
        [[x_norm, t_norm]],
        dtype=torch.float32
    )

    # Predict without calculating gradients
    with torch.no_grad():
        T_norm = model(inputs).item()

    # Convert prediction to Celsius
    T_celsius = (
        T_norm * (checkpoint["T_max"] - checkpoint["T_min"])
        + checkpoint["T_min"]
    )

    return T_celsius


def predict_temperature_grid(positions, time):
    """Predict temperatures at multiple positions for one time."""

    model, checkpoint = load_model()

    positions = np.asarray(positions, dtype=float)

    # Normalize positions
    x_norm = (
        (positions - checkpoint["x_min"])
        / (checkpoint["x_max"] - checkpoint["x_min"])
    )

    # Normalize time
    t_norm = (
        (time - checkpoint["t_min"])
        / (checkpoint["t_max"] - checkpoint["t_min"])
    )

    # Create one normalized time value per position
    times = np.full_like(x_norm, t_norm)

    # Combine positions and times
    X = np.column_stack((x_norm, times))

    # Convert to PyTorch tensor
    X_tensor = torch.tensor(X, dtype=torch.float32)

    # Predict all temperatures together
    with torch.no_grad():
        T_norm = model(X_tensor).numpy().flatten()

    # Convert normalized predictions to Celsius
    T_celsius = (
        T_norm * (checkpoint["T_max"] - checkpoint["T_min"])
        + checkpoint["T_min"]
    )

    return T_celsius
