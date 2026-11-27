"""Reusable dashboard visuals for real AgGym state."""

from typing import Any

import numpy as np
import plotly.graph_objects as go


def field_figure(state: dict[str, float]) -> go.Figure:
    pest = float(state["pest_damage"]) / 100.0
    health = float(state["crop_health"]) / 100.0
    pattern = np.indices((12, 12)).sum(axis=0) % 4
    field = np.clip(health - pest * (0.18 + pattern * 0.06), 0.0, 1.0)
    fig = go.Figure(go.Heatmap(
        z=field, colorscale=[[0, "#a85d45"], [0.45, "#d5c66f"], [1, "#3b8c55"]],
        zmin=0, zmax=1, colorbar={"title": "Crop vigor"},
        hovertemplate="Field cell: %{z:.0%} vigor<extra></extra>",
    ))
    fig.update_layout(title="Illustrative field condition from current simulated state",
                      height=340, margin={"l": 8, "r": 8, "t": 48, "b": 8},
                      xaxis_visible=False, yaxis_visible=False)
    return fig


def state_cards(state: dict[str, float]) -> dict[str, str]:
    return {
        "Pest damage": f"{state['pest_damage']:.1f}%",
        "Crop health": f"{state['crop_health']:.1f}%",
        "Crop stress": f"{state['crop_stress']:.1f}%",
        "Temperature": f"{state['temperature']:.1f} °C",
        "Humidity": f"{state['humidity']:.1f}%",
        "Soil moisture": f"{state['soil_moisture']:.1f}%",
        "NDVI": f"{state['ndvi']:.2f}",
        "Growth stage": f"{state['crop_growth_stage']:.0f} / 4",
        "Pest hotspot": "Present" if state["pest_hotspots"] else "Absent",
    }
