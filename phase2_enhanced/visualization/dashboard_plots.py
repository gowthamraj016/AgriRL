"""Plotly chart helpers for the interactive dashboard."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def comparison_chart(frame: pd.DataFrame, metric: str, title: str, ylabel: str) -> go.Figure:
    fig = px.bar(frame, x="algorithm", y=metric, color="algorithm", title=title)
    fig.update_layout(yaxis_title=ylabel, showlegend=False, template="plotly_white")
    return fig


def reward_boxplot(frame: pd.DataFrame) -> go.Figure:
    fig = px.box(frame, x="algorithm", y="episode_reward", color="algorithm",
                 points="all", title="Episode reward distribution")
    return fig.update_layout(template="plotly_white", showlegend=False, yaxis_title="Reward")


def action_distribution(frame: pd.DataFrame) -> go.Figure:
    counts = frame.groupby(["algorithm", "action_name"]).size().reset_index(name="steps")
    fig = px.bar(counts, x="algorithm", y="steps", color="action_name", barmode="stack",
                 title="Treatment action distribution")
    return fig.update_layout(template="plotly_white", yaxis_title="Transitions")


def robustness_chart(frame: pd.DataFrame, metric: str) -> go.Figure:
    fig = px.box(frame, x="scenario", y=metric, color="algorithm", points="all",
                 title=f"{metric.replace('_', ' ').title()} by scenario")
    return fig.update_layout(template="plotly_white", xaxis_tickangle=-30)
