"""
Histogram: Days from First AUD ED Visit to First Rehab/Recovery Encounter
"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go

journey = pd.read_csv("data/patient_journey.csv")

days = journey["days_to_first_recovery_visit"].dropna()
n_total   = len(journey)
n_reached = len(days)
n_never   = n_total - n_reached
median_d  = days.median()
mean_d    = days.mean()

# Bin edges: 0-30, 30-60, ..., up to max
bin_size = 30
max_day  = int(days.max()) + bin_size
bins     = list(range(0, max_day + bin_size, bin_size))

counts, edges = np.histogram(days, bins=bins)
bin_labels = [f"{edges[i]:.0f}–{edges[i+1]:.0f}d" for i in range(len(edges) - 1)]
bin_midpoints = [(edges[i] + edges[i+1]) / 2 for i in range(len(edges) - 1)]

# Color: highlight the 0-90 day window
bar_colors = [
    "#27AE60" if edges[i+1] <= 90 else
    "#E67E22" if edges[i+1] <= 180 else
    "#C0392B"
    for i in range(len(edges) - 1)
]

fig = go.Figure()

fig.add_trace(go.Bar(
    x=bin_midpoints,
    y=counts,
    width=[bin_size * 0.85] * len(counts),
    marker_color=bar_colors,
    customdata=[[bin_labels[i], int(counts[i])] for i in range(len(counts))],
    hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} patients<extra></extra>",
    showlegend=False,
))

# Median line
fig.add_vline(
    x=median_d,
    line_dash="dash", line_color="#2c3e50", line_width=2,
)
fig.add_annotation(
    x=median_d, y=counts.max() * 1.05,
    text=f"<b>Median: {median_d:.0f} days</b>",
    showarrow=False,
    font=dict(size=16, color="#2c3e50"),
    bgcolor="rgba(255,255,255,0.85)",
    bordercolor="#2c3e50", borderwidth=1, borderpad=4,
    xanchor="left",
)

# 90-day reference line
fig.add_vline(x=90, line_dash="dot", line_color="#27AE60", line_width=1.5)
fig.add_annotation(
    x=90, y=counts.max() * 0.75,
    text="90d window",
    showarrow=False,
    font=dict(size=14, color="#27AE60"),
    xanchor="left",
)

# Summary annotation
within_90  = int((days <= 90).sum())
within_180 = int((days <= 180).sum())

fig.add_annotation(
    x=0.98, y=0.97,
    xref="paper", yref="paper",
    align="right",
    text=(
        f"<b>n = {n_reached}</b> patients reached rehab<br>"
        f"<b>{n_never}</b> patients never reached rehab<br>"
        f"Within 90 days: <b>{within_90}</b> ({within_90/n_reached*100:.0f}%)<br>"
        f"Within 180 days: <b>{within_180}</b> ({within_180/n_reached*100:.0f}%)"
    ),
    showarrow=False,
    font=dict(size=15, color="#2c3e50"),
    bgcolor="rgba(255,255,255,0.9)",
    bordercolor="#ccc", borderwidth=1, borderpad=8,
    xanchor="right", yanchor="top",
)

# Legend for colors
for color, label in [("#27AE60", "≤ 90 days"), ("#E67E22", "91–180 days"), ("#C0392B", "> 180 days")]:
    fig.add_trace(go.Bar(
        x=[None], y=[None],
        marker_color=color,
        name=label,
        showlegend=True,
    ))

fig.update_layout(
    title=dict(
        text="<b>Days from First AUD ED Visit to First Rehab/Recovery Encounter</b><br>"
             "<sup>Among patients who eventually reached a recovery or recovery-adjacent visit</sup>",
        font=dict(size=22, color="#2c3e50"),
        x=0.5,
    ),
    xaxis=dict(
        title="Days After First AUD ED Visit",
        title_font=dict(size=17),
        tickfont=dict(size=15),
        tickvals=list(range(0, max_day + bin_size, bin_size * 2)),
        gridcolor="#eee", showgrid=True,
    ),
    yaxis=dict(
        title="Number of Patients",
        title_font=dict(size=17),
        tickfont=dict(size=15),
        gridcolor="#eee", showgrid=True,
    ),
    paper_bgcolor="#f8f9fa",
    plot_bgcolor="white",
    font=dict(family="Inter, Arial", size=16),
    width=700,
    height=550,
    bargap=0.05,
    legend=dict(
        orientation="h",
        yanchor="bottom", y=-0.32,
        xanchor="center", x=0.5,
    ),
    margin=dict(l=60, r=30, t=110, b=150),
)

fig.write_html("viz_rehab_histogram.html", include_plotlyjs=True, full_html=True)
print("Saved viz_rehab_histogram.html")
print(f"  n reached rehab : {n_reached}")
print(f"  n never reached : {n_never}")
print(f"  Median days     : {median_d:.0f}")
print(f"  Mean days       : {mean_d:.0f}")
print(f"  Within 90 days  : {within_90} ({within_90/n_reached*100:.0f}%)")
print(f"  Within 180 days : {within_180} ({within_180/n_reached*100:.0f}%)")
