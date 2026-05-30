"""
Graph: Comparing patient outcomes relative to rehab and AUD ED visits
Groups patients into 4 categories based on whether they had AUD ED returns
and/or rehab encounters, and whether the last AUD ED came after rehab.
"""
import pandas as pd
import plotly.graph_objects as go

j = pd.read_csv("data/patient_journey.csv")

has_rehab = j["days_to_first_recovery_visit"].notna()
has_ed    = j["days_first_to_last_aud_ed"].notna()
both      = has_rehab & has_ed

# 4 groups
g1 = j[both & (j["days_first_to_last_aud_ed"] > j["days_to_first_recovery_visit"])]
g2 = j[both & (j["days_first_to_last_aud_ed"] <= j["days_to_first_recovery_visit"])]
g3 = j[has_rehab & ~has_ed]
g4 = j[has_ed & ~has_rehab]

labels = [
    "Relapsed after rehab<br>(AUD ED after recovery visit)",
    "AUD ED before rehab<br>(then entered recovery)",
    "Reached rehab,<br>no AUD ED return",
    "AUD ED returns,<br>never reached rehab",
]
counts = [len(g1), len(g2), len(g3), len(g4)]
colors = ["#C0392B", "#E67E22", "#27AE60", "#7F8C8D"]
n_total = len(j)

fig = go.Figure()

fig.add_trace(go.Bar(
    x=labels,
    y=counts,
    marker_color=colors,
    text=[f"<b>{c}</b><br>({c/n_total*100:.1f}%)" for c in counts],
    textposition="outside",
    hovertemplate="<b>%{x}</b><br>%{y} patients<extra></extra>",
    width=0.55,
))

# Annotation explaining the comparison
fig.add_annotation(
    x=0.5, y=1.18,
    xref="paper", yref="paper",
    text=(
        f"<b>Total patients: {n_total:,}</b>   |   "
        f"Reached rehab: {has_rehab.sum()} ({has_rehab.sum()/n_total*100:.0f}%)   |   "
        f"Had AUD ED return: {has_ed.sum()} ({has_ed.sum()/n_total*100:.0f}%)"
    ),
    showarrow=False,
    font=dict(size=11, color="#555"),
    bgcolor="rgba(255,255,255,0.85)",
    bordercolor="#ccc", borderwidth=1, borderpad=6,
    xanchor="center",
)

# Highlight the key comparison — g1 vs g3 (relapsed vs stayed clean after rehab)
fig.add_shape(
    type="rect",
    x0=-0.4, x1=1.4, y0=0, y1=max(counts) * 1.15,
    fillcolor="rgba(192,57,43,0.04)",
    line=dict(color="rgba(192,57,43,0.25)", width=1, dash="dot"),
    layer="below",
)
fig.add_annotation(
    x=0.5, y=max(counts) * 1.1,
    text="Relapsed after or before rehab",
    showarrow=False,
    font=dict(size=10, color="#C0392B"),
)

fig.add_shape(
    type="rect",
    x0=1.6, x1=2.4, y0=0, y1=max(counts) * 1.15,
    fillcolor="rgba(39,174,96,0.06)",
    line=dict(color="rgba(39,174,96,0.3)", width=1, dash="dot"),
    layer="below",
)
fig.add_annotation(
    x=2, y=max(counts) * 1.1,
    text="Recovery success",
    showarrow=False,
    font=dict(size=10, color="#27AE60"),
)

fig.update_layout(
    title=dict(
        text=(
            "<b>AUD Patient Outcomes: Rehab vs. ED Returns</b><br>"
            "<sup>Did patients relapse (return to AUD ED) after their first recovery visit?</sup>"
        ),
        font=dict(size=18, color="#2c3e50"),
        x=0.5,
    ),
    yaxis=dict(
        title="Number of Patients",
        gridcolor="#eee", showgrid=True,
        range=[0, max(counts) * 1.25],
    ),
    xaxis=dict(gridcolor="#eee"),
    paper_bgcolor="#f8f9fa",
    plot_bgcolor="white",
    font=dict(family="Inter, Arial", size=13),
    height=520,
    margin=dict(l=60, r=30, t=140, b=80),
)

fig.write_html("viz_rehab_vs_ed.html", include_plotlyjs=True, full_html=True)
print("Saved viz_rehab_vs_ed.html")
print(f"\n  Group 1 — Relapsed after rehab         : {len(g1)}")
print(f"  Group 2 — AUD ED before rehab           : {len(g2)}")
print(f"  Group 3 — Reached rehab, no ED return   : {len(g3)}")
print(f"  Group 4 — AUD ED returns, never rehab   : {len(g4)}")
print(f"  Neither (no ED return, no rehab)        : {n_total - len(g1) - len(g2) - len(g3) - len(g4)}")
