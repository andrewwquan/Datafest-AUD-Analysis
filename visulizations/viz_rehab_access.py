"""
Visualization: Only 10% of AUD ED patients ever make it to rehab — separate bars.
"""
import plotly.graph_objects as go

total        = 1250
stayed_clean = 87
relapsed     = 38
kept_cycling = 248
no_return    = 877

groups = [
    ("Reached rehab<br>& stayed clean",        stayed_clean, "#27AE60"),
    ("Reached rehab<br>but relapsed",           relapsed,     "#E67E22"),
    ("Never reached rehab,<br>kept cycling ED", kept_cycling, "#C0392B"),
    ("Single ED visit,<br>no follow-up",        no_return,    "#D5D8DC"),
]

labels  = [g[0] for g in groups]
counts  = [g[1] for g in groups]
colors  = [g[2] for g in groups]
pcts    = [f"<b>{n}</b><br>({n/total*100:.0f}%)" for n in counts]

fig = go.Figure()

fig.add_trace(go.Bar(
    x=labels,
    y=counts,
    marker_color=colors,
    text=pcts,
    textposition="outside",
    hovertemplate="<b>%{x}</b><br>%{y} patients (%{customdata:.1f}%)<extra></extra>",
    customdata=[n / total * 100 for n in counts],
    width=0.55,
))


fig.update_layout(
    title=dict(
        text=(
            "<b>What Happened to AUD ED Patients After Their First Visit?</b><br>"
            "<sup>Only 1 in 10 patients ever reaches a rehab or recovery encounter (n=1,250)</sup>"
        ),
        font=dict(size=18, color="#2c3e50"),
        x=0.5,
    ),
    yaxis=dict(
        title="Number of Patients",
        gridcolor="#eee", showgrid=True,
        range=[0, max(counts) * 1.3],
    ),
    xaxis=dict(tickfont=dict(size=12)),
    paper_bgcolor="#f8f9fa",
    plot_bgcolor="white",
    font=dict(family="Inter, Arial", size=13),
    height=500,
    margin=dict(l=60, r=40, t=120, b=80),
    showlegend=False,
)

fig.write_html("viz_rehab_access.html", include_plotlyjs=True, full_html=True)
print("Saved viz_rehab_access.html")
