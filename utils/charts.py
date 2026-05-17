"""
charts.py  —  All Plotly chart builders used across Streamlit pages.
Updated to match actual K=2 segmentation: 🟢 Active / ⚠️ Inactive
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = ["#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#06b6d4"]

SEGMENT_COLORS = {
    "🟢 Active"   : "#10b981",   # emerald-500
    "⚠️ Inactive" : "#f59e0b",   # amber-500
    # legacy names just in case
    "🔴 Inactive" : "#f59e0b",
}

CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#374151"),
    margin=dict(t=55, b=15, l=10, r=10),
)


def _apply_layout(fig, title="", **kwargs):
    fig.update_layout(title=dict(text=title, font=dict(size=15, color="#1e3a5f", family="Inter")),
                      **CHART_LAYOUT, **kwargs)
    return fig


# ── Dashboard charts ──────────────────────────────────────────────────────────

def segment_pie(offers_df: pd.DataFrame) -> go.Figure:
    counts = offers_df["Segment"].value_counts().reset_index()
    counts.columns = ["Segment", "Count"]
    colors = [SEGMENT_COLORS.get(s, "#94a3b8") for s in counts["Segment"]]
    fig = px.pie(
        counts, names="Segment", values="Count",
        color_discrete_sequence=colors,
        hole=0.45,
    )
    fig.update_traces(
        textposition="inside", textinfo="percent+label",
        textfont=dict(size=13, family="Inter"),
        marker=dict(line=dict(color="white", width=2)),
    )
    fig.update_layout(showlegend=True, **CHART_LAYOUT,
                      title=dict(text="Customer Segment Distribution",
                                 font=dict(size=15, color="#1e3a5f")))
    return fig


def revenue_by_segment(offers_df: pd.DataFrame) -> go.Figure:
    summary = (
        offers_df.groupby("Segment")["Monetary"]
        .agg(Total="sum", Avg="mean", Count="count")
        .reset_index()
    )
    fig = px.bar(
        summary, x="Segment", y="Total",
        color="Segment", color_discrete_map=SEGMENT_COLORS,
        text=summary["Total"].apply(lambda v: f"£{v:,.0f}"),
        labels={"Total": "Revenue (£)", "Segment": ""},
    )
    fig.update_traces(textposition="outside", marker_line_width=0,
                      textfont=dict(size=12, family="Inter"))
    _apply_layout(fig, "Total Revenue by Segment (£)",
                  showlegend=False, yaxis_title="Revenue (£)")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
    return fig


def discount_bar(offers_df: pd.DataFrame) -> go.Figure:
    grp = offers_df.groupby(["Segment", "Discount_Pct"]).size().reset_index(name="Customers")
    fig = px.bar(
        grp, x="Segment", y="Customers", color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        text=grp["Discount_Pct"].apply(lambda d: f"{d}% off"),
        labels={"Customers": "# Customers"},
    )
    fig.update_traces(textposition="inside", textfont=dict(size=13, color="white"),
                      marker_line_width=0)
    _apply_layout(fig, "Discount Assigned by Segment", showlegend=False)
    return fig


def gmm_confidence_hist(offers_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for seg, grp in offers_df.groupby("Segment"):
        fig.add_trace(go.Histogram(
            x=grp["GMM_Confidence"], name=seg, nbinsx=30,
            marker_color=SEGMENT_COLORS.get(seg, "#94a3b8"),
            opacity=0.80,
        ))
    fig.add_vline(x=0.80, line_dash="dash", line_color="#ef4444", line_width=2,
                  annotation_text="Borderline threshold (0.80)",
                  annotation_font_color="#ef4444")
    fig.update_layout(barmode="overlay",
                      xaxis_title="GMM Max Probability", yaxis_title="# Customers",
                      **CHART_LAYOUT,
                      title=dict(text="GMM Assignment Confidence",
                                 font=dict(size=15, color="#1e3a5f")))
    return fig


def revenue_impact_bar(impact_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing gross vs net revenue per segment."""
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Gross Revenue", x=impact_df["Segment"],
                         y=impact_df["_gross_raw"],
                         marker_color="#2563eb", opacity=0.75))
    fig.add_trace(go.Bar(name="Net Revenue", x=impact_df["Segment"],
                         y=impact_df["_net_raw"],
                         marker_color="#10b981", opacity=0.9))
    fig.update_layout(barmode="group", **CHART_LAYOUT,
                      title=dict(text="Estimated Revenue Impact by Segment",
                                 font=dict(size=15, color="#1e3a5f")),
                      yaxis_title="Revenue (£)", showlegend=True)
    return fig


# ── Customer Insights charts ──────────────────────────────────────────────────

def rfm_scatter(rfm: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        rfm, x="Recency", y="Monetary",
        color="Segment", color_discrete_map=SEGMENT_COLORS,
        size="Frequency", size_max=22,
        hover_data=["CustomerID", "Frequency", "UniqueProducts"],
        labels={"Monetary": "Total Spend (£)", "Recency": "Recency (days)"},
        opacity=0.65,
    )
    _apply_layout(fig, "Recency vs Monetary  (bubble size = Frequency)")
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
    return fig


def rfm_box(rfm: pd.DataFrame, feature: str) -> go.Figure:
    fig = px.box(
        rfm, x="Segment", y=feature,
        color="Segment", color_discrete_map=SEGMENT_COLORS,
        points="outliers",
    )
    fig.update_traces(marker=dict(opacity=0.4, size=4))
    _apply_layout(fig, f"{feature} Distribution by Segment", showlegend=False)
    return fig


def radar_chart(profile: pd.DataFrame, segment_map: dict) -> go.Figure:
    norm = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)
    cats = list(norm.columns)
    fig  = go.Figure()
    for i, (cluster_id, row) in enumerate(norm.iterrows()):
        vals  = list(row.values) + [row.values[0]]
        label = segment_map.get(cluster_id, f"Cluster {cluster_id}")
        color = SEGMENT_COLORS.get(label, PALETTE[i % len(PALETTE)])
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=cats + [cats[0]],
            fill="toself", name=label,
            line_color=color, fillcolor=color,
            opacity=0.28,
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1],
                                   gridcolor="#e5e7eb", linecolor="#e5e7eb")),
        **CHART_LAYOUT,
        title=dict(text="Segment Radar — Normalised RFM Profile",
                   font=dict(size=15, color="#1e3a5f")),
    )
    return fig


def pca_scatter(pca_2d: np.ndarray, rfm: pd.DataFrame) -> go.Figure:
    tmp = rfm[["KMeans_Cluster", "Segment"]].copy()
    tmp["PC1"] = pca_2d[:, 0]
    tmp["PC2"] = pca_2d[:, 1]
    fig = px.scatter(
        tmp, x="PC1", y="PC2", color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        opacity=0.50,
        labels={"PC1": "Principal Component 1", "PC2": "Principal Component 2"},
    )
    fig.update_traces(marker=dict(size=5))
    _apply_layout(fig, "Customer Segments — PCA 2D Projection")
    return fig


# ── Model Analysis charts ─────────────────────────────────────────────────────

def silhouette_comparison(metrics: dict) -> go.Figure:
    models = list(metrics.keys())
    sils   = [metrics[m]["Silhouette"] for m in models]
    dbs    = [metrics[m]["Davies-Bouldin"] for m in models]
    chs    = [metrics[m]["Calinski-Harabasz"] for m in models]

    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=["Silhouette ↑ (higher=better)",
                                        "Davies-Bouldin ↓ (lower=better)",
                                        "Calinski-Harabasz ↑ (higher=better)"])
    colors = ["#2563eb", "#8b5cf6"]
    for i, (m, sil, db, ch) in enumerate(zip(models, sils, dbs, chs)):
        c = colors[i % len(colors)]
        fig.add_trace(go.Bar(x=[m], y=[sil], name=m, marker_color=c,
                             text=[f"{sil:.4f}"], textposition="outside"), row=1, col=1)
        fig.add_trace(go.Bar(x=[m], y=[db],  name=m, marker_color=c,
                             text=[f"{db:.4f}"], textposition="outside",
                             showlegend=False), row=1, col=2)
        fig.add_trace(go.Bar(x=[m], y=[ch],  name=m, marker_color=c,
                             text=[f"{ch:.1f}"], textposition="outside",
                             showlegend=False), row=1, col=3)

    fig.update_layout(**CHART_LAYOUT,
                      title=dict(text="KMeans vs GMM — Clustering Metrics",
                                 font=dict(size=15, color="#1e3a5f")),
                      showlegend=True)
    return fig


def elbow_chart(k_range, wcss, sil_scores, db_scores) -> go.Figure:
    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=["WCSS — Elbow", "Silhouette ↑", "Davies-Bouldin ↓"])
    ks = list(k_range)
    fig.add_trace(go.Scatter(x=ks, y=wcss, mode="lines+markers",
                             line=dict(color="#2563eb", width=2),
                             marker=dict(size=7)), row=1, col=1)
    fig.add_trace(go.Scatter(x=ks, y=sil_scores, mode="lines+markers",
                             line=dict(color="#10b981", width=2),
                             marker=dict(size=7)), row=1, col=2)
    fig.add_trace(go.Scatter(x=ks, y=db_scores, mode="lines+markers",
                             line=dict(color="#ef4444", width=2),
                             marker=dict(size=7)), row=1, col=3)
    # Mark best K=2
    best_sil = sil_scores.index(max(sil_scores))
    fig.add_vline(x=ks[best_sil], line_dash="dash", line_color="#f59e0b",
                  annotation_text=f"K={ks[best_sil]}", row=1, col=2)
    fig.update_layout(**CHART_LAYOUT, showlegend=False,
                      title=dict(text="KMeans — Finding Optimal K",
                                 font=dict(size=15, color="#1e3a5f")))
    return fig
