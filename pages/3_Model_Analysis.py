"""
pages/3_Model_Analysis.py
--------------------------
Model metrics: clustering evaluation, AutoEncoder architecture, recommendation quality.
Updated to reflect actual K=2 segmentation and correct pipeline from notebook.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.data_loader import load_offers, load_segments, data_ready
from utils.charts import silhouette_comparison, elbow_chart

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Model Analysis · RetailAI", page_icon="🧠", layout="wide")

css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("🧠 Model Analysis")
st.markdown(
    "Deep dive into clustering evaluation, AutoEncoder architecture decisions, "
    "and recommendation system quality metrics."
)

if not data_ready():
    st.error("Processed data not found. Run the notebook first.")
    st.stop()

offers_df   = load_offers()
segments_df = load_segments()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📐 Clustering", "🔮 AutoEncoder", "🎯 Recommendations"])


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1: Clustering
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("### 📐 Clustering Evaluation")

    st.markdown(
        """
        We use **three complementary metrics** to evaluate cluster quality:

        | Metric | Direction | What it measures |
        |---|---|---|
        | **Silhouette Score** | ↑ higher is better | How similar a point is to its own cluster vs. nearest other cluster. Range: −1 to 1. |
        | **Davies-Bouldin** | ↓ lower is better | Average ratio of within-cluster scatter to between-cluster distance. |
        | **Calinski-Harabasz** | ↑ higher is better | Ratio of between-cluster to within-cluster dispersion (variance ratio). |

        **Why K=2?** The notebook's elbow + silhouette analysis shows K=2 gives the best
        trade-off between cluster separation and business interpretability (Active vs Inactive).
        """
    )

    CLUSTER_FEATURES = [
        "Recency", "log_Frequency", "log_Monetary",
        "log_AvgOrderValue", "log_UniqueProducts",
    ]
    has_features = all(c in segments_df.columns for c in CLUSTER_FEATURES)

    if has_features and "KMeans_Cluster" in segments_df.columns and "GMM_Cluster" in segments_df.columns:
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import (
            silhouette_score, davies_bouldin_score, calinski_harabasz_score
        )

        X      = segments_df[CLUSTER_FEATURES].fillna(0).values
        X_sc   = StandardScaler().fit_transform(X)
        km_lab = segments_df["KMeans_Cluster"].values
        gm_lab = segments_df["GMM_Cluster"].values

        km_sil = silhouette_score(X_sc, km_lab)
        km_db  = davies_bouldin_score(X_sc, km_lab)
        km_ch  = calinski_harabasz_score(X_sc, km_lab)
        gm_sil = silhouette_score(X_sc, gm_lab)
        gm_db  = davies_bouldin_score(X_sc, gm_lab)
        gm_ch  = calinski_harabasz_score(X_sc, gm_lab)

        # KPI row
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("KMeans Silhouette",      f"{km_sil:.4f}",
                   f"vs GMM {gm_sil:.4f}",
                   help="Closer to 1 = better separation")
        mc2.metric("KMeans Davies-Bouldin",  f"{km_db:.4f}",
                   f"vs GMM {gm_db:.4f}", delta_color="inverse",
                   help="Lower = more compact, well-separated clusters")
        mc3.metric("KMeans Calinski-Harabasz", f"{km_ch:.1f}",
                   f"vs GMM {gm_ch:.1f}",
                   help="Higher = denser clusters, better separation")
        agreement = (segments_df["KMeans_Cluster"] == segments_df["GMM_Cluster_aligned"]).mean() \
                    if "GMM_Cluster_aligned" in segments_df.columns \
                    else (segments_df["KMeans_Cluster"] == segments_df["GMM_Cluster"]).mean()
        mc4.metric("KMeans ↔ GMM Agreement", f"{agreement:.2%}",
                   help="% of customers assigned to the same cluster by both models")

        st.markdown("---")

        metrics = {
            "KMeans": {"Silhouette": km_sil, "Davies-Bouldin": km_db, "Calinski-Harabasz": km_ch},
            "GMM":    {"Silhouette": gm_sil, "Davies-Bouldin": gm_db, "Calinski-Harabasz": gm_ch},
        }
        st.plotly_chart(silhouette_comparison(metrics), use_container_width=True)

        # Metrics table
        rows = []
        for model, vals in metrics.items():
            rows.append({"Model": model, **{k: round(v, 4) for k, v in vals.items()}})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Cluster profile table
        st.markdown("---")
        st.markdown("#### 📊 Cluster Mean Profiles")
        PROFILE_COLS = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "UniqueProducts"]
        if all(c in segments_df.columns for c in PROFILE_COLS):
            profile = segments_df.groupby("Segment")[PROFILE_COLS].mean().round(2)
            st.dataframe(profile, use_container_width=True)
            st.caption(
                "Key insight: 🟢 Active customers have **lower Recency** (more recent) and "
                "**higher Frequency/Monetary**. ⚠️ Inactive customers have **higher Recency** "
                "(more days since last purchase) and lower overall engagement."
            )

        # Borderline info
        if "prob_Inactive" in segments_df.columns:
            borderline_n = ((segments_df["prob_Inactive"] > 0.2) & (segments_df["prob_Inactive"] < 0.8)).sum()
            st.info(
                f"**GMM borderline customers** (0.2 < P(Inactive) < 0.8): **{borderline_n:,}** — "
                f"these are customers the GMM is uncertain about. In a production system, "
                f"they could receive a blended offer strategy."
            )
    else:
        st.warning(
            "Cluster columns or log-transformed features not found in segments CSV. "
            "Make sure you export the full `rfm` DataFrame from the notebook, including "
            "log_Frequency, log_Monetary, log_AvgOrderValue, log_UniqueProducts."
        )

    # Elbow analysis note
    st.markdown("---")
    st.markdown("### 🔍 K-Selection Rationale")
    st.markdown(
        """
        The notebook runs KMeans for K=2 to K=10 and computes all three metrics.
        K=2 was selected because:
        - **Silhouette** peaks at K=2 (clearest cluster separation)
        - **Davies-Bouldin** is minimised at K=2
        - **Business interpretability**: 2 segments map directly to actionable strategies
          (re-engagement for Inactive, loyalty rewards for Active)

        DBSCAN and SOM were deliberately excluded — DBSCAN is not suited for RFM in 4D
        without careful epsilon tuning, and SOM requires grid-size heuristics that
        aren't reliable for this dataset size.
        """
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2: AutoEncoder
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("### 🔮 AutoEncoder Architecture")

    # Architecture diagram as a visual card
    st.markdown(
        """
        <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:14px;
                    padding:22px 28px;font-family:monospace;font-size:0.88rem;color:#1e293b;
                    line-height:1.9;">
          <b style="font-size:1rem;color:#1d4ed8;">AutoEncoder Architecture</b><br><br>
          Input  →  purchase vector  (<i>n_products ≈ 1,200 dims, log1p-scaled to [0,1]</i>)<br>
          &nbsp;&nbsp;&nbsp;↓  Dense(256) + BatchNorm + Dropout(0.3)<br>
          &nbsp;&nbsp;&nbsp;↓  Dense(128) + BatchNorm + Dropout(0.2)<br>
          &nbsp;&nbsp;&nbsp;↓  Dense(64)  &nbsp; ← <b>Bottleneck</b> (L2 regularised)<br>
          &nbsp;&nbsp;&nbsp;↓  Dense(128) + BatchNorm<br>
          &nbsp;&nbsp;&nbsp;↓  Dense(256) + BatchNorm<br>
          Output →  reconstructed purchase vector  (<i>sigmoid activation → [0,1]</i>)
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")

    # Design choices
    dc1, dc2 = st.columns(2)
    with dc1:
        st.markdown("#### ⚙️ Key Design Choices")
        st.markdown(
            """
            | Choice | Why |
            |---|---|
            | `log1p(quantity)` input | Dampens bulk-purchase dominance (1 unit ≈ 5 units in signal strength) |
            | MinMaxScaler → [0,1] | Aligns with sigmoid output range |
            | L2 regularisation on bottleneck | Prevents overfitting on 4K customers |
            | BatchNorm after each Dense | Stabilises training, faster convergence |
            | Dropout(0.3) / Dropout(0.2) | Regularisation — forces robust representations |
            | Mask purchased items | Ensures 100% novelty in all recommendations |
            | EarlyStopping (patience=10) | Stops before overfitting |
            | ReduceLROnPlateau (patience=5) | Adapts LR when val_loss plateaus |
            """
        )

    with dc2:
        st.markdown("#### 📊 Model Metrics")
        ae_model_path = os.path.join("models", "autoencoder.keras")
        model_exists  = os.path.exists(ae_model_path)

        a1, a2, a3 = st.columns(3)
        a1.metric("Bottleneck Dim",  "64")
        a2.metric("Loss Function",   "MSE")
        a3.metric("Output Activation", "Sigmoid")

        a4, a5, a6 = st.columns(3)
        a4.metric("Novelty",         "100%",  help="All recommended items are ones the customer hasn't bought")
        a5.metric("EarlyStopping",   "p=10",  help="Stops training if val_loss doesn't improve for 10 epochs")
        a6.metric("ReduceLR",        "p=5",   help="Halves LR if val_loss stagnates for 5 epochs")

        if model_exists:
            st.success("✅ Saved model found at `models/autoencoder.keras`")
        else:
            st.warning(
                "Model file not found. After training, save with:\n"
                "```python\nautoencoder.save('models/autoencoder.keras')\n```"
            )

    st.markdown("---")
    st.markdown("#### 📈 Evaluation Metrics Explained")
    st.markdown(
        """
        | Metric | What it measures | Good value |
        |---|---|---|
        | **Reconstruction MSE** | How well the AE reconstructs known purchase patterns on training data | As low as possible |
        | **Val Loss (MSE)** | Same, on held-out 10% of customers | Close to Train Loss (no overfit) |
        | **User Coverage** | % of customers with ≥1 novel recommendation | 100% (masked approach guarantees this) |
        | **Catalog Coverage** | % of products recommended at least once across all customers | Higher = more diverse recommendations |
        | **Novelty** | % of recommendations for items not already purchased | **100%** by design (masking) |

        The reconstruction score per product is the raw AutoEncoder output value after masking
        purchased items. Higher score = stronger predicted affinity for that product.
        """
    )

    # Sparsity note
    st.info(
        "**Why AutoEncoder for this problem?** The customer × product matrix has **98.3% sparsity** "
        "(most customers bought only a tiny fraction of the 1,200+ products). "
        "Standard collaborative filtering (SVD, NMF) can handle this but requires explicit ratings. "
        "The AutoEncoder learns a compressed representation of *implicit* purchase behaviour "
        "(quantity-based interaction), making it robust to the extreme sparsity."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3: Recommendations
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("### 🎯 Recommendation System Quality")

    rec_col  = "All_Recommendations"
    has_recs = rec_col in offers_df.columns

    if has_recs:
        covered   = offers_df[rec_col].apply(lambda x: len(x) > 0 if isinstance(x, list) else False).sum()
        user_cov  = covered / len(offers_df)
        avg_recs  = offers_df[rec_col].apply(lambda x: len(x) if isinstance(x, list) else 0).mean()
        min_recs  = offers_df[rec_col].apply(lambda x: len(x) if isinstance(x, list) else 0).min()

        # All recs across all customers
        all_recs = []
        for recs in offers_df[rec_col]:
            if isinstance(recs, list):
                all_recs.extend(recs)
        catalog_cov = len(set(all_recs))

        rc1, rc2, rc3, rc4, rc5 = st.columns(5)
        rc1.metric("User Coverage",       f"{user_cov:.1%}",
                   help="% of customers with ≥1 recommendation")
        rc2.metric("Avg Recs / Customer", f"{avg_recs:.2f}")
        rc3.metric("Min Recs / Customer", f"{min_recs}")
        rc4.metric("Novelty",             "100%",
                   help="All recs are for items the customer hasn't purchased")
        rc5.metric("Unique Products Rec'd", f"{catalog_cov:,}",
                   help="Distinct products recommended at least once")

        st.markdown("---")

        # Rec score histogram + top products side by side
        chart_c1, chart_c2 = st.columns(2)

        with chart_c1:
            if "Rec_Score" in offers_df.columns:
                fig = px.histogram(
                    offers_df[offers_df["Rec_Score"] > 0],
                    x="Rec_Score", nbins=40,
                    color_discrete_sequence=["#2563eb"],
                    labels={"Rec_Score": "AutoEncoder Score"},
                    opacity=0.82,
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    title=dict(text="Top Recommendation Score Distribution",
                               font=dict(size=15, color="#1e3a5f")),
                    xaxis_title="AutoEncoder Reconstruction Score",
                    yaxis_title="# Customers",
                    margin=dict(t=55, b=15),
                )
                fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
                st.plotly_chart(fig, use_container_width=True)
                st.caption(
                    "The score is the AutoEncoder's reconstruction value for a product the customer "
                    "hasn't purchased. Most scores cluster near 0.05–0.08 — this is expected with "
                    "98.3% matrix sparsity; even small positive scores indicate learned affinity."
                )

        with chart_c2:
            if all_recs:
                top_prods = pd.Series(all_recs).value_counts().head(15).reset_index()
                top_prods.columns = ["Product", "Times Recommended"]
                fig2 = px.bar(
                    top_prods, x="Times Recommended", y="Product",
                    orientation="h",
                    color="Times Recommended",
                    color_continuous_scale=["#bfdbfe", "#2563eb"],
                    text="Times Recommended",
                )
                fig2.update_traces(textposition="outside", marker_line_width=0)
                fig2.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    title=dict(text="Top 15 Most Recommended Products",
                               font=dict(size=15, color="#1e3a5f")),
                    yaxis=dict(autorange="reversed"),
                    margin=dict(t=55, b=15),
                    showlegend=False,
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig2, use_container_width=True)
                st.caption(
                    "High-frequency recommendations reflect popular products with broad "
                    "purchase signal across many customers. These anchor the recommendation "
                    "lists for customers with sparse purchase histories."
                )

        # ── Rec score by segment ───────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### 🏷️ Recommendation Scores by Segment")

        if "Rec_Score" in offers_df.columns:
            fig3 = px.box(
                offers_df[offers_df["Rec_Score"] > 0],
                x="Segment", y="Rec_Score",
                color="Segment",
                color_discrete_map={"🟢 Active": "#10b981", "⚠️ Inactive": "#f59e0b"},
                points="outliers",
                labels={"Rec_Score": "AutoEncoder Score"},
            )
            fig3.update_traces(marker=dict(opacity=0.35, size=4))
            fig3.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                title=dict(text="Rec Score Distribution by Segment",
                           font=dict(size=15, color="#1e3a5f")),
                showlegend=False,
                margin=dict(t=55, b=15),
            )
            st.plotly_chart(fig3, use_container_width=True)

        # ── Offer type breakdown ───────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### 📨 Offer Strategy Summary")

        # Build offer summary from actual data
        offer_summary = offers_df.groupby("Segment").agg(
            Customers=("CustomerID", "count"),
            Avg_Discount=("Discount_Pct", "mean"),
            Avg_Rec_Score=("Rec_Score", "mean"),
            Avg_GMM_Conf=("GMM_Confidence", "mean"),
        ).reset_index().round(4)

        offer_summary["Strategy"] = offer_summary["Segment"].map({
            "🟢 Active"   : "Loyalty reward — keep engaged, upsell",
            "⚠️ Inactive" : "Win-back campaign — re-engage with higher discount",
        })

        st.dataframe(offer_summary, use_container_width=True, hide_index=True)

        st.info(
            "**Discount logic from notebook:** Active customers receive **10% off** "
            "(reward loyalty without eroding margin). Inactive customers receive **20% off** "
            "(higher incentive needed for win-back). The personalised message + product "
            "recommendation is generated per customer from the AutoEncoder output."
        )

    else:
        st.warning("All_Recommendations column not found in offers CSV.")
