"""
pages/2_Customer_Insights.py
-----------------------------
Per-customer deep dive: RFM profile, segment details, offer message, recommendations.
Updated for K=2 segments: 🟢 Active / ⚠️ Inactive
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.data_loader import load_offers, load_segments, data_ready
from utils.charts import rfm_scatter, rfm_box, radar_chart, pca_scatter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Customer Insights · RetailAI", page_icon="👤", layout="wide")

css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("👤 Customer Insights")
st.markdown("Explore individual customer profiles, segment characteristics, and personalised offers.")

if not data_ready():
    st.error("Processed data not found. Run the notebook first.")
    st.stop()

offers_df   = load_offers()
segments_df = load_segments()

# ── Merge segment info ────────────────────────────────────────────────────────
rfm = segments_df.copy()
seg_map_lookup = (
    offers_df[["CustomerID", "Segment"]]
    .drop_duplicates()
    .set_index("CustomerID")["Segment"]
    .to_dict()
)
rfm["Segment"] = rfm["CustomerID"].map(seg_map_lookup)

# Also bring AvgOrderValue into offers_df for display
if "AvgOrderValue" not in offers_df.columns and "AvgOrderValue" in segments_df.columns:
    offers_df = offers_df.merge(
        segments_df[["CustomerID", "AvgOrderValue", "UniqueProducts"]],
        on="CustomerID", how="left"
    )

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Customer Lookup", "📊 Segment Explorer", "🗺️ Segment Map"])


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1: Customer Lookup
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("### 🔍 Look Up a Customer")
    st.markdown(
        "Select a customer to see their full RFM profile, segment assignment, "
        "GMM confidence, personalised offer message, and top-5 recommendations."
    )

    col_seg, col_id = st.columns([1, 2])
    with col_seg:
        seg_options = ["All"] + sorted(offers_df["Segment"].unique().tolist())
        seg_choice  = st.selectbox("Filter by segment", seg_options)
    with col_id:
        if seg_choice != "All":
            id_options = offers_df[offers_df["Segment"] == seg_choice]["CustomerID"].tolist()
        else:
            id_options = offers_df["CustomerID"].tolist()
        cust_id = st.selectbox("Select Customer ID", id_options)

    if cust_id:
        row     = offers_df[offers_df["CustomerID"] == cust_id].iloc[0]
        seg     = row["Segment"]
        is_active = "Active" in seg

        # ── Segment badge ──────────────────────────────────────────────────────
        badge_cls = "badge-active" if is_active else "badge-inactive"
        st.markdown(
            f'<span class="{badge_cls}">{seg}</span>',
            unsafe_allow_html=True,
        )
        st.markdown("")

        # ── RFM metrics ────────────────────────────────────────────────────────
        st.markdown("#### 📐 Customer RFM Profile")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Recency",        f"{int(row['Recency'])} days",
                  help="Days since last purchase. Lower = more recent.")
        m2.metric("Frequency",      f"{int(row['Frequency'])} orders",
                  help="Number of unique invoices.")
        m3.metric("Monetary",       f"£{row['Monetary']:,.2f}",
                  help="Total spend across all orders.")
        avg_ov = row.get("AvgOrderValue", row["Monetary"] / max(row["Frequency"], 1))
        m4.metric("Avg Order Value", f"£{avg_ov:,.2f}",
                  help="Monetary / Frequency.")
        uniq = row.get("UniqueProducts", "—")
        m5.metric("Unique Products", f"{int(uniq) if uniq != '—' else '—'}",
                  help="Number of distinct StockCodes purchased.")
        m6.metric("GMM Confidence", f"{row['GMM_Confidence']:.2%}",
                  help="How confidently GMM assigned this customer to their segment.")

        # ── Offer details + message ────────────────────────────────────────────
        st.markdown("---")
        oc1, oc2 = st.columns([1, 1.8])

        with oc1:
            st.markdown("#### 🎁 Personalised Offer")

            # Discount chip
            disc_color = "#dcfce7" if is_active else "#fef3c7"
            disc_text_color = "#166534" if is_active else "#92400e"
            st.markdown(
                f"""
                <div style="background:{disc_color};border-radius:10px;padding:14px 18px;margin-bottom:12px;">
                  <div style="font-size:0.75rem;font-weight:700;color:{disc_text_color};
                              text-transform:uppercase;letter-spacing:0.06em;">Discount</div>
                  <div style="font-size:2rem;font-weight:800;color:{disc_text_color};">
                    {int(row['Discount_Pct'])}% off
                  </div>
                  <div style="font-size:0.8rem;color:{disc_text_color};margin-top:4px;">
                    {row['Segment_Source']}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**🏆 Top Recommendations**")
            recs = row.get("All_Recommendations", [])
            if isinstance(recs, list) and recs:
                for i, rec in enumerate(recs[:5], 1):
                    medal = ["🥇","🥈","🥉","4️⃣","5️⃣"][i-1]
                    st.markdown(
                        f'<div class="rec-item">'
                        f'<span style="font-weight:700;font-size:1rem">{medal}</span>'
                        f'<span>{rec}</span></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No recommendations available for this customer.")

        with oc2:
            st.markdown("#### 📩 Personalised Message")
            st.markdown(
                f'<div class="offer-card">{row["Message"]}</div>',
                unsafe_allow_html=True,
            )

            # AutoEncoder score
            if "Rec_Score" in row and row["Rec_Score"] > 0:
                st.markdown(
                    f"""
                    <div style="margin-top:14px;padding:12px 16px;background:#f8fafc;
                                border:1px solid #e2e8f0;border-radius:10px;font-size:0.87rem;color:#374151;">
                      <b>AutoEncoder Score</b> (top recommendation): <code>{row['Rec_Score']:.5f}</code><br>
                      <span style="color:#6b7280;font-size:0.82rem;">
                        Reconstruction score — higher means stronger predicted affinity for this product.
                      </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # ── Segment comparison ─────────────────────────────────────────────────
        st.markdown("---")
        st.markdown(f"#### 📊 How does this customer compare within **{seg}**?")
        seg_peers = offers_df[offers_df["Segment"] == seg]

        comp_cols = st.columns(3)
        for col, metric, label, fmt in [
            (comp_cols[0], "Recency",   "Recency percentile", "{:.0f} days"),
            (comp_cols[1], "Frequency", "Frequency percentile", "{:.0f} orders"),
            (comp_cols[2], "Monetary",  "Spend percentile",    "£{:,.0f}"),
        ]:
            val = row[metric]
            pct = (seg_peers[metric] <= val).mean()
            col.metric(
                f"{label}",
                fmt.format(val),
                f"Top {100-int(pct*100)}% in segment" if metric != "Recency"
                else f"{'More recent' if pct < 0.5 else 'Less recent'} than {int((1-pct)*100)}% of peers",
            )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2: Segment Explorer
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("### 📊 Segment Deep Dive")

    seg_col, feat_col = st.columns([1, 2])
    with seg_col:
        seg_exp = st.selectbox(
            "Select Segment",
            offers_df["Segment"].unique().tolist(),
            key="seg_exp",
        )

    seg_data = offers_df[offers_df["Segment"] == seg_exp]
    seg_rfm  = rfm[rfm["Segment"] == seg_exp]

    # ── Segment KPIs ──────────────────────────────────────────────────────────
    sm1, sm2, sm3, sm4, sm5 = st.columns(5)
    sm1.metric("Customers",      f"{len(seg_data):,}")
    sm2.metric("Avg Recency",    f"{seg_rfm['Recency'].mean():.0f} days")
    sm3.metric("Avg Frequency",  f"{seg_rfm['Frequency'].mean():.1f} orders")
    sm4.metric("Avg Spend",      f"£{seg_rfm['Monetary'].mean():,.0f}")
    if "AvgOrderValue" in seg_rfm.columns:
        sm5.metric("Avg Order Value", f"£{seg_rfm['AvgOrderValue'].mean():,.0f}")

    # Segment narrative
    is_active_seg = "Active" in seg_exp
    narrative = (
        "🟢 **Active customers** — purchased recently. They are the most engaged group. "
        "Strategy: reward loyalty, upsell premium products, offer a modest 10% discount to "
        "reinforce positive behaviour and increase basket size."
        if is_active_seg else
        "⚠️ **Inactive customers** — have not purchased recently. High churn risk. "
        "Strategy: win-back campaign with a higher 20% discount, emphasise the "
        "personalised recommendation to re-spark interest."
    )
    st.info(narrative)
    st.markdown("---")

    # ── Charts ────────────────────────────────────────────────────────────────
    bc1, bc2 = st.columns(2)
    with bc1:
        with feat_col:
            feature = st.selectbox(
                "Box plot feature",
                ["Recency", "Frequency", "Monetary", "AvgOrderValue", "UniqueProducts"],
                key="feat_box",
            )
        st.plotly_chart(rfm_box(rfm, feature), use_container_width=True)
    with bc2:
        st.plotly_chart(rfm_scatter(rfm), use_container_width=True)

    # ── Sample table ──────────────────────────────────────────────────────────
    st.markdown(f"#### 📋 Sample customers in **{seg_exp}**")
    sample_cols = [
        "CustomerID", "Recency", "Frequency", "Monetary",
        "Discount_Pct", "Recommended_Product", "Rec_Score", "GMM_Confidence",
    ]
    st.dataframe(
        seg_data[sample_cols].sort_values("Monetary", ascending=False).head(25)
                             .reset_index(drop=True),
        use_container_width=True, hide_index=True,
    )

    # ── Distribution stats ────────────────────────────────────────────────────
    st.markdown("#### 📈 Segment Statistics")
    stat_cols = ["Recency", "Frequency", "Monetary"]
    if "AvgOrderValue" in seg_rfm.columns:
        stat_cols.append("AvgOrderValue")
    st.dataframe(
        seg_rfm[stat_cols].describe().round(2),
        use_container_width=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3: Segment Map
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("### 🗺️ Segment Visualisation")
    st.markdown(
        "PCA reduces the 5-dimensional scaled RFM feature space to 2 dimensions for visualisation. "
        "Separation between segments here reflects real cluster quality — the more distinct the blobs, "
        "the higher the Silhouette score."
    )

    CLUSTER_FEATURES = [
        "Recency", "log_Frequency", "log_Monetary",
        "log_AvgOrderValue", "log_UniqueProducts",
    ]

    has_log = all(c in rfm.columns for c in CLUSTER_FEATURES)

    if has_log:
        X      = rfm[CLUSTER_FEATURES].fillna(0).values
        X_sc   = StandardScaler().fit_transform(X)
        pca_2d = PCA(n_components=2).fit_transform(X_sc)

        # explained variance
        pca_obj = PCA(n_components=2).fit(X_sc)
        var_explained = pca_obj.explained_variance_ratio_

        sc1, sc2 = st.columns(2)
        with sc1:
            st.plotly_chart(pca_scatter(pca_2d, rfm), use_container_width=True)
            st.caption(
                f"PC1 explains {var_explained[0]:.1%} of variance · "
                f"PC2 explains {var_explained[1]:.1%} · "
                f"Total: {sum(var_explained):.1%}"
            )

        with sc2:
            PROFILE_COLS = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "UniqueProducts"]
            missing = [c for c in PROFILE_COLS if c not in rfm.columns]
            if not missing:
                profile  = rfm.groupby("KMeans_Cluster")[PROFILE_COLS].mean()
                seg_map  = rfm.groupby("KMeans_Cluster")["Segment"].first().to_dict()
                st.plotly_chart(radar_chart(profile, seg_map), use_container_width=True)
                st.caption(
                    "Radar chart: each axis is normalised 0→1. "
                    "🟢 Active clusters toward high Frequency, Monetary, UniqueProducts. "
                    "⚠️ Inactive clusters toward high Recency (= more days since last purchase)."
                )
            else:
                st.warning(f"Missing columns for radar: {missing}")
    else:
        st.info("Log-transformed features not found in segments file. Run notebook with full feature engineering.")
