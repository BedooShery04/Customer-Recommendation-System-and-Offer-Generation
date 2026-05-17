"""
pages/1_Dashboard.py
--------------------
Executive KPI dashboard — segment overview, revenue, offer distribution.
Updated to match actual K=2 segments: 🟢 Active / ⚠️ Inactive
"""

import streamlit as st
import pandas as pd
import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.data_loader import load_offers, load_segments, data_ready
from utils.charts import (
    segment_pie, revenue_by_segment, discount_bar,
    gmm_confidence_hist, revenue_impact_bar,
)

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Dashboard · RetailAI", page_icon="📊", layout="wide")

css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("📊 Executive Dashboard")
st.markdown("High-level KPIs and segment-level summaries for the UK Online Retail recommendation pipeline.")

# ── Data check ────────────────────────────────────────────────────────────────
if not data_ready():
    st.error(
        "Processed data not found. Run the notebook first to generate "
        "`data/processed/customer_offers.csv` and `customer_segments.csv`."
    )
    st.stop()

offers_df   = load_offers()
segments_df = load_segments()

# ── Top KPIs ──────────────────────────────────────────────────────────────────
st.markdown("### 📈 Key Metrics")

total_customers = len(offers_df)
total_revenue   = offers_df["Monetary"].sum()
avg_spend       = offers_df["Monetary"].mean()
active_count    = (offers_df["Segment"] == "🟢 Active").sum()
inactive_count  = (offers_df["Segment"] == "⚠️ Inactive").sum()
avg_confidence  = offers_df["GMM_Confidence"].mean()
borderline      = (offers_df["GMM_Confidence"] < 0.80).sum()

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Total Customers",     f"{total_customers:,}")
k2.metric("Total Revenue",       f"£{total_revenue:,.0f}")
k3.metric("Avg Customer Spend",  f"£{avg_spend:,.0f}")
k4.metric("🟢 Active",           f"{active_count:,}",
          f"{active_count/total_customers:.1%} of base")
k5.metric("⚠️ Inactive",         f"{inactive_count:,}",
          f"{inactive_count/total_customers:.1%} of base")
k6.metric("Avg GMM Confidence",  f"{avg_confidence:.2%}")

st.markdown("---")

# ── Context note ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="background:#f0fdf4;border:1px solid #86efac;border-radius:12px;
                padding:14px 18px;margin-bottom:18px;font-size:0.9rem;color:#166534;">
      <b>📌 Segmentation logic</b> — K=2 chosen via Silhouette + Davies-Bouldin analysis
      (see Model Analysis page). KMeans performs the hard assignment; GMM provides a
      soft confidence score. Customers with GMM confidence &lt;0.80 are considered
      <b>borderline</b> ({borderline:,} customers) and can receive blended offers.
    </div>
    """.format(borderline=borderline),
    unsafe_allow_html=True,
)

# ── Row 1 charts ──────────────────────────────────────────────────────────────
r1c1, r1c2 = st.columns(2)

with r1c1:
    st.plotly_chart(segment_pie(offers_df), use_container_width=True)

with r1c2:
    st.plotly_chart(revenue_by_segment(offers_df), use_container_width=True)

# ── Row 2 charts ──────────────────────────────────────────────────────────────
r2c1, r2c2 = st.columns(2)

with r2c1:
    st.plotly_chart(discount_bar(offers_df), use_container_width=True)

with r2c2:
    st.plotly_chart(gmm_confidence_hist(offers_df), use_container_width=True)

st.markdown("---")

# ── Revenue impact ────────────────────────────────────────────────────────────
st.markdown("### 💰 Estimated Revenue Impact")
st.markdown(
    """
    **Assumption-based projection** using conservative industry-benchmark acceptance rates:
    - 🟢 **Active** customers: **25%** acceptance rate (already engaged, higher receptivity)
    - ⚠️ **Inactive** customers: **15%** acceptance rate (win-back campaign, lower base rate)

    *Gross Revenue = Expected Takers × Avg Historical Spend.
    Net Revenue = Gross − Discount Cost.*
    """
)

# Acceptance rates matching ACTUAL segments
ACCEPTANCE = {
    "🟢 Active"   : 0.25,
    "⚠️ Inactive" : 0.15,
}

rows = []
for seg, grp in offers_df.groupby("Segment"):
    n_cust   = len(grp)
    avg_m    = grp["Monetary"].mean()
    disc     = grp["Discount_Pct"].iloc[0]
    rate     = ACCEPTANCE.get(seg, 0.15)
    n_accept = int(n_cust * rate)
    gross    = n_accept * avg_m
    cost     = gross * disc / 100
    net      = gross - cost
    rows.append({
        "Segment"         : seg,
        "Customers"       : f"{n_cust:,}",
        "Discount"        : f"{disc}%",
        "Acceptance Rate" : f"{int(rate*100)}%",
        "Expected Takers" : f"{n_accept:,}",
        "Avg Spend"       : f"£{avg_m:,.0f}",
        "Gross Revenue"   : f"£{gross:,.0f}",
        "Discount Cost"   : f"£{cost:,.0f}",
        "Net Revenue"     : f"£{net:,.0f}",
        "_gross_raw"      : gross,
        "_net_raw"        : net,
    })

impact_df = pd.DataFrame(rows)

# Chart + Table side by side
ic1, ic2 = st.columns([1.5, 1])
with ic1:
    st.plotly_chart(revenue_impact_bar(impact_df), use_container_width=True)
with ic2:
    st.dataframe(
        impact_df.drop(columns=["_gross_raw", "_net_raw"]),
        use_container_width=True, hide_index=True
    )

st.markdown("---")

# ── Offer table preview ───────────────────────────────────────────────────────
st.markdown("### 📋 Offer Table")

display_cols = [
    "CustomerID", "Segment", "Discount_Pct",
    "Recommended_Product", "Rec_Score",
    "GMM_Confidence", "Recency", "Frequency", "Monetary",
]

col_search, col_filter, col_sort = st.columns([2, 2, 1])
with col_filter:
    seg_filter = st.multiselect(
        "Filter by Segment",
        options=offers_df["Segment"].unique().tolist(),
        default=offers_df["Segment"].unique().tolist(),
    )
with col_sort:
    sort_by = st.selectbox("Sort by", ["Monetary", "Recency", "Frequency", "Rec_Score"])
with col_search:
    search_id = st.text_input("Search Customer ID", placeholder="e.g. 12347")

filtered = offers_df[offers_df["Segment"].isin(seg_filter)]
if search_id.strip():
    try:
        filtered = filtered[filtered["CustomerID"] == int(search_id.strip())]
    except ValueError:
        pass

filtered = filtered.sort_values(sort_by, ascending=False)

st.dataframe(
    filtered[display_cols].reset_index(drop=True),
    use_container_width=True, height=380,
)
st.caption(f"Showing {len(filtered):,} of {len(offers_df):,} customers · sorted by {sort_by} ↓")
