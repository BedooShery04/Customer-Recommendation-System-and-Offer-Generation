"""
app.py  — Main entry point for the Customer Recommendation System
Run with:  streamlit run app.py
"""

import streamlit as st
import os, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RetailAI · Customer Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load CSS ──────────────────────────────────────────────────────────────────
css_path = os.path.join("assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛒 RetailAI")
    st.markdown("**Customer Intelligence Platform**")
    st.markdown("---")
    st.markdown(
        """
        **Pages**
        - 📊 **Dashboard** — KPIs & segment overview
        - 👤 **Customer Insights** — individual deep-dives
        - 🧠 **Model Analysis** — AutoEncoder & clustering metrics
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        """
        **Pipeline**
        1. Data Preprocessing (540K → 270K rows)
        2. RFM Feature Engineering
        3. KMeans + GMM Segmentation (K=2)
        4. AutoEncoder Recommendations
        5. Personalised Offer Generation
        """
    )
    st.markdown("---")
    st.caption("Built with Streamlit · TensorFlow · scikit-learn")

# ── Hero ──────────────────────────────────────────────────────────────────────
st.title("🛒 Customer Intelligence Platform")
st.markdown(
    """
    A full ML pipeline that segments **4,320 UK retail customers** into behavioural
    groups using **KMeans (K=2) + GMM**, generates personalised product recommendations
    via an **AutoEncoder**, and delivers tailored discount offers per segment.
    """
)
st.markdown("---")

# ── Pipeline cards ────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(
        """
        <div style="background:white;border:1px solid #e5e7eb;border-radius:14px;padding:20px;
                    box-shadow:0 2px 8px rgba(0,0,0,0.05);height:100%;">
          <div style="font-size:1.8rem">🧹</div>
          <div style="font-weight:700;color:#1e3a5f;margin:8px 0 10px">Data & Preprocessing</div>
          <ul style="color:#4b5563;font-size:0.88rem;padding-left:18px;margin:0">
            <li>541K raw → 270K clean rows</li>
            <li>Removed cancellations & noise</li>
            <li>IQR outlier clipping</li>
            <li>4,320 valid customers</li>
          </ul>
        </div>
        """, unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        """
        <div style="background:white;border:1px solid #e5e7eb;border-radius:14px;padding:20px;
                    box-shadow:0 2px 8px rgba(0,0,0,0.05);height:100%;">
          <div style="font-size:1.8rem">🏗️</div>
          <div style="font-weight:700;color:#1e3a5f;margin:8px 0 10px">Feature Engineering</div>
          <ul style="color:#4b5563;font-size:0.88rem;padding-left:18px;margin:0">
            <li>RFM: Recency, Frequency, Monetary</li>
            <li>+3 extended: AvgOrderValue, UniqueProducts, AvgItemsPerOrder</li>
            <li>log1p transforms for skew</li>
            <li>StandardScaler normalisation</li>
          </ul>
        </div>
        """, unsafe_allow_html=True,
    )

with c3:
    st.markdown(
        """
        <div style="background:white;border:1px solid #e5e7eb;border-radius:14px;padding:20px;
                    box-shadow:0 2px 8px rgba(0,0,0,0.05);height:100%;">
          <div style="font-size:1.8rem">🤖</div>
          <div style="font-weight:700;color:#1e3a5f;margin:8px 0 10px">Models</div>
          <ul style="color:#4b5563;font-size:0.88rem;padding-left:18px;margin:0">
            <li><b>KMeans (K=2)</b>: hard assignment</li>
            <li><b>GMM</b>: soft probabilistic membership</li>
            <li><b>AutoEncoder</b> 256→128→64→128→256</li>
            <li>EarlyStopping + ReduceLROnPlateau</li>
          </ul>
        </div>
        """, unsafe_allow_html=True,
    )

with c4:
    st.markdown(
        """
        <div style="background:white;border:1px solid #e5e7eb;border-radius:14px;padding:20px;
                    box-shadow:0 2px 8px rgba(0,0,0,0.05);height:100%;">
          <div style="font-size:1.8rem">🎁</div>
          <div style="font-weight:700;color:#1e3a5f;margin:8px 0 10px">Output</div>
          <ul style="color:#4b5563;font-size:0.88rem;padding-left:18px;margin:0">
            <li>2 segments: 🟢 Active / ⚠️ Inactive</li>
            <li>Top-5 novel recommendations per customer</li>
            <li>Personalised offer message + discount</li>
            <li>100% novelty (masked bought items)</li>
          </ul>
        </div>
        """, unsafe_allow_html=True,
    )

st.markdown("---")

# ── Data status ───────────────────────────────────────────────────────────────
from utils.data_loader import data_ready  # noqa

if data_ready():
    st.success("✅ Processed data found — all pages are fully interactive.", icon="✅")
else:
    st.warning(
        "Processed data not found. Run **notebooks/Recommendation_System_Pipeline.ipynb** first "
        "to generate `data/processed/customer_offers.csv` and `customer_segments.csv`.",
        icon="⚠️",
    )

# ── Model info strip ──────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 📌 Why these models?")

t1, t2, t3 = st.columns(3)
with t1:
    st.info(
        "**KMeans** — Fast, interpretable hard-assignment clustering. "
        "K=2 chosen by Silhouette + Davies-Bouldin analysis. "
        "Splits customers clearly into Active vs Inactive behavioural groups."
    )
with t2:
    st.info(
        "**GMM (Gaussian Mixture Model)** — Probabilistic soft membership. "
        "Customers near the boundary between segments get a confidence score, "
        "allowing blended offer strategies for borderline cases."
    )
with t3:
    st.info(
        "**AutoEncoder** — Learns a compressed 64-dim representation of each "
        "customer's purchase history (98.3% sparse matrix). "
        "Reconstruction scores rank products the customer hasn't bought yet."
    )
