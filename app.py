"""BliMart Analytics — Clean Dual-Panel Analytics Dashboard & Pure Online Shopping App.

Architecture:
- Left Sidebar  : Clean navigation menu (Ringkasan, Segmentasi Pelanggan, Pola Keranjang,
                  Evaluasi Model, Data & Unduh File) + Member selector.
- Center Canvas : Minimalist Blibli-inspired blue-and-white statistical analytics dashboard
                  (KPIs, EDA, RFM + K-Means Clustering, FP-Growth vs. Apriori Association
                  Rules, and Hybrid Collaborative Filtering evaluation).
- Right Panel   : Sleek smartphone mockup running "BliMart" — a PURE consumer online
                  shopping application with ZERO statistical terminology (FYP Beli Lagi,
                  Rekomendasi Untukmu, Pencarian Pintar adaptif, Paket Hemat, Keranjang,
                  and Akun), synchronized live with the analytics panel.

All data and recommendations strictly derive from Groceries_dataset.csv
(Member_number, Date, itemDescription).
"""

from __future__ import annotations

import io
import pickle
import sys
import zipfile
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analysis_engine import (
    TIE_EPS,
    load_and_clean_data,
    map_category,
    map_emoji,
    row_normalize,
    run_recommendation_pipeline,
    run_rfm_clustering,
)

# -----------------------------------------------------------------------------
# Page Config & Blibli Clean Blue–White Palette
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="BliMart Analytics · Dashboard & Aplikasi Belanja",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

BLIBLI_BLUE = "#0095DA"
BLIBLI_DARK = "#0066A4"
BLIBLI_SOFT = "#EBF7FD"
BLIBLI_SKY = "#38BDF8"
NAVY = "#1E3A5F"
SLATE = "#64748B"
BORDER = "#E6ECF2"

# Analytical segment metadata (for Left Dashboard ONLY)
SEG_DASH = {
    "Loyal Champions": {"id": "Pelanggan Loyal", "color": "#0066A4"},
    "Potential Loyalists": {"id": "Pelanggan Potensial", "color": "#0095DA"},
    "Needs Attention": {"id": "Perlu Perhatian", "color": "#60A5FA"},
    "At-Risk Dormant": {"id": "Berisiko Hilang", "color": "#94A3B8"},
}

# Pure consumer-facing membership tier (for Right Smartphone App ONLY — ZERO stats terms!)
CONSUMER_TIER = {
    "Loyal Champions": {
        "tier": "BliMart Platinum",
        "greeting": "Kebutuhan harian favoritmu siap dipesan lagi hari ini.",
        "pill_bg": "#E0F2FE",
        "pill_fg": "#0369A1",
    },
    "Potential Loyalists": {
        "tier": "BliMart Gold",
        "greeting": "Temukan pilihan segar dan pelengkap belanja harianmu.",
        "pill_bg": "#E0F2FE",
        "pill_fg": "#0284C7",
    },
    "Needs Attention": {
        "tier": "BliMart Silver",
        "greeting": "Lama tidak berbelanja — cek lagi barang favoritmu di sini.",
        "pill_bg": "#F1F5F9",
        "pill_fg": "#334155",
    },
    "At-Risk Dormant": {
        "tier": "BliMart Member",
        "greeting": "Selamat datang kembali! Mulai belanja kebutuhan sehari-hari.",
        "pill_bg": "#F1F5F9",
        "pill_fg": "#475569",
    },
}

CAT_ID = {
    "Semua": "Semua",
    "Dairy & Eggs": "Susu & Telur",
    "Fruits & Vegetables": "Sayur & Buah",
    "Bakery & Pastry": "Roti & Kue",
    "Meat & Seafood": "Daging",
    "Beverages": "Minuman",
    "Snacks & Sweets": "Camilan",
    "Pantry & Cooking": "Bahan Masak",
    "Household & Care": "Rumah Tangga",
    "Other Groceries": "Lainnya",
}


# -----------------------------------------------------------------------------
# Cached Data & Model Loader
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model dan data...")
def load_bundle() -> dict[str, Any]:
    pkl_path = PROJECT_ROOT / "output" / "artifacts" / "pipeline_bundle.pkl"
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            return pickle.load(f)
    csv_path = PROJECT_ROOT / "data" / "Groceries_dataset.csv"
    df, summary = load_and_clean_data(str(csv_path))
    clust = run_rfm_clustering(df, n_clusters=4)
    rec = run_recommendation_pipeline(df, clust["rfm"])
    return {"df": df, "summary": summary, "clust": clust, "rec": rec}


@st.cache_data(show_spinner=False)
def build_deploy_zip_bytes() -> bytes:
    """Package all files required to publish directly to GitHub & Streamlit Community Cloud."""
    buf = io.BytesIO()
    rel_files = [
        "app.py",
        "requirements.txt",
        "README.md",
        "link_aplikasi.txt",
        ".streamlit/config.toml",
        "src/analysis_engine.py",
        "data/Groceries_dataset.csv",
    ]
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in rel_files:
            full = PROJECT_ROOT / rel
            if full.exists():
                zf.write(full, arcname=f"BliMart_Streamlit_App/{rel}")
    return buf.getvalue()


bundle = load_bundle()
df: pd.DataFrame = bundle["df"]
summary: dict[str, Any] = bundle["summary"]
clust: dict[str, Any] = bundle["clust"]
rec: dict[str, Any] = bundle["rec"]

rfm: pd.DataFrame = clust["rfm"]
final_rules: pd.DataFrame = rec["final_rules"]
all_items: list[str] = rec["all_items"]
all_members: list[int] = rec["all_members"]
item_to_idx: dict[str, int] = rec["item_to_idx"]
member_to_idx: dict[int, int] = rec["member_to_idx"]
B_full: np.ndarray = rec["B_full"]
C_full: np.ndarray = rec["C_full"]
B_full_norm: np.ndarray = rec["B_full_norm"]
sim_item: np.ndarray = rec["sim_item"]
pop_full: np.ndarray = rec["pop_full"]
pop_norm_full: np.ndarray = pop_full / pop_full.max()
ALPHA: float = rec["best_alpha"]
ATURAN_ANTE: list[frozenset] = final_rules["ante_set"].tolist()

REP_MEMBERS = {
    seg: int(rfm[rfm["Segment"] == seg].sort_values(["Frequency", "Monetary"], ascending=False).index[0])
    for seg in clust["segment_order_en"]
}

# -----------------------------------------------------------------------------
# Session State
# -----------------------------------------------------------------------------
if "selected_member" not in st.session_state:
    st.session_state["selected_member"] = REP_MEMBERS["Loyal Champions"]
if "active_menu" not in st.session_state:
    st.session_state["active_menu"] = "Ringkasan"
if "cart" not in st.session_state:
    st.session_state["cart"] = []
if "search_history" not in st.session_state:
    st.session_state["search_history"] = {}
if "active_search" not in st.session_state:
    st.session_state["active_search"] = ""
if "phone_tab" not in st.session_state:
    st.session_state["phone_tab"] = "beranda"
if "phone_category" not in st.session_state:
    st.session_state["phone_category"] = "Semua"
if "checkout_msg" not in st.session_state:
    st.session_state["checkout_msg"] = ""


def switch_member(member_id: int) -> None:
    st.session_state["selected_member"] = int(member_id)
    st.session_state["cart"] = []
    st.session_state["search_history"] = {}
    st.session_state["active_search"] = ""
    st.session_state["phone_category"] = "Semua"
    st.session_state["checkout_msg"] = ""


def add_to_cart(item_name: str) -> None:
    if item_name not in st.session_state["cart"]:
        st.session_state["cart"].append(item_name)
    st.session_state["checkout_msg"] = ""


def add_bundle(items: list[str]) -> None:
    for it in items:
        if it not in st.session_state["cart"]:
            st.session_state["cart"].append(it)
    st.session_state["checkout_msg"] = ""


def remove_from_cart(item_name: str) -> None:
    if item_name in st.session_state["cart"]:
        st.session_state["cart"].remove(item_name)


def record_search(keyword: str) -> None:
    kw = keyword.strip().lower()
    if kw:
        st.session_state["search_history"][kw] = st.session_state["search_history"].get(kw, 0) + 1
        st.session_state["active_search"] = kw
        st.session_state["phone_tab"] = "cari"


def get_matched_rules(context_items: set[str], exclude_ctx: bool = True) -> pd.DataFrame:
    if not context_items:
        return final_rules.iloc[0:0].copy()
    mask = [a <= context_items for a in ATURAN_ANTE]
    r = final_rules[mask]
    if exclude_ctx:
        r = r[~r["cons"].isin(context_items)]
    return r.sort_values(["lift", "confidence"], ascending=False)


def compute_live_scores(
    member_id: int, cart: list[str], search_history: dict[str, int]
) -> dict[str, Any]:
    m_idx = member_to_idx[member_id]
    b_hist = B_full[m_idx].copy()
    c_hist = C_full[m_idx].copy()

    b_ctx = b_hist.copy()
    for it in cart:
        if it in item_to_idx:
            b_ctx[item_to_idx[it]] = 1.0

    search_vec = np.zeros(len(all_items), dtype=float)
    searched_items: set[str] = set()
    for kw, freq in search_history.items():
        for j, it in enumerate(all_items):
            if kw in it:
                search_vec[j] += float(freq)
                searched_items.add(it)

    b_ar_ctx = b_ctx.copy()
    for it in searched_items:
        b_ar_ctx[item_to_idx[it]] = 1.0

    s_cf = row_normalize(rec["model_cf_final"].score(b_ctx[None, :], self_idx=np.array([m_idx])))[0]
    s_ar = row_normalize(rec["model_ar_final"].score(b_ar_ctx[None, :]))[0]

    if search_vec.sum() > 0:
        s_s_dir = row_normalize(search_vec[None, :])[0]
        s_s_sim = row_normalize((search_vec[None, :] @ sim_item))[0]
        s_s_ar = row_normalize(rec["model_ar_final"].score((search_vec > 0).astype(float)[None, :]))[0]
        s_search = row_normalize((0.50 * s_s_dir + 0.30 * s_s_sim + 0.20 * s_s_ar)[None, :])[0]
    else:
        s_search = np.zeros(len(all_items), dtype=float)

    base_hybrid = ALPHA * s_cf + (1.0 - ALPHA) * s_ar
    live_discovery = (0.72 * base_hybrid + 0.28 * s_search) if search_vec.sum() > 0 else base_hybrid

    history_items = {all_items[j] for j in np.where(b_hist > 0)[0]}
    full_ctx = history_items | set(cart) | searched_items
    return {
        "b_hist": b_hist,
        "c_hist": c_hist,
        "b_ctx": b_ctx,
        "s_cf": s_cf,
        "s_ar": s_ar,
        "s_search": s_search,
        "live_discovery": live_discovery,
        "history_items": history_items,
        "searched_items": searched_items,
        "triggered_rules": get_matched_rules(full_ctx, exclude_ctx=False),
        "cart_rules": get_matched_rules(set(cart), exclude_ctx=True) if cart else final_rules.iloc[0:0].copy(),
        "search_rules": get_matched_rules(searched_items, exclude_ctx=True) if searched_items else final_rules.iloc[0:0].copy(),
    }


def get_fyp_items(scores: dict[str, Any], cart: list[str], category: str = "Semua", top_n: int = 6) -> list[dict[str, Any]]:
    live = scores["live_discovery"]
    s_cf = scores["s_cf"]
    s_ar = scores["s_ar"]
    s_search = scores["s_search"]
    b_ctx = scores["b_ctx"]
    triggered = scores["triggered_rules"]

    order = np.argsort(-(live + TIE_EPS * pop_norm_full), kind="stable")
    cart_set = set(cart)
    items_out = []
    for j in order:
        it = all_items[j]
        if it in cart_set or b_ctx[j] > 0:
            continue
        cat = map_category(it)
        if category != "Semua" and cat != category:
            continue

        # Friendly, 100% consumer-facing subtitle (ZERO stats terms!)
        r_item = triggered[triggered["cons"] == it]
        if len(r_item) > 0:
            ante_clean = r_item.iloc[0]["antecedents_str"].split(" + ")[0].title()
            consumer_sub = f"Pas dengan {ante_clean}"
        elif s_search[j] > 0.15 and st.session_state["search_history"]:
            top_kw = max(st.session_state["search_history"].items(), key=lambda x: x[1])[0]
            consumer_sub = f"Sesuai pencarian '{top_kw}'"
        else:
            consumer_sub = CAT_ID.get(cat, "Kebutuhan Harian")

        items_out.append(
            {
                "item": it,
                "category": cat,
                "emoji": map_emoji(it),
                "consumer_sub": consumer_sub,
                "score": float(live[j]),
                "cf": float(s_cf[j]),
                "ar": float(s_ar[j]),
                "search": float(s_search[j]),
            }
        )
        if len(items_out) >= top_n:
            break
    return items_out


def get_consumer_bundles(member_id: int, cart: list[str], top_n: int = 3) -> pd.DataFrame:
    m_idx = member_to_idx[member_id]
    known = {all_items[j] for j in np.where(B_full[m_idx] > 0)[0]} | set(cart)
    r = final_rules.copy()
    r["bundle_set"] = [frozenset(a | {c}) for a, c in zip(r["ante_set"], r["cons"])]
    r["relevant"] = [len(p & known) > 0 and not (p <= set(cart)) for p in r["bundle_set"]]
    r["bscore"] = r["lift"] * r["confidence"]
    return r.sort_values(["relevant", "bscore"], ascending=[False, False]).drop_duplicates("bundle_set").head(top_n)


def render_pcard(emoji: str, title: str, subtitle: str, tag: str = "") -> None:
    """Render a clean minimalist consumer product card as single-line HTML (never indented code)."""
    tag_html = f"<div class='pcard-tag'>{escape(tag)}</div>" if tag else ""
    html = (
        f"<div class='pcard'>{tag_html}"
        f"<div class='pcard-img'>{emoji}</div>"
        f"<div class='pcard-name'>{escape(title)}</div>"
        f"<div class='pcard-sub'>{escape(subtitle)}</div></div>"
    )
    st.markdown(html, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Clean Minimalist Blibli Blue–White CSS
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
    /* Canvas & Typography */
    .stApp {
        background-color: #F5F7FA;
        color: #0F172A;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }
    .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 1.5rem !important;
        padding-left: 1.8rem !important;
        padding-right: 1.6rem !important;
        max-width: 100% !important;
    }
    header[data-testid="stHeader"] {
        background: transparent;
        height: 2.2rem;
    }

    /* Clean White Left Sidebar (CuanCRM / Blibli Style) */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E6ECF2 !important;
        width: 268px !important;
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    .sb-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 4px 4px 14px 4px;
        border-bottom: 1px solid #EEF2F6;
        margin-bottom: 14px;
    }
    .sb-logo {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        background: #0095DA;
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 16px;
        letter-spacing: -0.5px;
    }
    .sb-brand-name {
        font-size: 16px;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.1;
    }
    .sb-brand-sub {
        font-size: 11px;
        color: #64748B;
    }
    .sb-label {
        font-size: 10.5px;
        font-weight: 700;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.7px;
        margin: 12px 0 6px 2px;
    }

    /* Clean Page Title */
    .page-kicker {
        font-size: 11px;
        font-weight: 700;
        color: #0095DA;
        text-transform: uppercase;
        letter-spacing: 0.7px;
        margin-bottom: 2px;
    }
    .page-title {
        font-size: 24px;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.4px;
        margin: 0 0 2px 0;
        line-height: 1.2;
    }
    .page-sub {
        font-size: 13px;
        color: #64748B;
        margin-bottom: 16px;
    }

    /* Minimalist KPI Grid */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
        margin-bottom: 16px;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E6ECF2;
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .kpi-title {
        font-size: 11.5px;
        font-weight: 600;
        color: #64748B;
        margin-bottom: 6px;
    }
    .kpi-val {
        font-size: 22px;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
    }
    .kpi-val-blue {
        color: #0095DA;
    }
    .kpi-note {
        font-size: 11px;
        color: #94A3B8;
        margin-top: 4px;
    }

    /* Clean Chart Card Header */
    .card-hdr {
        font-size: 14px;
        font-weight: 700;
        color: #0F172A;
        margin: 4px 0 6px 0;
    }
    .card-sub {
        font-size: 12px;
        color: #64748B;
        margin-bottom: 8px;
    }

    /* Clean Buttons (Blibli Blue & Crisp White) */
    div.stButton > button[kind="primary"] {
        background-color: #0095DA !important;
        color: #FFFFFF !important;
        border: 1px solid #0095DA !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
        box-shadow: none !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #007BB8 !important;
        border-color: #007BB8 !important;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #FFFFFF !important;
        color: #334155 !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        border-color: #0095DA !important;
        color: #0095DA !important;
        background-color: #F0F9FF !important;
    }

    /* Sidebar Navigation Buttons (clean flat left-aligned list) */
    section[data-testid="stSidebar"] div.stButton > button {
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.5rem 0.8rem !important;
        font-size: 13.5px !important;
        border-radius: 9px !important;
    }
    section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
        border-color: transparent !important;
        background-color: transparent !important;
        color: #475569 !important;
    }
    section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
    }
    section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        background-color: #EBF7FD !important;
        border-color: #EBF7FD !important;
        color: #0077B6 !important;
        font-weight: 700 !important;
    }

    /* ===================================================================== */
    /* RIGHT PANEL: SLEEK MINIMALIST SMARTPHONE MOCKUP (PURE BLIMART APP)    */
    /* ===================================================================== */
    .st-key-blimart_phone {
        background: #F8FAFC !important;
        border: 10px solid #1E293B !important;
        border-radius: 36px !important;
        padding: 0 12px 10px 12px !important;
        box-shadow: 0 18px 45px rgba(15, 23, 42, 0.14), 0 0 0 1.5px #475569 !important;
        overflow: hidden !important;
        width: 100% !important;
        max-width: 390px !important;
        margin: 0 auto !important;
    }
    .st-key-blimart_phone > div {
        gap: 0.45rem !important;
    }
    .st-key-blimart_phone div.stButton > button {
        padding: 0.28rem 0.4rem !important;
        font-size: 11.5px !important;
        white-space: nowrap !important;
        min-height: 31px !important;
        border-radius: 8px !important;
    }

    /* Phone Top Status & Blibli Blue App Bar */
    .ph-status {
        background: #0095DA;
        color: #FFFFFF;
        margin: -1px -12px 0 -12px;
        padding: 8px 18px 4px 18px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 11px;
        font-weight: 700;
    }
    .ph-island {
        background: #0F172A;
        width: 84px;
        height: 16px;
        border-radius: 999px;
    }
    .ph-appbar {
        background: #0095DA;
        color: #FFFFFF;
        margin: -6px -12px 4px -12px;
        padding: 4px 14px 12px 14px;
        border-radius: 0 0 18px 18px;
    }
    .ph-appbar-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .ph-brand {
        font-size: 17px;
        font-weight: 800;
        letter-spacing: -0.3px;
    }
    .ph-cart-pill {
        background: rgba(255, 255, 255, 0.22);
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 700;
    }
    .ph-welcome {
        background: #FFFFFF;
        border: 1px solid #E6ECF2;
        border-radius: 12px;
        padding: 10px 12px;
        margin: 2px 0 4px 0;
    }
    .ph-sec-hdr {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin: 8px 0 3px 0;
    }
    .ph-sec-title {
        font-size: 13px;
        font-weight: 800;
        color: #0F172A;
    }
    .ph-sec-link {
        font-size: 11px;
        font-weight: 600;
        color: #0095DA;
    }

    /* Clean Consumer Product Card */
    .pcard {
        background: #FFFFFF;
        border: 1px solid #E6ECF2;
        border-radius: 12px;
        padding: 9px;
        position: relative;
        margin-bottom: 4px;
    }
    .pcard-tag {
        position: absolute;
        top: 7px;
        left: 7px;
        background: #EBF7FD;
        color: #0077B6;
        font-size: 9.5px;
        font-weight: 700;
        padding: 2px 6px;
        border-radius: 6px;
    }
    .pcard-img {
        background: #F4F9FD;
        border-radius: 9px;
        text-align: center;
        font-size: 28px;
        padding: 12px 0 8px 0;
        margin-bottom: 6px;
    }
    .pcard-name {
        font-size: 12px;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.25;
        min-height: 30px;
    }
    .pcard-sub {
        font-size: 10.5px;
        color: #64748B;
        line-height: 1.25;
        min-height: 24px;
        margin-top: 2px;
    }
    .pcombo {
        background: #FFFFFF;
        border: 1px solid #CBE7F6;
        border-radius: 12px;
        padding: 9px 11px;
        margin-bottom: 4px;
    }
    .ph-homebar {
        width: 108px;
        height: 4px;
        background: #94A3B8;
        border-radius: 999px;
        margin: 8px auto 2px auto;
        opacity: 0.6;
    }
    .ph-chip {
        display: inline-block;
        background: #EBF7FD;
        color: #0077B6;
        font-size: 10.5px;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 999px;
        margin: 0 4px 4px 0;
    }
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# LEFT SIDEBAR: Clean Menu Navigasi & Member Account Switcher
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
    <div class="sb-brand">
        <div class="sb-logo">bm</div>
        <div>
            <div class="sb-brand-name">BliMart</div>
            <div class="sb-brand-sub">Analytics &amp; App Studio</div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-label">Menu Utama</div>', unsafe_allow_html=True)
    menu_items = [
        ("Ringkasan", "📊  Ringkasan & KPI"),
        ("Segmentasi", "👥  Segmentasi Pelanggan"),
        ("Pola Keranjang", "🔗  Pola Keranjang"),
        ("Evaluasi", "📈  Evaluasi Model"),
        ("Unduh", "📦  Data & Unduh File"),
    ]
    for m_key, m_label in menu_items:
        is_active = st.session_state["active_menu"] == m_key
        if st.button(
            m_label,
            key=f"sb_nav_{m_key}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_menu"] = m_key
            st.rerun()

    st.markdown('<div class="sb-label">Simulasi Akun Pelanggan</div>', unsafe_allow_html=True)
    active_member = st.session_state["selected_member"]
    picked_m = st.selectbox(
        "Member",
        options=all_members,
        index=all_members.index(active_member),
        format_func=lambda m: f"#{m} · {SEG_DASH[rfm.loc[m, 'Segment']]['id']}",
        label_visibility="collapsed",
    )
    if picked_m != active_member:
        switch_member(picked_m)
        st.rerun()

    if st.button("🎲  Acak Pelanggan", key="sb_rand", type="secondary", use_container_width=True):
        switch_member(int(np.random.choice(all_members)))
        st.rerun()

    # Quick segment presets (clean subtle caption + select)
    seg_pick = st.selectbox(
        "Contoh segmen:",
        options=["Pilih contoh segmen..."] + list(REP_MEMBERS.keys()),
        format_func=lambda x: SEG_DASH[x]["id"] if x in SEG_DASH else x,
        label_visibility="collapsed",
    )
    if seg_pick in REP_MEMBERS and REP_MEMBERS[seg_pick] != st.session_state["selected_member"]:
        switch_member(REP_MEMBERS[seg_pick])
        st.rerun()

    st.markdown("---")
    st.caption(
        f"**Dataset Aktif:** Groceries Dataset\n\n"
        f"{summary['clean_rows']:,} baris · {summary['n_members']:,} member · {summary['n_unique_items']} produk"
    )


# -----------------------------------------------------------------------------
# Compute Current Live State (Silently drives both Analytics & BliMart Phone)
# -----------------------------------------------------------------------------
active_member = st.session_state["selected_member"]
cart = st.session_state["cart"]
search_history = st.session_state["search_history"]
active_menu = st.session_state["active_menu"]

member_rfm = rfm.loc[active_member]
member_seg_en = str(member_rfm["Segment"])
seg_dash = SEG_DASH[member_seg_en]
tier_info = CONSUMER_TIER[member_seg_en]
member_df = df[df["member"] == active_member].sort_values("date", ascending=False)

live = compute_live_scores(active_member, cart, search_history)
fyp_recs = get_fyp_items(live, cart, category=st.session_state["phone_category"], top_n=6)
xai_recs = get_fyp_items(live, cart, category="Semua", top_n=8)


# -----------------------------------------------------------------------------
# DUAL-PANEL MAIN AREA: Clean Center Analytics | Right Pure Shopping Smartphone
# -----------------------------------------------------------------------------
center_col, phone_col = st.columns([1.68, 1.0], gap="large")


# =============================================================================
# CENTER PANEL: CLEAN MINIMALIST STATISTICAL ANALYTICS DASHBOARD
# =============================================================================
with center_col:
    # -------------------------------------------------------------------------
    # MENU 1: RINGKASAN & KPI
    # -------------------------------------------------------------------------
    if active_menu == "Ringkasan":
        st.markdown(
            f"""
        <div class="page-kicker">Dashboard Analitik · Sinkron dengan Aplikasi HP</div>
        <div class="page-title">Ringkasan Transaksi &amp; Performa</div>
        <div class="page-sub">
            Menampilkan statistik inti dari Groceries Dataset serta profil aktif <b>Member #{active_member}</b> ({seg_dash['id']}).
        </div>
        """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-title">Total Transaksi</div>
                <div class="kpi-val">{summary['n_transactions']:,}</div>
                <div class="kpi-note">{summary['clean_rows']:,} catatan bersih</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Total Pelanggan</div>
                <div class="kpi-val">{summary['n_members']:,}</div>
                <div class="kpi-note">{summary['n_unique_items']} jenis produk</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Rata-Rata Keranjang</div>
                <div class="kpi-val">{summary['basket_size_mean']:.2f}</div>
                <div class="kpi-note">item per transaksi</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Segmen Member #{active_member}</div>
                <div class="kpi-val kpi-val-blue" style="font-size:17px;">{seg_dash['id']}</div>
                <div class="kpi-note">R {int(member_rfm['Recency'])} hr · F {int(member_rfm['Frequency'])}× · M {int(member_rfm['Monetary'])} item</div>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        # Clean Chart 1: Monthly Trend
        with st.container(border=True):
            monthly = df.groupby("month")["transaction_id"].nunique().reset_index()
            monthly.columns = ["Bulan", "Transaksi"]
            fig_m = px.area(
                monthly,
                x="Bulan",
                y="Transaksi",
                markers=True,
                color_discrete_sequence=[BLIBLI_BLUE],
            )
            fig_m.update_traces(fillcolor="rgba(0, 149, 218, 0.10)", line=dict(width=2.4))
            fig_m.update_layout(
                template="plotly_white",
                title=dict(text="Tren Transaksi Bulanan (2014–2015)", font=dict(size=14, color="#0F172A")),
                height=265,
                margin=dict(l=10, r=15, t=42, b=10),
                xaxis_title="",
                yaxis_title="Jumlah Transaksi",
                paper_bgcolor="white",
                plot_bgcolor="white",
                font=dict(color="#334155", size=11),
            )
            st.plotly_chart(fig_m, use_container_width=True, theme=None)

        # Clean Chart 2 & 3 side by side
        g1, g2 = st.columns(2, gap="medium")
        with g1:
            with st.container(border=True):
                top10 = df["item"].value_counts().head(10).reset_index()
                top10.columns = ["Produk", "Frekuensi"]
                top10["Produk"] = top10["Produk"].str.title()
                fig_t = px.bar(
                    top10.iloc[::-1],
                    x="Frekuensi",
                    y="Produk",
                    orientation="h",
                    color_discrete_sequence=[BLIBLI_BLUE],
                )
                fig_t.update_layout(
                    template="plotly_white",
                    title=dict(text="10 Produk Terlaris", font=dict(size=13.5, color="#0F172A")),
                    height=275,
                    margin=dict(l=16, r=14, t=38, b=8),
                    yaxis_title="",
                    xaxis_title="Frekuensi",
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    font=dict(color="#334155", size=11),
                )
                st.plotly_chart(fig_t, use_container_width=True, theme=None)

        with g2:
            with st.container(border=True):
                m_trx = member_df.groupby("date")["item"].agg(list).reset_index().sort_values("date")
                m_trx["Jumlah"] = m_trx["item"].apply(len)
                m_trx["Isi"] = m_trx["item"].apply(lambda x: ", ".join(sorted(x)))
                fig_h = px.bar(
                    m_trx,
                    x="date",
                    y="Jumlah",
                    hover_data={"Isi": True, "date": "|%d %b %Y"},
                    color_discrete_sequence=[BLIBLI_DARK],
                )
                fig_h.update_layout(
                    template="plotly_white",
                    title=dict(text=f"Riwayat Belanja Member #{active_member}", font=dict(size=13.5, color="#0F172A")),
                    height=275,
                    margin=dict(l=6, r=14, t=38, b=8),
                    xaxis_title="Tanggal",
                    yaxis_title="Item / Keranjang",
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    font=dict(color="#334155", size=11),
                )
                st.plotly_chart(fig_h, use_container_width=True, theme=None)

    # -------------------------------------------------------------------------
    # MENU 2: SEGMENTASI PELANGGAN (RFM + K-MEANS)
    # -------------------------------------------------------------------------
    elif active_menu == "Segmentasi":
        st.markdown(
            f"""
        <div class="page-kicker">Metode 1 · Unsupervised Learning</div>
        <div class="page-title">Segmentasi Pelanggan (RFM + K-Means)</div>
        <div class="page-sub">
            Pengelompokan 3.898 member ke dalam 4 segmen (Silhouette = 0,3455; Kruskal-Wallis p &lt; 0,001). Posisi <b>Member #{active_member}</b> ditandai bintang pada grafik.
        </div>
        """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            rfm_plot = rfm.reset_index()
            color_map = {k: v["color"] for k, v in SEG_DASH.items()}
            fig_sc = px.scatter(
                rfm_plot,
                x="Recency",
                y="Frequency",
                size="Monetary",
                color="Segment",
                color_discrete_map=color_map,
                category_orders={"Segment": clust["segment_order_en"]},
                opacity=0.60,
                hover_data=["member", "Recency", "Frequency", "Monetary"],
                labels={
                    "Recency": "Recency (Hari Sejak Transaksi Terakhir)",
                    "Frequency": "Frequency (Jumlah Transaksi)",
                },
            )
            fig_sc.add_trace(
                go.Scatter(
                    x=[member_rfm["Recency"]],
                    y=[member_rfm["Frequency"]],
                    mode="markers+text",
                    marker=dict(symbol="star", size=20, color="#0F172A", line=dict(color="#38BDF8", width=2.5)),
                    text=[f"Member #{active_member}"],
                    textposition="top center",
                    textfont=dict(size=11.5, color="#0F172A"),
                    name=f"Member #{active_member}",
                )
            )
            fig_sc.update_layout(
                template="plotly_white",
                title=dict(text="Peta Sebaran Klaster RFM (K = 4)", font=dict(size=14, color="#0F172A")),
                height=355,
                margin=dict(l=12, r=16, t=42, b=74),
                yaxis=dict(range=[0, max(12.8, float(member_rfm["Frequency"]) + 1.8)]),
                paper_bgcolor="white",
                plot_bgcolor="white",
                font=dict(color="#334155", size=11),
                legend=dict(title_text="", orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_sc, use_container_width=True, theme=None)

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                ke = clust["k_eval"]
                fig_k = go.Figure()
                fig_k.add_trace(go.Scatter(x=ke["K"], y=ke["Silhouette"], mode="lines+markers", name="Silhouette (↑)", line=dict(color=BLIBLI_BLUE, width=2.4)))
                fig_k.add_trace(go.Scatter(x=ke["K"], y=ke["Davies_Bouldin"], mode="lines+markers", name="Davies-Bouldin (↓)", yaxis="y2", line=dict(color=NAVY, width=2.4, dash="dot")))
                fig_k.add_vline(x=4, line_dash="dash", line_color="#94A3B8")
                fig_k.update_layout(
                    template="plotly_white",
                    title=dict(text="Validasi Jumlah Klaster (K = 2..8)", font=dict(size=13.5, color="#0F172A")),
                    height=275,
                    margin=dict(l=10, r=10, t=42, b=52),
                    xaxis_title="Jumlah Klaster (K)",
                    yaxis=dict(title="Silhouette"),
                    yaxis2=dict(title="DBI", overlaying="y", side="right"),
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    font=dict(color="#334155", size=11),
                    legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig_k, use_container_width=True, theme=None)

        with c2:
            with st.container(border=True):
                cz = clust["centroids_z"].reset_index().melt(id_vars="Segment", var_name="Metrik", value_name="Z_Score")
                fig_z = px.line(cz, x="Metrik", y="Z_Score", color="Segment", markers=True, color_discrete_map=color_map)
                fig_z.add_hline(y=0, line_dash="dot", line_color="#CBD5E1")
                fig_z.update_layout(
                    template="plotly_white",
                    title=dict(text="Profil Standarisasi RFM per Segmen", font=dict(size=13.5, color="#0F172A")),
                    height=265,
                    margin=dict(l=8, r=8, t=42, b=10),
                    xaxis_title="",
                    yaxis_title="Mean Z-Score",
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    font=dict(color="#334155", size=11),
                    showlegend=False,
                )
                st.plotly_chart(fig_z, use_container_width=True, theme=None)

        with st.container(border=True):
            st.markdown('<div class="card-hdr">Ringkasan Profil 4 Segmen Pelanggan</div>', unsafe_allow_html=True)
            prof_v = clust["profile"][["Segmen_ID", "Members", "Share_Pct", "Recency_Mean", "Frequency_Mean", "Monetary_Mean"]].copy()
            prof_v.columns = ["Segmen", "Jumlah Member", "Porsi (%)", "Rata2 Recency (hr)", "Rata2 Transaksi", "Rata2 Item"]
            st.dataframe(prof_v.round(2), use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # MENU 3: POLA KERANJANG (ASSOCIATION RULES — FP-GROWTH vs APRIORI)
    # -------------------------------------------------------------------------
    elif active_menu == "Pola Keranjang":
        n_trig = len(live["triggered_rules"])
        st.markdown(
            f"""
        <div class="page-kicker">Metode 2 · Market Basket Analysis</div>
        <div class="page-title">Pola Asosiasi Keranjang (FP-Growth)</div>
        <div class="page-sub">
            271 aturan positif (min. support 0,00090, Lift ≥ 1,0) — <b>{n_trig} aturan</b> aktif dari riwayat, keranjang ({len(cart)}), dan pencarian ({sum(search_history.values())}) di aplikasi HP.
        </div>
        """,
            unsafe_allow_html=True,
        )

        a1, a2 = st.columns([1.25, 1.0], gap="medium")
        with a1:
            with st.container(border=True):
                trig_idx = set(live["triggered_rules"].index.tolist())
                rp = final_rules.copy()
                rp["Status"] = ["Aktif di HP" if i in trig_idx else "Aturan Global" for i in rp.index]
                rp["Support (%)"] = rp["support"] * 100
                rp["Confidence (%)"] = rp["confidence"] * 100
                fig_ar = px.scatter(
                    rp,
                    x="Support (%)",
                    y="Confidence (%)",
                    size="lift",
                    color="Status",
                    color_discrete_map={"Aktif di HP": BLIBLI_BLUE, "Aturan Global": "#CBD5E1"},
                    hover_data={"antecedents_str": True, "consequents_str": True, "n_trx": True, "lift": ":.2f"},
                )
                fig_ar.update_layout(
                    template="plotly_white",
                    title=dict(text="Peta Support vs. Confidence (Ukuran = Lift)", font=dict(size=13.5, color="#0F172A")),
                    height=300,
                    margin=dict(l=8, r=8, t=42, b=10),
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    font=dict(color="#334155", size=11),
                    legend=dict(title_text="", orientation="h", y=1.02, x=0),
                )
                st.plotly_chart(fig_ar, use_container_width=True, theme=None)

        with a2:
            with st.container(border=True):
                ab = rec["algo_benchmark"].copy()
                ab["Waktu (ms)"] = ab["Runtime_Sec"] * 1000
                fig_ab = px.line(
                    ab,
                    x="Min_Transactions",
                    y="Waktu (ms)",
                    color="Algorithm",
                    markers=True,
                    color_discrete_map={"Apriori": NAVY, "FP-Growth": BLIBLI_BLUE},
                    labels={"Min_Transactions": "Min. Transaksi"},
                )
                fig_ab.update_layout(
                    template="plotly_white",
                    title=dict(text="Kecepatan: Apriori vs. FP-Growth", font=dict(size=13.5, color="#0F172A")),
                    height=300,
                    margin=dict(l=8, r=8, t=42, b=10),
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    font=dict(color="#334155", size=11),
                    legend=dict(title_text="", orientation="h", y=1.02, x=0),
                )
                st.plotly_chart(fig_ab, use_container_width=True, theme=None)

        with st.container(border=True):
            fc1, fc2 = st.columns([2.2, 1.0])
            with fc1:
                q_rule = st.text_input("Cari produk dalam aturan:", placeholder="Contoh: whole milk, yogurt, sausage...", label_visibility="collapsed")
            with fc2:
                only_act = st.checkbox("Hanya aturan aktif di HP", value=False)
            rv = live["triggered_rules"].copy() if only_act else final_rules.copy()
            if q_rule.strip():
                qq = q_rule.strip().lower()
                rv = rv[rv["antecedents_str"].str.contains(qq, regex=False) | rv["consequents_str"].str.contains(qq, regex=False)]
            rv_show = rv[["antecedents_str", "consequents_str", "n_trx", "support", "confidence", "lift"]].head(20).copy()
            rv_show.columns = ["Jika Membeli", "Maka Membeli", "Trx", "Support", "Confidence", "Lift"]
            st.dataframe(rv_show.round(4), use_container_width=True, hide_index=True, height=245)

    # -------------------------------------------------------------------------
    # MENU 4: EVALUASI MODEL & PENJELASAN REKOMENDASI LIVE
    # -------------------------------------------------------------------------
    elif active_menu == "Evaluasi":
        st.markdown(
            f"""
        <div class="page-kicker">Metode 3 · Hybrid Recommender &amp; Validasi Hold-Out</div>
        <div class="page-title">Evaluasi Model &amp; Bedah Rekomendasi Live</div>
        <div class="page-sub">
            Perbandingan objektif pada data uji (leave-last-basket-out) serta penjelasan skor produk yang tampil di aplikasi HP <b>Member #{active_member}</b>.
        </div>
        """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            if xai_recs:
                xd = pd.DataFrame(xai_recs)
                xd["Item"] = xd["item"].str.title()
                fig_x = go.Figure()
                fig_x.add_trace(go.Bar(y=xd["Item"][::-1], x=(xd["cf"] * ALPHA)[::-1], name=f"Item-kNN CF (α={ALPHA:.1f})", orientation="h", marker_color=NAVY))
                fig_x.add_trace(go.Bar(y=xd["Item"][::-1], x=(xd["ar"] * (1 - ALPHA))[::-1], name=f"FP-Growth AR ({1-ALPHA:.1f})", orientation="h", marker_color=BLIBLI_BLUE))
                if sum(search_history.values()) > 0:
                    fig_x.add_trace(go.Bar(y=xd["Item"][::-1], x=(xd["search"] * 0.28)[::-1], name="Sinyal Pencarian HP", orientation="h", marker_color=BLIBLI_SKY))
                fig_x.update_layout(
                    template="plotly_white",
                    barmode="stack",
                    title=dict(text=f"Kontribusi Skor Live untuk Rekomendasi di HP (Member #{active_member})", font=dict(size=13.5, color="#0F172A")),
                    height=275,
                    margin=dict(l=8, r=15, t=42, b=10),
                    xaxis_title="Skor Komponen",
                    yaxis_title="",
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    font=dict(color="#334155", size=11),
                    legend=dict(orientation="h", y=1.04, x=0),
                )
                st.plotly_chart(fig_x, use_container_width=True, theme=None)

        e1, e2 = st.columns(2, gap="medium")
        with e1:
            with st.container(border=True):
                te_s = rec["test_evaluation"].sort_values("Tail_NDCG10", ascending=True)
                bar_cols = [BLIBLI_BLUE if ("Hybrid" in m or "Item-kNN" in m) else "#94A3B8" for m in te_s["Model"]]
                fig_ev = go.Figure(
                    go.Bar(
                        x=te_s["Tail_NDCG10"],
                        y=te_s["Model"],
                        orientation="h",
                        marker_color=bar_cols,
                        text=te_s["Tail_NDCG10"].round(4),
                        textposition="outside",
                    )
                )
                fig_ev.update_layout(
                    template="plotly_white",
                    title=dict(text="Long-Tail Discovery NDCG@10 (Test)", font=dict(size=13.5, color="#0F172A")),
                    height=265,
                    margin=dict(l=8, r=36, t=40, b=10),
                    xaxis=dict(title="NDCG@10", range=[0, te_s["Tail_NDCG10"].max() * 1.24]),
                    yaxis_title="",
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    font=dict(color="#334155", size=11),
                )
                st.plotly_chart(fig_ev, use_container_width=True, theme=None)

        with e2:
            with st.container(border=True):
                at = rec["alpha_tuning"]
                fig_al = px.line(at, x="alpha", y="Tail_NDCG10", markers=True, color_discrete_sequence=[BLIBLI_BLUE])
                fig_al.add_vline(x=ALPHA, line_dash="dash", line_color=NAVY)
                fig_al.update_layout(
                    template="plotly_white",
                    title=dict(text=f"Sensitivitas Bobot Hybrid α (Optimal = {ALPHA:.1f})", font=dict(size=13.5, color="#0F172A")),
                    height=265,
                    margin=dict(l=8, r=15, t=40, b=10),
                    xaxis_title="Bobot CF (α)",
                    yaxis_title="Validation NDCG@10",
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    font=dict(color="#334155", size=11),
                )
                st.plotly_chart(fig_al, use_container_width=True, theme=None)

        with st.container(border=True):
            st.markdown('<div class="card-hdr">Tabel Evaluasi Lengkap (Data Uji Hold-Out)</div>', unsafe_allow_html=True)
            st.dataframe(
                rec["test_evaluation"][["Model", "All_New_HitRate10", "All_New_NDCG10", "Tail_HitRate10", "Tail_NDCG10", "Tail_Coverage"]].round(4),
                use_container_width=True,
                hide_index=True,
            )

    # -------------------------------------------------------------------------
    # MENU 5: DATA & UNDUH FILE (SIAP PUBLISH GITHUB, STREAMLIT, PAPER WORD)
    # -------------------------------------------------------------------------
    else:
        st.markdown(
            """
        <div class="page-kicker">Ekspor &amp; Publikasi Proyek Akhir</div>
        <div class="page-title">Data Bersih, Paper BAREKENG &amp; Paket Deploy</div>
        <div class="page-sub">
            Unduh seluruh luaran proyek akhir secara langsung — termasuk paket ZIP siap unggah ke GitHub dan Streamlit Community Cloud.
        </div>
        """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown('<div class="card-hdr">1. Paket Deploy Dashboard (GitHub &amp; Streamlit Cloud)</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Berisi app.py, config.toml, requirements.txt, src/analysis_engine.py, dan data/Groceries_dataset.csv.</div>', unsafe_allow_html=True)
            st.download_button(
                label="⬇️  Unduh Paket Deploy Streamlit (.zip)",
                data=build_deploy_zip_bytes(),
                file_name="BliMart_Streamlit_Deploy.zip",
                mime="application/zip",
                type="primary",
                use_container_width=True,
            )

        d1, d2 = st.columns(2, gap="medium")
        with d1:
            with st.container(border=True):
                st.markdown('<div class="card-hdr">2. Artikel BAREKENG (Word)</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-sub">16 halaman, 37 referensi terverifikasi.</div>', unsafe_allow_html=True)
                paper_path = PROJECT_ROOT / "output" / "Paper_BAREKENG_Groceries_Recommender.docx"
                if paper_path.exists():
                    with open(paper_path, "rb") as f:
                        st.download_button(
                            "📄  Unduh Paper BAREKENG (.docx)",
                            data=f.read(),
                            file_name="Paper_BAREKENG_Groceries_Recommender.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            use_container_width=True,
                        )
        with d2:
            with st.container(border=True):
                st.markdown('<div class="card-hdr">3. Dataset Bersih (Excel)</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-sub">7 sheet lengkap hasil cleaning &amp; model.</div>', unsafe_allow_html=True)
                excel_path = PROJECT_ROOT / "output" / "Groceries_Dataset_Clean.xlsx"
                if excel_path.exists():
                    with open(excel_path, "rb") as f:
                        st.download_button(
                            "📊  Unduh Dataset Bersih (.xlsx)",
                            data=f.read(),
                            file_name="Groceries_Dataset_Clean.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True,
                        )

        d3, d4 = st.columns(2, gap="medium")
        with d3:
            with st.container(border=True):
                st.markdown('<div class="card-hdr">4. Syntax &amp; Output Notebook</div>', unsafe_allow_html=True)
                nb_path = PROJECT_ROOT / "notebooks" / "Analisis_Groceries_Clustering_AR_Hybrid.ipynb"
                if nb_path.exists():
                    with open(nb_path, "rb") as f:
                        st.download_button(
                            "📓  Unduh Notebook (.ipynb)",
                            data=f.read(),
                            file_name="Analisis_Groceries_Clustering_AR_Hybrid.ipynb",
                            mime="application/x-ipynb+json",
                            use_container_width=True,
                        )
        with d4:
            with st.container(border=True):
                st.markdown('<div class="card-hdr">5. Laporan Output HTML</div>', unsafe_allow_html=True)
                html_path = PROJECT_ROOT / "output" / "Analisis_Groceries_Output.html"
                if html_path.exists():
                    with open(html_path, "rb") as f:
                        st.download_button(
                            "🌐  Unduh Laporan HTML (.html)",
                            data=f.read(),
                            file_name="Analisis_Groceries_Output.html",
                            mime="text/html",
                            use_container_width=True,
                        )

        with st.container(border=True):
            st.markdown('<div class="card-hdr">Pratinjau Dataset Bersih (100 baris pertama)</div>', unsafe_allow_html=True)
            st.dataframe(df[["transaction_id", "member", "date", "item", "category"]].head(100), use_container_width=True, hide_index=True, height=230)


# =============================================================================
# RIGHT PANEL: PURE CONSUMER SHOPPING APP — "BliMart" (ZERO STATS JARGON!)
# =============================================================================
with phone_col:
    with st.container(key="blimart_phone", border=True):
        # Status bar
        st.markdown(
            """
        <div class="ph-status">
            <span>9:41</span>
            <div class="ph-island"></div>
            <span>5G 📶</span>
        </div>
        """,
            unsafe_allow_html=True,
        )

        # Clean Blibli Blue App Bar
        st.markdown(
            f"""
        <div class="ph-appbar">
            <div class="ph-appbar-row">
                <span class="ph-brand">BliMart</span>
                <span class="ph-cart-pill">🛒 {len(cart)}</span>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        # Clean Search Bar
        sc1, sc2 = st.columns([3.4, 1.1])
        with sc1:
            q_typed = st.text_input(
                "Cari produk",
                value=st.session_state["active_search"],
                placeholder="Cari susu, roti, buah, kopi...",
                label_visibility="collapsed",
                key="ph_search_box",
            )
        with sc2:
            if st.button("Cari", type="primary", use_container_width=True, key="ph_search_go"):
                if q_typed.strip():
                    record_search(q_typed)
                    st.rerun()

        # Clean 4-Tab Navigation inside Smartphone
        pt = st.session_state["phone_tab"]
        n1, n2, n3, n4 = st.columns(4)
        with n1:
            if st.button("Beranda", type="primary" if pt == "beranda" else "secondary", use_container_width=True, key="pnav_home"):
                st.session_state["phone_tab"] = "beranda"
                st.rerun()
        with n2:
            if st.button("Cari", type="primary" if pt == "cari" else "secondary", use_container_width=True, key="pnav_cari"):
                st.session_state["phone_tab"] = "cari"
                st.rerun()
        with n3:
            if st.button(f"Troli ({len(cart)})", type="primary" if pt == "troli" else "secondary", use_container_width=True, key="pnav_cart"):
                st.session_state["phone_tab"] = "troli"
                st.rerun()
        with n4:
            if st.button("Akun", type="primary" if pt == "akun" else "secondary", use_container_width=True, key="pnav_akun"):
                st.session_state["phone_tab"] = "akun"
                st.rerun()

        # Scrollable Mobile Viewport
        with st.container(height=600, border=False):
            # -----------------------------------------------------------------
            # PHONE TAB 1: BERANDA (PURE CONSUMER FYP)
            # -----------------------------------------------------------------
            if pt == "beranda":
                st.markdown(
                    f"""
                <div class="ph-welcome">
                    <div style="display:flex;align-items:center;justify-content:space-between;">
                        <span style="font-size:13px;font-weight:800;color:#0F172A;">Halo, Member #{active_member}</span>
                        <span style="background:{tier_info['pill_bg']};color:{tier_info['pill_fg']};font-size:10px;font-weight:700;padding:2px 8px;border-radius:999px;">
                            {tier_info['tier']}
                        </span>
                    </div>
                    <div style="font-size:11px;color:#64748B;margin-top:4px;">{tier_info['greeting']}</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

                # Category Filter
                cats = ["Semua", "Dairy & Eggs", "Fruits & Vegetables", "Bakery & Pastry", "Meat & Seafood", "Beverages", "Snacks & Sweets"]
                sel_cat = st.selectbox(
                    "Kategori",
                    options=cats,
                    index=cats.index(st.session_state["phone_category"]),
                    format_func=lambda c: f"Kategori: {CAT_ID[c]}",
                    label_visibility="collapsed",
                    key="ph_cat_sel",
                )
                if sel_cat != st.session_state["phone_category"]:
                    st.session_state["phone_category"] = sel_cat
                    st.rerun()

                # A. Adaptive Search-Driven Section (appears automatically after searches!)
                if search_history:
                    top_kw, _ = sorted(search_history.items(), key=lambda x: -x[1])[0]
                    st.markdown(
                        f"""
                    <div class="ph-sec-hdr">
                        <span class="ph-sec-title">Dari Pencarianmu "{escape(top_kw)}"</span>
                        <span class="ph-sec-link">Pilihanmu</span>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )
                    m_freq = member_df["item"].value_counts()
                    matched_kw = [it for it in all_items if top_kw in it]
                    assoc_kw = live["search_rules"]["cons"].drop_duplicates().head(4).tolist() if len(live["search_rules"]) else []
                    cands = list(dict.fromkeys(matched_kw + assoc_kw))
                    cands.sort(key=lambda it: (int(m_freq.get(it, 0)), live["s_search"][item_to_idx[it]]), reverse=True)
                    gc1, gc2 = st.columns(2)
                    for idx_s, it in enumerate(cands[:4]):
                        cnt_b = int(m_freq.get(it, 0))
                        tag_t = "Sering dibeli" if cnt_b > 0 else "Terkait"
                        sub_txt = f"Dibeli {cnt_b}× sebelumnya" if cnt_b > 0 else "Pelengkap cocok"
                        with (gc1 if idx_s % 2 == 0 else gc2):
                            render_pcard(map_emoji(it), it.title(), sub_txt, tag=tag_t)
                            in_c = it in cart
                            if st.button("Di Troli" if in_c else "Tambah", key=f"ps_{idx_s}_{it}", disabled=in_c, type="secondary" if in_c else "primary", use_container_width=True):
                                add_to_cart(it)
                                st.rerun()

                # B. BELI LAGI (Customer's frequently purchased real items)
                st.markdown(
                    """
                <div class="ph-sec-hdr">
                    <span class="ph-sec-title">Beli Lagi</span>
                    <span class="ph-sec-link">Favoritmu</span>
                </div>
                """,
                    unsafe_allow_html=True,
                )
                freq_items = member_df["item"].value_counts()
                if st.session_state["phone_category"] != "Semua":
                    freq_items = freq_items[[map_category(i) == st.session_state["phone_category"] for i in freq_items.index]]
                last_dt = member_df.groupby("item")["date"].max()

                if len(freq_items) == 0:
                    st.caption("Belum ada pembelian di kategori ini.")
                else:
                    fc1, fc2 = st.columns(2)
                    for idx_f, (it, cnt) in enumerate(freq_items.head(4).items()):
                        d_txt = last_dt[it].strftime("%d %b %Y")
                        with (fc1 if idx_f % 2 == 0 else fc2):
                            render_pcard(map_emoji(it), it.title(), f"Terakhir {d_txt}", tag=f"{int(cnt)}× dibeli")
                            in_c = it in cart
                            if st.button("Di Troli" if in_c else "Beli Lagi", key=f"pf_{idx_f}_{it}", disabled=in_c, type="secondary" if in_c else "primary", use_container_width=True):
                                add_to_cart(it)
                                st.rerun()

                # C. REKOMENDASI UNTUKMU (Clean consumer FYP — ZERO stats!)
                st.markdown(
                    """
                <div class="ph-sec-hdr">
                    <span class="ph-sec-title">Rekomendasi Untukmu</span>
                    <span class="ph-sec-link">Pilihan Hari Ini</span>
                </div>
                """,
                    unsafe_allow_html=True,
                )
                if not fyp_recs:
                    st.caption("Semua produk di kategori ini sudah ada di daftar belanjamu.")
                else:
                    rc1, rc2 = st.columns(2)
                    for idx_r, r_it in enumerate(fyp_recs[:6]):
                        it = r_it["item"]
                        with (rc1 if idx_r % 2 == 0 else rc2):
                            render_pcard(r_it["emoji"], it.title(), r_it["consumer_sub"])
                            in_c = it in cart
                            if st.button("Di Troli" if in_c else "Tambah", key=f"pr_{idx_r}_{it}", disabled=in_c, type="secondary" if in_c else "primary", use_container_width=True):
                                add_to_cart(it)
                                st.rerun()

                # D. PAKET HEMAT (Pure Consumer Combos — ZERO Lift/Support/Conf!)
                st.markdown(
                    """
                <div class="ph-sec-hdr">
                    <span class="ph-sec-title">Paket Belanja Populer</span>
                    <span class="ph-sec-link">Lebih Praktis</span>
                </div>
                """,
                    unsafe_allow_html=True,
                )
                bundles = get_consumer_bundles(active_member, cart, top_n=2)
                for b_i, brow in bundles.iterrows():
                    b_items = sorted(brow["bundle_set"])
                    icons = " + ".join(map_emoji(x) for x in b_items)
                    names = " + ".join(x.title() for x in b_items)
                    st.markdown(
                        f"""
                    <div class="pcombo">
                        <div style="font-size:18px;">{icons}</div>
                        <div style="font-size:12px;font-weight:700;color:#0F172A;margin:3px 0 2px 0;">{escape(names)}</div>
                        <div style="font-size:10.5px;color:#64748B;">Sering dibeli bersamaan oleh pelanggan</div>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )
                    if st.button("Tambah Paket", key=f"pb_{b_i}", use_container_width=True):
                        add_bundle(b_items)
                        st.rerun()

            # -----------------------------------------------------------------
            # PHONE TAB 2: CARI (PURE CONSUMER SMART SEARCH)
            # -----------------------------------------------------------------
            elif pt == "cari":
                st.markdown('<div class="ph-sec-title" style="margin-top:4px;">Pencarian Populer</div>', unsafe_allow_html=True)
                q1, q2, q3, q4 = st.columns(4)
                for col_q, kw in zip([q1, q2, q3, q4], ["milk", "yogurt", "sausage", "fruit"]):
                    with col_q:
                        if st.button(kw.title(), key=f"pqk_{kw}", use_container_width=True):
                            record_search(kw)
                            st.rerun()

                if search_history:
                    st.markdown('<div class="ph-sec-title" style="margin:6px 0 4px 0;">Terakhir Dicari</div>', unsafe_allow_html=True)
                    chips = "".join(f"<span class='ph-chip'>{escape(k)}</span>" for k in sorted(search_history, key=lambda x: -search_history[x]))
                    st.markdown(f"<div>{chips}</div>", unsafe_allow_html=True)
                    if st.button("Hapus Riwayat", key="pclr_s", use_container_width=True):
                        st.session_state["search_history"] = {}
                        st.session_state["active_search"] = ""
                        st.rerun()

                q_now = st.session_state["active_search"].strip().lower()
                if q_now:
                    m_freq = member_df["item"].value_counts()
                    matched = [it for it in all_items if q_now in it]
                    matched.sort(key=lambda it: (int(m_freq.get(it, 0)), live["live_discovery"][item_to_idx[it]]), reverse=True)
                    st.markdown(f'<div class="ph-sec-title" style="margin:6px 0 4px 0;">Hasil "{escape(q_now)}" ({len(matched)})</div>', unsafe_allow_html=True)
                    if not matched:
                        st.caption("Produk tidak ditemukan. Coba kata kunci lain.")
                    else:
                        mc1, mc2 = st.columns(2)
                        for idx_m, it in enumerate(matched[:6]):
                            cnt_m = int(m_freq.get(it, 0))
                            tag_t = f"{cnt_m}× dibeli" if cnt_m > 0 else ""
                            sub_h = "Sering kamu beli" if cnt_m > 0 else CAT_ID.get(map_category(it), "Kebutuhan Harian")
                            with (mc1 if idx_m % 2 == 0 else mc2):
                                render_pcard(map_emoji(it), it.title(), sub_h, tag=tag_t)
                                in_c = it in cart
                                if st.button("Di Troli" if in_c else "Tambah", key=f"psr_{idx_m}_{it}", disabled=in_c, type="secondary" if in_c else "primary", use_container_width=True):
                                    add_to_cart(it)
                                    st.rerun()

                        comp_rules = get_matched_rules(set(matched), exclude_ctx=True).drop_duplicates("cons").head(4)
                        if len(comp_rules):
                            st.markdown('<div class="ph-sec-title" style="margin:8px 0 4px 0;">Pelengkap yang Cocok</div>', unsafe_allow_html=True)
                            ac1, ac2 = st.columns(2)
                            for idx_a, (_, ar_r) in enumerate(comp_rules.iterrows()):
                                cit = ar_r["cons"]
                                with (ac1 if idx_a % 2 == 0 else ac2):
                                    render_pcard(map_emoji(cit), cit.title(), f"Cocok dengan {ar_r['antecedents_str'].split(' + ')[0].title()}")
                                    in_c = cit in cart
                                    if st.button("Di Troli" if in_c else "Tambah", key=f"psa_{idx_a}_{cit}", disabled=in_c, type="secondary" if in_c else "primary", use_container_width=True):
                                        add_to_cart(cit)
                                        st.rerun()
                else:
                    st.caption("Ketik nama barang di kolom pencarian atas atau pilih kata kunci cepat di atas.")

            # -----------------------------------------------------------------
            # PHONE TAB 3: TROLI / KERANJANG (PURE CONSUMER CART & CROSS-SELL)
            # -----------------------------------------------------------------
            elif pt == "troli":
                st.markdown(f'<div class="ph-sec-title" style="margin-top:4px;">Troli Belanja ({len(cart)})</div>', unsafe_allow_html=True)
                if st.session_state["checkout_msg"]:
                    st.success(st.session_state["checkout_msg"])
                if not cart:
                    st.caption("Trolimu masih kosong. Tambahkan produk dari Beranda atau Cari.")
                else:
                    for idx_c, it in enumerate(cart):
                        cc1, cc2 = st.columns([3.3, 1.0])
                        with cc1:
                            st.markdown(
                                f"<div style='background:#fff;border:1px solid #E6ECF2;border-radius:9px;padding:7px 10px;font-size:12px;font-weight:600;color:#0F172A;'>{map_emoji(it)} &nbsp;{escape(it.title())}</div>",
                                unsafe_allow_html=True,
                            )
                        with cc2:
                            if st.button("Hapus", key=f"prm_{idx_c}_{it}", use_container_width=True):
                                remove_from_cart(it)
                                st.rerun()

                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Kosongkan", key="pclr_c", use_container_width=True):
                            st.session_state["cart"] = []
                            st.rerun()
                    with b2:
                        if st.button("Checkout", type="primary", key="pco", use_container_width=True):
                            n_it = len(cart)
                            st.session_state["cart"] = []
                            st.session_state["checkout_msg"] = f"Pesanan {n_it} produk berhasil dicatat!"
                            st.rerun()

                    c_rules = live["cart_rules"].drop_duplicates("cons").head(4)
                    if len(c_rules):
                        st.markdown('<div class="ph-sec-title" style="margin:10px 0 4px 0;">Lengkapi Belanjamu</div>', unsafe_allow_html=True)
                        xc1, xc2 = st.columns(2)
                        for idx_x, (_, cr) in enumerate(c_rules.iterrows()):
                            cit = cr["cons"]
                            ante_n = cr["antecedents_str"].split(" + ")[0].title()
                            with (xc1 if idx_x % 2 == 0 else xc2):
                                render_pcard(map_emoji(cit), cit.title(), f"Sering dibeli bersama {ante_n}")
                                if st.button("Tambah", key=f"pxa_{idx_x}_{cit}", type="primary", use_container_width=True):
                                    add_to_cart(cit)
                                    st.rerun()

            # -----------------------------------------------------------------
            # PHONE TAB 4: AKUN (PURE CONSUMER PROFILE — ZERO RFM/STATS TERMS!)
            # -----------------------------------------------------------------
            else:
                st.markdown(
                    f"""
                <div class="ph-welcome" style="padding:12px;">
                    <div style="font-size:15px;font-weight:800;color:#0F172A;">Member #{active_member}</div>
                    <div style="margin:5px 0 10px 0;">
                        <span style="background:{tier_info['pill_bg']};color:{tier_info['pill_fg']};font-size:10.5px;font-weight:700;padding:3px 10px;border-radius:999px;">
                            {tier_info['tier']}
                        </span>
                    </div>
                    <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:8px;text-align:center;">
                        <div style="background:#F8FAFC;border-radius:8px;padding:8px;">
                            <div style="font-size:16px;font-weight:800;color:#0095DA;">{int(member_rfm['Frequency'])}</div>
                            <div style="font-size:10.5px;color:#64748B;">Total Pesanan</div>
                        </div>
                        <div style="background:#F8FAFC;border-radius:8px;padding:8px;">
                            <div style="font-size:16px;font-weight:800;color:#0F172A;">{int(member_rfm['Monetary'])}</div>
                            <div style="font-size:10.5px;color:#64748B;">Produk Dibeli</div>
                        </div>
                    </div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

                st.markdown('<div class="ph-sec-title" style="margin:8px 0 4px 0;">Riwayat Pesanan Terakhir</div>', unsafe_allow_html=True)
                hist_baskets = (
                    member_df.groupby("date")["item"]
                    .apply(lambda x: ", ".join(i.title() for i in sorted(x)))
                    .sort_index(ascending=False)
                    .head(5)
                )
                for dt, items_str in hist_baskets.items():
                    st.markdown(
                        f"""
                    <div style="background:#FFFFFF;border:1px solid #E6ECF2;border-radius:10px;padding:8px 10px;margin-bottom:6px;">
                        <div style="font-size:10.5px;font-weight:700;color:#0095DA;">{dt.strftime('%d %b %Y')}</div>
                        <div style="font-size:11.5px;color:#334155;margin-top:2px;">{escape(items_str)}</div>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )

        st.markdown('<div class="ph-homebar"></div>', unsafe_allow_html=True)
