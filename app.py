"""
🌱 EcoVision AI Dashboard — Web Version
Built with Streamlit. Just open the link, no installation needed!

This is the EXACT same AI as the desktop version:
 • Loads 8 weeks of food waste data
 • Uses linear regression (np.polyfit) to learn patterns
 • Predicts next week's waste

If you're a kid reading this for the first time:
 • Don't worry about the code — just run it!
 • The interesting AI part is in the WastePredictor class below.
"""

import streamlit as st
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

# ─────────────────────── PAGE SETUP ───────────────────────
st.set_page_config(
    page_title="🌱 EcoVision AI Dashboard",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS — bright eco theme matching the desktop app
st.markdown("""
<style>
    .main { background-color: #f0f7ee; }
    .stApp { background-color: #f0f7ee; }
    h1 { color: #2d6a4f; text-align: center; }
    h2 { color: #2d6a4f; }
    h3 { color: #40916c; }
    .stButton button {
        background-color: #52b788;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        border: none;
        padding: 10px 20px;
    }
    .stButton button:hover {
        background-color: #40916c;
        color: white;
    }
    .metric-card {
        background: white;
        padding: 16px;
        border-radius: 12px;
        border: 1px solid #b7e4c7;
        text-align: center;
    }
    .day-card {
        background: white;
        padding: 12px;
        border-radius: 12px;
        border: 1px solid #b7e4c7;
        text-align: center;
        margin-bottom: 8px;
    }
    .header-banner {
        background: linear-gradient(135deg, #2d6a4f 0%, #40916c 100%);
        padding: 24px;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 24px;
    }
    .header-banner h1 { color: white !important; margin: 0; }
    .header-banner p { color: #b7e4c7 !important; margin-top: 8px; font-style: italic; }
    .tip-box {
        background: #e8f5e9;
        padding: 16px;
        border-radius: 12px;
        border: 1px solid #b7e4c7;
        margin: 16px 0;
    }
    .forecast-box {
        background: #f3e8ff;
        padding: 16px;
        border-radius: 12px;
        border: 1px solid #d8b4fe;
        margin: 16px 0;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────── COLORS ───────────────────────
ACCENT_1 = "#52b788"
ACCENT_2 = "#74c69d"
AMBER = "#f4a261"
RED_SOFT = "#e76f51"
GREEN_SOFT = "#40916c"
TEXT_DARK = "#1b4332"
TEXT_MID = "#495057"
PREDICT_COL = "#8338ec"
BG_CARD = "#ffffff"

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
DAY_SHORT = ["Mon", "Tue", "Wed", "Thu", "Fri"]
MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

# ─────────────────────── DATA ───────────────────────
# Same fixed dataset as desktop version — patterns the AI can learn:
#  • Friday is pizza day (highest ~5.3 kg)
#  • Tuesday is healthy day (lowest ~3.4 kg)
#  • Slight upward trend over 8 weeks
WEEKLY_DATA = [
    [3.9, 3.0, 3.9, 4.0, 5.2],   # 8 weeks ago
    [3.6, 3.7, 3.6, 4.4, 4.9],
    [4.1, 3.0, 3.8, 4.1, 5.5],
    [3.9, 3.6, 3.4, 4.6, 5.3],
    [4.3, 3.4, 4.1, 4.1, 5.5],
    [3.9, 3.8, 3.8, 4.8, 5.1],
    [4.3, 3.3, 4.2, 4.6, 5.3],
    [4.6, 3.4, 4.3, 4.5, 5.7],   # last completed week
]
CURRENT_WEEK_PARTIAL = [4.1, 3.7, 4.3, 4.4, 5.6]

def generate_base_data():
    """Map fixed values to real weekday dates. Mon->Mon, Fri->Fri always."""
    data = {}
    today = datetime.now().date()
    today_wd = today.weekday()

    if today_wd < 5:
        this_monday = today - timedelta(days=today_wd)
    else:
        this_monday = today - timedelta(days=today_wd)

    for weeks_back, week_values in enumerate(reversed(WEEKLY_DATA), start=1):
        monday = this_monday - timedelta(weeks=weeks_back)
        for offset, val in enumerate(week_values):
            d = monday + timedelta(days=offset)
            data[d] = val

    if today_wd < 5:
        for offset in range(today_wd + 1):
            d = this_monday + timedelta(days=offset)
            data[d] = CURRENT_WEEK_PARTIAL[offset]
    return data

# Initialize session state (persists across reruns)
if "base_data" not in st.session_state:
    st.session_state.base_data = generate_base_data()
if "overrides" not in st.session_state:
    st.session_state.overrides = {}
if "view" not in st.session_state:
    st.session_state.view = "history"
if "week_offset" not in st.session_state:
    st.session_state.week_offset = 0

def get_val(date):
    if date in st.session_state.overrides:
        return st.session_state.overrides[date]
    return st.session_state.base_data.get(date)

def week_dates(offset=0):
    today = datetime.now().date()
    wd = today.weekday()
    monday = today - timedelta(days=wd) + timedelta(weeks=offset)
    return [monday + timedelta(days=i) for i in range(5)]

def next_week_dates():
    today = datetime.now().date()
    wd = today.weekday()
    next_monday = today - timedelta(days=wd) + timedelta(weeks=1)
    return [next_monday + timedelta(days=i) for i in range(5)]

def fmt_date(d):
    return f"{d.day} {MONTHS[d.month-1]}"

def day_icon(val):
    if val is None: return "❓"
    if val < 3.5: return "🌿"
    if val > 4.5: return "🪣"
    return "♻️"

def badge_info(val):
    if val is None:
        return "❓ No data", "#888888"
    if val < 3.5:
        return "🌿 Less waste!", GREEN_SOFT
    if val > 4.5:
        return "🪣 Lots of waste", RED_SOFT
    return "♻️ About right", AMBER

# ═══════════════════════ AI MODEL ═══════════════════════════
class WastePredictor:
    """
    🤖 THE AI BRAIN — learns from data and predicts the future.

    HOW IT WORKS (explain this to judges!):
    1. Collect all days we have data for (~42 days).
    2. Turn each date into a number (day 1, day 2, day 3...).
    3. The computer DRAWS THE BEST LINE through all the dots —
       this is called LINEAR REGRESSION. It LEARNS slope+intercept.
    4. To predict the future: follow the line forward!

    This is REAL Machine Learning:
     • The model LEARNS from data (not hardcoded)
     • It predicts dates it has never seen before
     • It retrains automatically when data changes
    """

    def __init__(self):
        self.slope = 0.0
        self.intercept = 4.0
        self.start_date = None
        self.trained = False
        self.training_size = 0
        self.avg = 4.0

    def train(self):
        base = st.session_state.base_data
        overrides = st.session_state.overrides
        all_dates = sorted(set(list(base.keys()) + list(overrides.keys())))
        pairs = [(d, get_val(d)) for d in all_dates if get_val(d) is not None]

        if len(pairs) < 2:
            self.trained = False
            return

        self.start_date = pairs[0][0]
        X = np.array([(d - self.start_date).days for d, _ in pairs], dtype=float)
        y = np.array([v for _, v in pairs], dtype=float)

        # 🧠 THE AI LEARNS HERE — finds best line through all data points
        self.slope, self.intercept = np.polyfit(X, y, 1)
        self.avg = float(y.mean())
        self.training_size = len(pairs)
        self.trained = True

    def predict(self, date):
        if not self.trained or self.start_date is None:
            return self.avg
        x = (date - self.start_date).days
        pred = self.slope * x + self.intercept
        return max(0.5, min(10.0, pred))


# ═══════════════════════ HEADER ═══════════════════════════
st.markdown("""
<div class="header-banner">
    <h1>🌱 EcoVision AI Dashboard 🌱</h1>
    <p>Track food waste and let AI predict next week!</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════ VIEW TOGGLE ═══════════════════════════
col1, col2, col3 = st.columns([1, 1, 3])
with col1:
    if st.button("📊 Past Weeks", use_container_width=True, type="primary" if st.session_state.view == "history" else "secondary"):
        st.session_state.view = "history"
        st.rerun()
with col2:
    if st.button("🤖 AI Forecast", use_container_width=True, type="primary" if st.session_state.view == "forecast" else "secondary"):
        st.session_state.view = "forecast"
        st.rerun()

st.markdown("---")

# Train the AI model on current data
model = WastePredictor()
model.train()

# ═══════════════════════ HISTORY VIEW ═══════════════════════════
def render_history():
    # Week navigation
    nav1, nav2, nav3 = st.columns([1, 3, 1])
    with nav1:
        if st.button("← Back", disabled=(st.session_state.week_offset <= -8), use_container_width=True):
            st.session_state.week_offset -= 1
            st.rerun()
    with nav3:
        if st.button("Next →", disabled=(st.session_state.week_offset >= 0), use_container_width=True):
            st.session_state.week_offset += 1
            st.rerun()

    dates = week_dates(st.session_state.week_offset)
    today = datetime.now().date()
    values = [get_val(d) for d in dates]

    with nav2:
        st.markdown(
            f"<h3 style='text-align:center;margin-top:8px;'>"
            f"{fmt_date(dates[0])} – {fmt_date(dates[4])}</h3>",
            unsafe_allow_html=True
        )

    # ── Chart ──
    fig, ax = plt.subplots(figsize=(10, 3), facecolor=BG_CARD)
    ax.set_facecolor("#f8fdf9")

    bar_colors = []
    for i, d in enumerate(dates):
        if d in st.session_state.overrides:
            bar_colors.append(AMBER)
        elif values[i] is not None and values[i] < 3.5:
            bar_colors.append(ACCENT_1)
        elif values[i] is not None and values[i] > 4.5:
            bar_colors.append(RED_SOFT)
        else:
            bar_colors.append(ACCENT_2)

    yvals = [v if v is not None else 0 for v in values]
    bars = ax.bar(DAY_SHORT, yvals, color=bar_colors, width=0.55,
                  edgecolor="#ffffff", linewidth=0.8)

    for bar, val in zip(bars, values):
        if val is not None:
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.12,
                    f"{val:.1f} kg",
                    ha="center", va="bottom",
                    fontsize=10, color=TEXT_DARK, fontweight="bold")

    ax.set_ylim(0, 7.5)
    ax.set_ylabel("kg", fontsize=10, color=TEXT_MID)
    ax.tick_params(axis="x", colors=TEXT_MID, labelsize=11)
    ax.tick_params(axis="y", colors=TEXT_MID, labelsize=9)
    ax.yaxis.grid(True, color="#e0e0e0", linestyle=":", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_edgecolor("#d8f3dc")
    fig.tight_layout(pad=0.6)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # ── Day cards (editable) ──
    st.markdown("### 📅 Daily Details")
    day_cols = st.columns(5)
    for i, (d, val) in enumerate(zip(dates, values)):
        with day_cols[i]:
            is_future = d > today
            is_edited = d in st.session_state.overrides
            badge_txt, badge_col = badge_info(val)

            st.markdown(f"""
            <div class="day-card">
                <div style="font-weight:bold;font-size:13px;color:{TEXT_MID};">{DAY_NAMES[i]}</div>
                <div style="font-size:11px;color:{TEXT_MID};">{fmt_date(d)}</div>
                <div style="font-size:32px;margin:6px 0;">{day_icon(val)}</div>
                <div style="font-size:18px;font-weight:bold;color:{TEXT_DARK};">
                    {f'{val:.1f} kg' if val is not None else '— kg'}
                </div>
                <div style="background:{badge_col};color:white;padding:3px 8px;
                            border-radius:10px;font-size:10px;margin:6px 0;display:inline-block;">
                    {badge_txt}
                </div>
                {f'<div style="font-size:10px;color:{TEXT_MID};font-style:italic;">✏️ edited</div>' if is_edited else ''}
            </div>
            """, unsafe_allow_html=True)

            # Editable input for past days (not future)
            if not is_future:
                new_val = st.number_input(
                    f"kg ({DAY_SHORT[i]})",
                    min_value=0.0, max_value=15.0,
                    value=float(val) if val is not None else 4.0,
                    step=0.1, format="%.1f",
                    key=f"input_{d}_{st.session_state.week_offset}",
                    label_visibility="collapsed"
                )
                btn_col1, btn_col2 = st.columns(2)
                with btn_col1:
                    if st.button("💾", key=f"save_{d}_{st.session_state.week_offset}",
                                 use_container_width=True, help="Save"):
                        st.session_state.overrides[d] = round(new_val, 1)
                        st.rerun()
                with btn_col2:
                    if is_edited:
                        if st.button("↩", key=f"reset_{d}_{st.session_state.week_offset}",
                                     use_container_width=True, help="Reset"):
                            del st.session_state.overrides[d]
                            st.rerun()

    # ── Stats ──
    st.markdown("### 📊 This Week's Stats")
    valid = [v for v in values if v is not None]
    s1, s2, s3 = st.columns(3)
    with s1:
        total_txt = f"{sum(valid):.1f} kg" if valid else "–"
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size:13px;color:{TEXT_MID};">📦 This week total</div>
            <div style="font-size:24px;font-weight:bold;color:{TEXT_DARK};margin-top:6px;">{total_txt}</div>
        </div>
        """, unsafe_allow_html=True)
    with s2:
        min_txt = f"{min(valid):.1f} kg" if valid else "–"
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size:13px;color:{TEXT_MID};">🌿 Best day (lowest)</div>
            <div style="font-size:24px;font-weight:bold;color:{TEXT_DARK};margin-top:6px;">{min_txt}</div>
        </div>
        """, unsafe_allow_html=True)
    with s3:
        max_txt = f"{max(valid):.1f} kg" if valid else "–"
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size:13px;color:{TEXT_MID};">🪣 Most waste day</div>
            <div style="font-size:24px;font-weight:bold;color:{TEXT_DARK};margin-top:6px;">{max_txt}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── AI Suggestion ──
    base = st.session_state.base_data
    all_vals = [get_val(d) for d in base if get_val(d) is not None]
    overall_avg = sum(all_vals)/len(all_vals) if all_vals else 4.0
    week_avg = sum(valid)/len(valid) if valid else None

    if week_avg is None:
        tip = "No data for this week yet. Type a number in the boxes below each day and press 💾 Save!"
    elif week_avg > overall_avg * 1.2:
        tip = (f"Uh oh! This week we made {week_avg:.1f} kg of food waste each day on average — "
               f"that's more than usual ({overall_avg:.1f} kg). Can we try to finish our food next week? 🍱")
    elif week_avg < overall_avg * 0.8:
        tip = (f"Amazing work! 🎉 This week we only made {week_avg:.1f} kg of food waste each day — "
               f"much less than usual ({overall_avg:.1f} kg). Great job finishing your food!")
    else:
        tip = (f"Good job this week! We made about {week_avg:.1f} kg of food waste each day, "
               f"which is normal (usually around {overall_avg:.1f} kg). Keep trying to waste less! 🌍")

    st.markdown(f"""
    <div class="tip-box">
        <div style="font-weight:bold;color:{GREEN_SOFT};margin-bottom:6px;">💡 AI-based Suggestion:</div>
        <div style="color:{TEXT_DARK};">{tip}</div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════ FORECAST VIEW ═══════════════════════════
def render_forecast():
    future = next_week_dates()
    preds = [model.predict(d) for d in future]

    st.markdown(
        f"<h3 style='text-align:center;color:{PREDICT_COL};'>"
        f"🤖 Forecast: {fmt_date(future[0])} – {fmt_date(future[4])}</h3>",
        unsafe_allow_html=True
    )

    # ── Forecast chart ──
    fig, ax = plt.subplots(figsize=(10, 3), facecolor=BG_CARD)
    ax.set_facecolor("#faf5ff")

    bars = ax.bar(DAY_SHORT, preds, color=PREDICT_COL, alpha=0.75,
                  width=0.55, edgecolor="#ffffff", linewidth=0.8, hatch="//")
    for bar, val in zip(bars, preds):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.12,
                f"~{val:.1f} kg",
                ha="center", va="bottom",
                fontsize=10, color=PREDICT_COL, fontweight="bold")

    if model.trained:
        ax.axhline(model.avg, color=TEXT_MID, linestyle="--", linewidth=1, alpha=0.6)
        ax.text(4.4, model.avg + 0.15, f"avg {model.avg:.1f} kg",
                fontsize=9, color=TEXT_MID, ha="right")

    ax.set_ylim(0, 7.5)
    ax.set_ylabel("kg (predicted)", fontsize=10, color=PREDICT_COL)
    ax.set_title("🤖 AI Prediction for Next Week", fontsize=12, color=PREDICT_COL, pad=8)
    ax.tick_params(axis="x", colors=TEXT_MID, labelsize=11)
    ax.tick_params(axis="y", colors=TEXT_MID, labelsize=9)
    ax.yaxis.grid(True, color="#e0e0e0", linestyle=":", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_edgecolor("#e0c3fc")
    fig.tight_layout(pad=0.6)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # ── Forecast day cards ──
    st.markdown("### 🔮 AI Predictions for Each Day")
    day_cols = st.columns(5)
    for i, (d, val) in enumerate(zip(future, preds)):
        with day_cols[i]:
            st.markdown(f"""
            <div class="day-card">
                <div style="font-weight:bold;font-size:13px;color:{TEXT_MID};">{DAY_NAMES[i]}</div>
                <div style="font-size:11px;color:{TEXT_MID};">{fmt_date(d)}</div>
                <div style="font-size:32px;margin:6px 0;">🔮</div>
                <div style="font-size:18px;font-weight:bold;color:{PREDICT_COL};">
                    ~{val:.1f} kg
                </div>
                <div style="background:{PREDICT_COL};color:white;padding:3px 8px;
                            border-radius:10px;font-size:10px;margin:6px 0;display:inline-block;">
                    🤖 AI predicted
                </div>
                <div style="font-size:10px;color:{TEXT_MID};font-style:italic;">
                    (not editable — this is a prediction)
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Forecast stats ──
    st.markdown("### 📊 Model Information")
    if model.trained:
        weekly_change = model.slope * 5
        if abs(weekly_change) < 0.1:
            trend_txt = "Steady 😐"
        elif weekly_change > 0:
            trend_txt = f"↑ +{weekly_change:.2f}/wk"
        else:
            trend_txt = f"↓ {weekly_change:.2f}/wk"

        s1, s2, s3 = st.columns(3)
        for col, label, val in [
            (s1, "🤖 Predicted week total", f"~{sum(preds):.1f} kg"),
            (s2, "📊 Trained on", f"{model.training_size} days"),
            (s3, "📈 Trend", trend_txt),
        ]:
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size:13px;color:{TEXT_MID};">{label}</div>
                    <div style="font-size:20px;font-weight:bold;color:{PREDICT_COL};margin-top:6px;">{val}</div>
                </div>
                """, unsafe_allow_html=True)

    # ── AI explanation ──
    if not model.trained:
        explanation = "The AI needs more data to learn! Save some values in the Past Weeks view first."
    else:
        highest_day = DAY_NAMES[preds.index(max(preds))]
        week_total = sum(preds)
        explanation = (
            f"🔮 Predicted total next week: <b>{week_total:.1f} kg</b><br>"
            f"🍽 Busiest day: <b>{highest_day}</b> — kitchen could prepare a little less"
        )

    st.markdown(f"""
    <div class="forecast-box">
        <div style="font-weight:bold;color:{PREDICT_COL};margin-bottom:6px;">🤖 AI Forecast Explanation:</div>
        <div style="color:{TEXT_DARK};">{explanation}</div>
    </div>
    """, unsafe_allow_html=True)


# Render the appropriate view
if st.session_state.view == "history":
    render_history()
else:
    render_forecast()

# ─────────────────────── FOOTER ───────────────────────
st.markdown("---")
st.markdown(
    f"<p style='text-align:center;color:{TEXT_MID};font-size:12px;'>"
    f"🌱 EcoVision AI — Built with Streamlit | "
    f"AI uses linear regression to predict future food waste 🤖</p>",
    unsafe_allow_html=True
)
