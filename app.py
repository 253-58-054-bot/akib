import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Mobile Financial Services: Student Survey Dashboard", page_icon="💳", layout="wide")

SCORES = ["Ease_of_Use", "Perceived_Security", "Social_Influence", "Information_Literacy", "Satisfaction"]
LABELS = {
    "Ease_of_Use": "Ease of Use", "Perceived_Security": "Perceived Security",
    "Social_Influence": "Social Influence", "Information_Literacy": "Information Literacy",
    "Satisfaction": "Satisfaction", "Usage_Frequency": "Usage Frequency",
    "Provider_Count": "Providers Used", "IL_Band": "Information Literacy Band",
}
FREQ_ORDER = ["Daily", "Weekly", "Monthly", "Occasionally"]


@st.cache_data
def load_data():
    df = pd.read_csv("mfs_survey_bangladesh.csv")
    df["IL_Band"] = pd.cut(df["Information_Literacy"], [0, 4.5, 5.5, 7],
                           labels=["Low (≤ 4.5)", "Medium (4.5–5.5]", "High (> 5.5)"])
    return df


df = load_data()

st.title("Mobile Financial Service Use Among Students in Bangladesh")
st.markdown("Real survey responses from mobile financial service (MFS) users in and around Dhaka. "
            "Scores are averages of 7-point Likert items (1 = strongly disagree, 7 = strongly agree).")
st.caption("Data: Toma, Syed Idrus & Mahmud (2026), *Survey dataset on MFS switching behavior in Bangladesh*, "
           "Mendeley Data, doi:10.17632/hsrjjzj3tx.1, CC BY 4.0.")

# --- Sidebar filters ---------------------------------------------------------------
st.sidebar.header("Filter Respondents")


def multi(label, col, order=None, default=None):
    opts = [o for o in (order or sorted(df[col].dropna().unique())) if o in set(df[col])]
    return st.sidebar.multiselect(label, options=opts, default=default or opts)


sel_occ = multi("Occupation", "Occupation", default=["Student"])
sel_gender = multi("Gender", "Gender")
sel_age = multi("Age Range", "Age_Range", ["18–22", "23–27", "28–32", "Above 32"])
sel_freq = multi("Usage Frequency", "Usage_Frequency", FREQ_ORDER)

f = df[df["Occupation"].isin(sel_occ) & df["Gender"].isin(sel_gender)
       & df["Age_Range"].isin(sel_age) & df["Usage_Frequency"].isin(sel_freq)]

if f.empty:
    st.warning("No respondents match these filters. Widen the selection in the sidebar.")
    st.stop()

# --- KPI cards ---------------------------------------------------------------------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Respondents", f"{len(f):,}")
k2.metric("Use MFS daily or weekly", f"{f['Frequent_User'].mean():.0%}")
k3.metric("Avg Satisfaction (1–7)", f"{f['Satisfaction'].mean():.2f}")
k4.metric("Avg Ease of Use (1–7)", f"{f['Ease_of_Use'].mean():.2f}")
k5.metric("Use 2+ providers", f"{f['Multi_Provider'].mean():.0%}")
st.divider()

# --- Row 1 -------------------------------------------------------------------------
c1, c2 = st.columns(2)
with c1:
    share = pd.DataFrame({"Provider": ["bKash", "Nagad", "Rocket"],
                          "Share": [f[f"Uses_{p}"].mean() * 100 for p in ["bKash", "Nagad", "Rocket"]]})
    fig = px.bar(share, x="Provider", y="Share", text_auto=".0f", range_y=[0, 100],
                 title="Share of Respondents Using Each Provider (%)", labels={"Share": "% of respondents"})
    st.plotly_chart(fig, width="stretch")
with c2:
    fq = f["Usage_Frequency"].value_counts().reindex(FREQ_ORDER).fillna(0).reset_index()
    fq.columns = ["Usage_Frequency", "Count"]
    fig = px.bar(fq, x="Usage_Frequency", y="Count", text="Count", title="How Often Respondents Use MFS", labels=LABELS)
    st.plotly_chart(fig, width="stretch")

# --- Row 2 -------------------------------------------------------------------------
c3, c4 = st.columns(2)
with c3:
    m = f[SCORES].mean().rename(index=LABELS).reset_index()
    m.columns = ["Construct", "Average Score"]
    fig = px.bar(m, x="Construct", y="Average Score", range_y=[1, 7], text_auto=".2f",
                 title="Average Construct Scores (1–7 scale)")
    st.plotly_chart(fig, width="stretch")
with c4:
    cm = f[SCORES].corr().rename(index=LABELS, columns=LABELS)
    fig = px.imshow(cm, text_auto=".2f", color_continuous_scale="Blues", zmin=-1, zmax=1,
                    title="Correlation Matrix of Constructs")
    st.plotly_chart(fig, width="stretch")

# --- Row 3: the three research questions -------------------------------------------
st.subheader("Research questions")
c5, c6, c7 = st.columns(3)
with c5:
    x = st.selectbox("RQ1 · Predictor of satisfaction", ["Ease_of_Use", "Perceived_Security"], format_func=lambda c: LABELS[c])
    fig = px.scatter(f, x=x, y="Satisfaction", trendline="ols", opacity=0.6,
                     title=f"RQ1 · {LABELS[x]} vs Satisfaction", labels=LABELS)
    st.plotly_chart(fig, width="stretch")
with c6:
    fig = px.box(f, x="Usage_Frequency", y="Social_Influence", category_orders={"Usage_Frequency": FREQ_ORDER},
                 points="all", title="RQ2 · Social Influence by Usage Frequency", labels=LABELS)
    st.plotly_chart(fig, width="stretch")
with c7:
    b = f.groupby("IL_Band", observed=True)["Multi_Provider"].mean().mul(100).reset_index()
    b.columns = ["IL_Band", "Share"]
    fig = px.bar(b, x="IL_Band", y="Share", text_auto=".0f", range_y=[0, 100],
                 title="RQ3 · % Using 2+ Providers by Information Literacy", labels={**LABELS, "Share": "% using 2+ providers"})
    st.plotly_chart(fig, width="stretch")

with st.expander("View and download the filtered data"):
    st.dataframe(f.drop(columns=["IL_Band"]), width="stretch", hide_index=True)
    st.download_button("Download filtered CSV", f.drop(columns=["IL_Band"]).to_csv(index=False).encode(),
                       "filtered_mfs_survey.csv", "text/csv")

st.caption("Research project · Application of Python in Business · Daffodil International University.")
