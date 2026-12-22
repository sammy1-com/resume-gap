import pandas as pd
import streamlit as st

import gap

st.set_page_config(page_title="resume-gap", layout="wide")
st.markdown(
    """<style>
    .block-container{padding-top:2.2rem;max-width:1150px}
    h1{font-weight:700;letter-spacing:-.02em}
    .chip{display:inline-block;margin:0 6px 8px 0;padding:3px 10px;border:1px solid #2a2420;font-size:.92rem}
    .chip.miss{background:#b5391a;color:#fff;border-color:#b5391a}
    .chip.have{background:transparent;color:#2a2420}
    </style>""",
    unsafe_allow_html=True,
)

st.title("resume-gap")
st.caption("Paste a resume and a job posting. See which of the posting's terms your resume never mentions.")

if "cv" not in st.session_state:
    st.session_state.cv, st.session_state.jd = "", ""
if st.button("Load a sample pair"):
    st.session_state.cv, st.session_state.jd = gap.SAMPLE_RESUME, gap.SAMPLE_JD

a, b = st.columns(2, gap="large")
cv = a.text_area("Your resume", key="cv", height=240, placeholder="Paste the text of your resume")
jd = b.text_area("The job posting", key="jd", height=240, placeholder="Paste the job description")

if len(cv.split()) < 20 or len(jd.split()) < 20:
    st.info("Paste at least a few lines into both boxes.")
    st.stop()

rows, coverage, sim = gap.compare(cv, jd)
df = pd.DataFrame(rows)

m1, m2, m3 = st.columns(3)
m1.metric("Posting terms you cover", f"{coverage:.0%}", help="Weighted by how often the posting repeats each term, over its top 30 terms.")
m2.metric("Text similarity", f"{sim:.0%}", help="Cosine similarity of TF-IDF vectors for the two texts.")
m3.metric("Missing terms", int((~df.have).sum()), f"of {len(df)} checked", delta_color="off")

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Missing from your resume")
    miss = df[~df.have]
    st.markdown("".join(f'<span class="chip miss">{t}</span>' for t in miss.term) or "Nothing from the top terms is missing.", unsafe_allow_html=True)
    st.caption("Only add what is true. If you have done the work under another name, use the posting's name for it.")
with right:
    st.subheader("Already covered")
    have = df[df.have]
    st.markdown("".join(f'<span class="chip have">{t}</span>' for t in have.term) or "None yet.", unsafe_allow_html=True)

with st.expander("How the posting's terms are ranked"):
    st.dataframe(
        df.rename(columns={"term": "term", "in_jd": "times in posting", "in_resume": "times in resume", "have": "covered"}),
        hide_index=True, width="stretch",
    )
    st.caption("Counts of single words and two-word phrases after removing common filler. Keyword overlap says nothing about whether you'd be good at the job.")
