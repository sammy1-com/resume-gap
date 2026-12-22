"""Compare a resume against a job description by the terms the job description leans on."""
import re
from collections import Counter

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# words that show up in every posting and say nothing about the role
FILLER = set("""
experience experienced work working works team teams ability able strong skills skill years year
role roles company candidate candidates looking join including include plus preferred required
requirements responsibilities responsible knowledge understanding excellent good great etc will
must should well new job position opportunity benefits equal employer apply minimum degree
looking expected essential help clear familiarity comfortable similar turn
""".split())
STOP = ENGLISH_STOP_WORDS | FILLER

SAMPLE_JD = """Data Analyst

We are looking for a data analyst to join our product team. You will build dashboards in Tableau,
write SQL queries against our warehouse, and run A/B tests with the product managers. You will clean
and model data in Python (pandas), present findings to stakeholders, and help define metrics for
growth and retention. Experience with statistics, hypothesis testing and regression is expected.
Familiarity with dbt, Airflow or similar data pipeline tools is a plus. Strong communication skills
and the ability to turn messy data into clear recommendations are essential."""

SAMPLE_RESUME = """Junior analyst with two years of experience in reporting and business intelligence.
Built weekly Excel and Power BI dashboards for the sales team. Wrote SQL queries to pull customer data
and cleaned datasets with Python and pandas. Presented monthly results to managers and helped define
sales metrics. Completed coursework in statistics and linear regression. Comfortable explaining
numbers to non-technical colleagues."""


WORD = re.compile(r"[A-Za-z][A-Za-z0-9+#.]*[A-Za-z0-9+#]|[A-Za-z]")


def stem(w):
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "is", "us")):
        w = w[:-1]
    if len(w) > 6 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 6 and w.endswith("ing"):
        return w[:-3]
    return w


# filler is matched after stemming, so 'expected' and 'looking' are caught too
STOP = STOP | {stem(w) for w in FILLER}


def tokens(text):
    return [stem(w.lower()) for w in WORD.findall(text)]


def terms(text):
    """Single words, plus two-word phrases that sit inside one clause (no punctuation between)."""
    c = Counter()
    for clause in re.split(r"[.,;:()\n/]+", text):
        toks = tokens(clause)
        c.update(t for t in toks if t not in STOP and len(t) > 1)
        for a, b in zip(toks, toks[1:]):
            if a not in STOP and b not in STOP:
                c[f"{a} {b}"] += 1
    return c


def tech_bonus(text):
    """Words that look like names of tools or skills: SQL, Tableau, C++, A/B, dbt."""
    out = set()
    for m in WORD.finditer(text):
        w = m.group()
        before = text[: m.start()].rstrip()[-1:]
        sentence_start = before in ("", ".", "!", "?", ":")
        if w.isupper() and len(w) > 1 or any(ch in w for ch in "+#.") or any(ch.isdigit() for ch in w) \
                or (w[0].isupper() and not sentence_start):
            out.add(stem(w.lower()))
    return out


def compare(resume, jd, top=30):
    jd_terms, cv_terms = terms(jd), terms(resume)
    bonus = tech_bonus(jd)
    surface = {}
    for w in WORD.findall(jd):
        surface.setdefault(stem(w.lower()), w.lower())

    def score(kv):
        term, n = kv
        words = term.split()
        return n + (1.5 if any(w in bonus for w in words) else 0) + (0.5 if len(words) == 2 else 0)

    pool = [(t, n) for t, n in jd_terms.items() if len(t.split()) == 1 or n >= 2]
    ranked = sorted(pool, key=lambda kv: (-score(kv), kv[0]))[:top]
    cv_text = " ".join(tokens(resume))
    rows = []
    for term, n in ranked:
        have = term in cv_terms or f" {term} " in f" {cv_text} "
        rows.append({"term": " ".join(surface.get(x, x) for x in term.split()), "in_jd": n, "in_resume": cv_terms.get(term, 0), "have": have})
    total = sum(r["in_jd"] for r in rows) or 1
    coverage = sum(r["in_jd"] for r in rows if r["have"]) / total
    vec = TfidfVectorizer(tokenizer=tokens, token_pattern=None, stop_words=list(STOP), ngram_range=(1, 2), sublinear_tf=True)
    m = vec.fit_transform([resume, jd])
    sim = float(cosine_similarity(m[0], m[1])[0, 0])
    return rows, coverage, sim
