"""Contract Red-Flagger: the web app (step 12).

    streamlit run app.py

Upload a contract PDF and the app runs the whole pipeline:
  1. search    the small embedding model (src/retrieval.py) finds candidate passages
               for each of the 15 clause types                          (no LLM call)
  2. extract   the LLM quotes each clause (src/extract.py, frozen prompt v6) and every
               quote is checked word for word (src/quote_check.py)       (1 LLM call)
  3. score     the LLM answers the rubric questions (src/rate.py) and src/risk_score.py
               turns them into Low / Medium / High for both parties      (1 LLM call)
  4. rewrite   plain-English "why it's risky" + fairer wording for every Medium or
               High clause (src/rewrite.py)                              (1 LLM call)

So one contract costs at most 3 LLM calls. Every answer is cached in data/llm_cache/,
so opening the same contract again is free. The backend (Gemini or Ollama) comes from
LLM_BACKEND in .env, exactly as for the scripts.
"""
import csv
import hashlib
import html
import io
import json
import os
import sys
import time

import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

import llm                                           # noqa: E402
import risk_score as rs                              # noqa: E402
from extract import CLAUSE_TYPES, analyze_contract   # noqa: E402
from pdf_text import file_to_text, tidy              # noqa: E402
from rate import rate_contract                       # noqa: E402
from rewrite import drivers, rewrite_contract, targets   # noqa: E402

CUAD_PATH = os.path.join(ROOT, "data", "CUADv1.json")
SPLIT_PATH = os.path.join(ROOT, "data", "split.json")
MIN_WORDS = 150
SIDES = ("party_a", "party_b")

COLORS = {   # text, background, border
    "High": ("#b42318", "#fef3f2", "#f04438"),
    "Medium": ("#b54708", "#fffaeb", "#f79009"),
    "Low": ("#067647", "#ecfdf3", "#17b26a"),
}
MISSING_STYLE = {"warn": ("⚠️", "Medium"), "good": ("✅", "Low"), "info": ("ℹ️", None)}

st.set_page_config(page_title="Contract Red-Flagger", page_icon="🚩", layout="wide")

st.markdown("""<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.rf-hero {border-radius: 14px; padding: 22px 26px; display: flex; align-items: center; gap: 28px; margin: 6px 0 4px 0;}
.rf-hero .lvl {font-size: 2.1rem; font-weight: 800; letter-spacing: .02em; line-height: 1.1;}
.rf-hero .sub {font-size: .95rem; opacity: .85;}
.rf-hero .score {font-size: 2.6rem; font-weight: 800; margin-left: auto; text-align: right; line-height: 1;}
.rf-hero .score small {font-size: 1rem; font-weight: 500; opacity: .7;}
.rf-pill {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 700; color: white; vertical-align: middle;}
.rf-card {border: 1px solid #e4e7ec; border-left: 6px solid; border-radius: 10px; padding: 14px 18px; margin: 0 0 14px 0; background: white; color: #1d2939;}
.rf-card .hd {margin: 0 0 2px 0; font-size: 1.1rem; font-weight: 700; display: flex; align-items: center; gap: 10px;}
.rf-card .hd .sc {margin-left: auto; font-size: .9rem; color: #475467; font-weight: 600;}
.rf-card .plain {color: #667085; font-size: .86rem; margin-bottom: 8px;}
.rf-card .lbl {font-size: .72rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; color: #667085; margin: 10px 0 4px 0;}
.rf-quote {border-left: 3px solid #d0d5dd; background: #f9fafb; padding: 8px 12px; margin: 4px 0; font-family: Georgia, serif; font-size: .9rem; color: #344054; border-radius: 0 6px 6px 0;}
.rf-card ul {margin: 0 0 0 1.1rem; padding: 0; font-size: .9rem;}
.rf-why {font-size: .93rem; color: #1d2939;}
.rf-new {background: #f0f9ff; border: 1px dashed #36bffa; border-radius: 8px; padding: 10px 14px; font-family: Georgia, serif; font-size: .9rem; color: #0b4a6f;}
.rf-changed {font-size: .82rem; color: #475467; margin-top: 4px;}
.rf-miss {border-radius: 8px; padding: 8px 12px; margin-bottom: 8px; font-size: .9rem;}
.rf-chip {display: inline-block; background: #f2f4f7; color: #475467; border-radius: 999px; padding: 2px 10px; margin: 2px 4px 2px 0; font-size: .8rem;}
.rf-steps li {margin-bottom: 4px;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ pipeline
@st.cache_resource(show_spinner="Loading the search model (first run only)...")
def get_retriever():
    from retrieval import Retriever
    return Retriever()


class _UseThese:
    """Hands analyze_contract() the passages the search step already found, so the
    search runs once and the extraction prompt is exactly the one used in the evals."""
    def __init__(self, top):
        self.top = top

    def retrieve(self, text):
        return self.top


def run_pipeline(text, name, do_rewrite, say):
    before = dict(llm.STATS)
    t = {}

    say("**1 / 4 Search**: the small embedding model is looking for candidate passages...")
    t0 = time.time()
    top = get_retriever().retrieve(text)
    t["search"] = time.time() - t0
    n_chunks = len({c["start"] for cs in top.values() for c in cs})
    say(f"Found {n_chunks} candidate passages for the 15 clause types ({t['search']:.1f}s).")

    say("**2 / 4 Extract**: the LLM is quoting each clause, then every quote is checked word for word...")
    t0 = time.time()
    extraction = analyze_contract(text, _UseThese(top))
    t["extract"] = time.time() - t0
    found = [c for c, r in extraction.items() if r["found"]]
    fake = sum(r["quotes_fake"] for r in extraction.values())
    say(f"Found {len(found)} of 15 clause types ({t['extract']:.1f}s)"
        + (f"; threw out {fake} quote(s) that were not in the contract." if fake else "."))

    say("**3 / 4 Score**: the LLM answers the rubric questions; the rubric turns them into a score...")
    t0 = time.time()
    title = os.path.splitext(name)[0]
    rated = rate_contract(text, extraction, title=title)
    t["score"] = time.time() - t0
    say(f"Scored for both parties ({t['score']:.1f}s).")

    rewrites, rewrite_error = {s: {} for s in SIDES}, None
    if do_rewrite:
        say("**4 / 4 Rewrite**: explaining the risky clauses and suggesting fairer wording...")
        t0 = time.time()
        try:
            rewrites = rewrite_contract(rated, extraction)
        except Exception as e:                     # keep the scores even if this step fails
            rewrite_error = f"{type(e).__name__}: {e}"
        t["rewrite"] = time.time() - t0
        wanted = len(targets(rated))
        done = sum(len(v) for v in rewrites.values())
        say(f"Wrote {done} of {wanted} suggestions ({t['rewrite']:.1f}s).")

    candidates = {ct: [{"start": c["start"], "text": c["text"]} for c in cs] for ct, cs in top.items()}
    return {
        "file": name, "words": len(text.split()), "text": text,
        "extraction": extraction, "candidates": candidates, "rated": rated, "rewrites": rewrites,
        "rewrite_on": do_rewrite, "rewrite_error": rewrite_error,
        "seconds": {k: round(v, 1) for k, v in t.items()},
        "llm": {"backend": llm.BACKEND, "model": llm.model_name(),
                "new_calls": llm.STATS["calls"] - before["calls"],
                "cached_calls": llm.STATS["cached"] - before["cached"]},
    }


def analyze(text, name, pages, do_rewrite):
    if len(text.split()) < MIN_WORDS:
        st.error("Could not read enough text from this file. If it is a scanned PDF (a picture of the "
                 "pages), it has no text layer: run it through OCR first, or paste the text instead.")
        return
    with st.status("Analyzing the contract...", expanded=True) as status:
        try:
            res = run_pipeline(text, name, do_rewrite, st.write)
        except KeyError as e:
            if "GEMINI_API_KEY" in str(e):
                status.update(label="Missing API key", state="error")
                st.error("GEMINI_API_KEY is not set. Put it in the .env file in the repo root, "
                         "or set LLM_BACKEND=ollama to run locally.")
                return
            raise
        except Exception as e:                      # quota, network, bad model output
            status.update(label="Something went wrong", state="error")
            st.error(f"{type(e).__name__}: {e}")
            return
        res["pages"] = pages
        status.update(label="Done", state="complete", expanded=False)
    st.session_state["result"] = res
    st.session_state["side"] = "party_a"


# ------------------------------------------------------------------ helpers
def esc(s):
    return html.escape(" ".join(str(s).split()))


def pill(level):
    return f'<span class="rf-pill" style="background:{COLORS[level][2]}">{level.upper()}</span>'


def quotes_of(r):
    qs = r.get("quotes") or ([r["quote"]] if r.get("quote") else [])
    return [q for q in qs if q.strip()]


def clause_card(ct, r, ext, side, names, rewrite, note=None):
    text_c, bg, border = COLORS[r["level"]]
    plain = rs.rubric()["clause_types"][ct]["plain"]
    parts = [f'<div class="rf-card" style="border-left-color:{border}">',
             f'<div class="hd">{esc(ct)} {pill(r["level"])}<span class="sc">{r["score"]:.2f} / 3</span></div>',
             f'<div class="plain">{esc(plain)}</div>',
             '<div class="lbl">What the contract says</div>']
    parts += [f'<div class="rf-quote">“{esc(q)}”</div>' for q in quotes_of(ext)]
    why = drivers(ct, r, side, names)
    parts.append('<div class="lbl">Why the rubric scored it this way</div>')
    parts.append("<ul>" + "".join(f"<li>{esc(d)}</li>" for d in why) + "</ul>" if why
                 else '<div class="rf-why">No risky answers for this party.</div>')
    if r.get("unclear"):
        parts.append(f'<div class="rf-changed">The clause does not say: {esc(", ".join(r["unclear"]))} '
                     f'(counted as middle risk).</div>')
    if rewrite:
        parts.append('<div class="lbl">In plain English</div>')
        parts.append(f'<div class="rf-why">{esc(rewrite["why_risky"])}</div>')
        parts.append('<div class="lbl">Suggested fairer wording</div>')
        parts.append(f'<div class="rf-new">{esc(rewrite["suggested_wording"])}</div>')
        if rewrite.get("what_changed"):
            parts.append(f'<div class="rf-changed"><b>What changed:</b> {esc(rewrite["what_changed"])}</div>')
    elif note:
        parts.append(f'<div class="rf-miss" style="background:#fffaeb; color:#b54708; margin-top:10px">'
                     f'⚠️ {esc(note)}</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def csv_bytes(res):
    rated, names = res["rated"], res["rated"]["party_names"]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["side", "party_name", "clause_type", "level", "score", "drivers", "quotes",
                "why_risky", "suggested_wording", "what_changed"])
    for side in SIDES:
        rep = rated["report"][side]
        for ct, r in sorted(rep["clauses"].items(), key=lambda kv: -kv[1]["score"]):
            rw = res["rewrites"][side].get(ct, {})
            w.writerow([side, names[side], ct, r["level"], r["score"],
                        "; ".join(drivers(ct, r, side, names)),
                        " | ".join(quotes_of(res["extraction"][ct])),
                        rw.get("why_risky", ""), rw.get("suggested_wording", ""), rw.get("what_changed", "")])
        for m in rep["missing"]:
            w.writerow([side, names[side], m["clause_type"], f"not found ({m['flag']})", "", m["message"],
                        "", "", "", ""])
    return buf.getvalue().encode("utf-8")


def json_bytes(res):
    keep = {k: v for k, v in res.items() if k not in ("text", "candidates")}
    return json.dumps(keep, indent=2).encode("utf-8")


# ------------------------------------------------------------------ results page
def show_results(res):
    rated = res["rated"]
    names = rated["party_names"]
    st.divider()
    st.subheader(f"📄 {res['file']}")
    info = [f"{res['words']:,} words"]
    if res.get("pages"):
        info.insert(0, f"{res['pages']} pages")
    found = [c for c in CLAUSE_TYPES if res["extraction"][c]["found"]]
    info += [f"contract type: {rated['contract_type'].replace('_', ' ')}",
             f"{len(found)} of 15 clause types found",
             f"LLM: {res['llm']['model']} ({res['llm']['new_calls']} new calls, "
             f"{res['llm']['cached_calls']} from cache)"]
    st.caption(" · ".join(info))

    side = st.radio("Whose side are you on?", SIDES, horizontal=True, key="side",
                    format_func=lambda s: f"{names[s]} ({'first' if s == 'party_a' else 'second'} party)")
    other = "party_b" if side == "party_a" else "party_a"
    rep, rep_other = rated["report"][side], rated["report"][other]

    lvl = rep["overall_level"]
    text_c, bg, border = COLORS[lvl]
    c = rep["counts"]
    st.markdown(
        f'<div class="rf-hero" style="background:{bg}; border:1px solid {border}; color:{text_c}">'
        f'<div><div class="lvl">{lvl.upper()} RISK</div>'
        f'<div class="sub">for {esc(names[side])} · average of the 3 riskiest clauses · '
        f'{c["High"]} high, {c["Medium"]} medium, {c["Low"]} low</div>'
        f'<div class="sub">For {esc(names[other])} it is {rep_other["overall_level"]} '
        f'({rep_other["overall_score"]:.2f}).</div></div>'
        f'<div class="score">{rep["overall_score"]:.2f}<small> / 3</small></div></div>',
        unsafe_allow_html=True)
    st.caption("Scale: Low below 1.3, Medium 1.3 to 2.0, High 2.0 and above. Scores come from the "
               "project's risk rubric, not from the LLM's opinion: the LLM only answers the rubric's questions.")

    clauses = sorted(rep["clauses"].items(), key=lambda kv: -kv[1]["score"])
    risky = [(ct, r) for ct, r in clauses if r["level"] in ("High", "Medium")]
    low = [(ct, r) for ct, r in clauses if r["level"] == "Low"]

    left, right = st.columns([2.2, 1], gap="large")
    with left:
        st.markdown(f"#### 🚩 Needs attention ({len(risky)})")
        if not risky:
            st.success("No Medium or High risk clauses for this party.")
        if res.get("rewrite_error"):
            st.warning(f"The rewrite step failed, so the cards below show scores only. "
                       f"Click Analyze again to retry. ({res['rewrite_error']})")
        if res.get("rewrite_on", True):
            note = "The AI did not return an explanation or rewrite for this clause."
        else:
            note = "Turn on 'Explain risky clauses' in the sidebar and analyze again to get a rewrite."
        for ct, r in risky:
            clause_card(ct, r, res["extraction"][ct], side, names, res["rewrites"][side].get(ct),
                        None if res.get("rewrite_error") else note)
        if low:
            with st.expander(f"✅ Low-risk clauses ({len(low)})"):
                for ct, r in low:
                    clause_card(ct, r, res["extraction"][ct], side, names, None)

    with right:
        st.markdown("#### Not found in this contract")
        flagged = {m["clause_type"] for m in rep["missing"]}
        for m in rep["missing"]:
            icon, lv = MISSING_STYLE.get(m["flag"], ("ℹ️", None))
            bg2, fg = (COLORS[lv][1], COLORS[lv][0]) if lv else ("#eff8ff", "#175cd3")
            st.markdown(f'<div class="rf-miss" style="background:{bg2}; color:{fg}">{icon} '
                        f'<b>{esc(m["clause_type"])}</b>: {esc(m["message"])}</div>', unsafe_allow_html=True)
        rest = [ct for ct in CLAUSE_TYPES if ct not in rep["clauses"] and ct not in flagged]
        if rest:
            st.markdown("Also not found: " + "".join(f'<span class="rf-chip">{esc(ct)}</span>' for ct in rest),
                        unsafe_allow_html=True)
        if not rep["missing"] and not rest:
            st.write("All 15 clause types were found.")

        st.markdown("#### Download")
        stem = os.path.splitext(res["file"])[0][:60] or "contract"
        st.download_button("⬇️ Clause table (CSV)", csv_bytes(res), f"{stem}_risk.csv", "text/csv",
                           width="stretch")
        st.download_button("⬇️ Full results (JSON)", json_bytes(res), f"{stem}_risk.json",
                           "application/json", width="stretch")

    with st.expander("🔎 What the search step found (candidate passages per clause type)"):
        st.caption("The small embedding model (all-MiniLM-L6-v2 plus keyword boost) picks these passages; "
                   "only these are sent to the LLM. ✔ = the LLM quoted this clause type.")
        for ct in CLAUSE_TYPES:
            cands = res["candidates"].get(ct, [])
            mark = "✔" if res["extraction"][ct]["found"] else "✗"
            st.markdown(f"**{mark} {ct}**: {len(cands)} passages")
            for cnd in cands[:3]:
                preview = " ".join(cnd["text"].split())
                st.caption(f"…{preview[:260]}{'…' if len(preview) > 260 else ''}")

    with st.expander("📃 Contract text as read from the file"):
        st.text(res["text"][:20000] + ("\n\n[... cut for display ...]" if len(res["text"]) > 20000 else ""))


# ------------------------------------------------------------------ page
with st.sidebar:
    st.markdown("## 🚩 Contract Red-Flagger")
    st.markdown("""<ol class="rf-steps">
<li><b>Search</b>: a small embedding model finds candidate passages for 15 clause types.</li>
<li><b>Extract</b>: the LLM quotes each clause; quotes are checked word for word.</li>
<li><b>Score</b>: the LLM answers rubric questions; the rubric gives Low / Medium / High for both parties.</li>
<li><b>Rewrite</b>: plain-English reasons and fairer wording for risky clauses.</li>
</ol>""", unsafe_allow_html=True)
    do_rewrite = st.toggle("Explain risky clauses and suggest fairer wording", value=True)
    st.divider()
    st.caption(f"LLM: **{llm.BACKEND}** / {llm.model_name()}")
    if llm.BACKEND == "gemini" and not os.getenv("GEMINI_API_KEY"):
        st.warning("No GEMINI_API_KEY found in .env.")
    st.caption("Each contract uses at most 3 LLM calls. Answers are cached, so re-opening a "
               "contract is free.")
    if "result" in st.session_state and st.button("Start over", width="stretch"):
        del st.session_state["result"]
        st.rerun()

st.title("🚩 Contract Red-Flagger")
st.markdown("Upload a contract and see which clauses are risky, for whom, and how to make them fairer.")

tab_names = ["📄 Upload a PDF", "📋 Paste text"]
have_cuad = os.path.exists(CUAD_PATH) and os.path.exists(SPLIT_PATH)
if have_cuad:
    tab_names.append("📚 Try a CUAD test contract")
tabs = st.tabs(tab_names)

with tabs[0]:
    up = st.file_uploader("Contract file", type=["pdf", "txt"], label_visibility="collapsed")
    if up is not None:
        data = up.getvalue()
        key = hashlib.sha256(data).hexdigest()
        if st.session_state.get("upload_key") != key:      # read each file once
            try:
                text, pages = file_to_text(up.name, data)
            except Exception as e:
                st.error(f"Could not read this file: {e}")
                text, pages = "", None
            st.session_state.update(upload_key=key, upload_text=text, upload_pages=pages)
        text, pages = st.session_state["upload_text"], st.session_state["upload_pages"]
        st.caption(f"{up.name}: {f'{pages} pages, ' if pages else ''}{len(text.split()):,} words read.")
        if st.button("Analyze contract", type="primary", key="go_pdf"):
            analyze(text, up.name, pages, do_rewrite)

with tabs[1]:
    pasted = st.text_area("Contract text", height=220, placeholder="Paste the full contract text here...",
                          label_visibility="collapsed")
    if st.button("Analyze contract", type="primary", key="go_text"):
        if pasted.strip():
            analyze(tidy(pasted), "pasted contract", None, do_rewrite)
        else:
            st.warning("Paste the contract text first.")

if have_cuad:
    @st.cache_data(show_spinner=False)
    def cuad_test_contracts():
        test = set(json.load(open(SPLIT_PATH))["test"])
        d = json.load(open(CUAD_PATH))["data"]
        return {x["title"]: x["paragraphs"][0]["context"] for x in d if x["title"] in test}

    with tabs[2]:
        st.caption("Contracts from the CUAD test split. Their LLM answers are usually cached from the final "
                   "evaluation, so these are quick and free.")
        docs = cuad_test_contracts()
        title = st.selectbox("Contract", sorted(docs), label_visibility="collapsed")
        if st.button("Analyze contract", type="primary", key="go_cuad"):
            analyze(docs[title], title, None, do_rewrite)

if "result" in st.session_state:
    show_results(st.session_state["result"])
else:
    st.info("Pick a contract above to get started. Text-based PDFs work best; scanned PDFs need OCR first.")
