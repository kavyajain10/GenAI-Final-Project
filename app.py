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

COLORS = {   # text, soft background, strong
    "High": ("#b42318", "#fef3f2", "#d92d20"),
    "Medium": ("#b54708", "#fffaeb", "#f79009"),
    "Low": ("#067647", "#ecfdf3", "#17b26a"),
}
MISSING_STYLE = {"warn": ("!", "#b54708", "#fffaeb"), "good": ("✓", "#067647", "#ecfdf3"),
                 "info": ("i", "#175cd3", "#eff8ff")}
DISPLAY = {"Ip Ownership Assignment": "IP Ownership Assignment"}

st.set_page_config(page_title="Contract Red-Flagger", page_icon="🚩", layout="wide")

st.markdown("""<style>
.block-container {padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px;}
h1, h2, h3, h4 {letter-spacing: -.01em;}
[data-testid="stSidebar"] {background: #f8f9fb;}
.rf-brand {display: flex; align-items: center; gap: 14px; margin-bottom: 4px;}
.rf-logo {width: 44px; height: 44px; border-radius: 12px; background: #b42318; color: white; display: flex;
  align-items: center; justify-content: center; font-size: 1.35rem;}
.rf-brand .t {font-size: 1.75rem; font-weight: 750; color: #101828; line-height: 1.1;}
.rf-brand .s {font-size: .95rem; color: #667085;}
.rf-section {font-size: .78rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em; color: #667085;
  margin: 26px 0 10px 0;}
.rf-steps {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 8px;}
.rf-step {border: 1px solid #eaecf0; border-radius: 12px; padding: 14px 16px; background: #fcfcfd;}
.rf-step .n {display: inline-flex; width: 22px; height: 22px; border-radius: 50%; background: #fee4e2; color: #b42318;
  font-size: .75rem; font-weight: 700; align-items: center; justify-content: center; margin-bottom: 8px;}
.rf-step .h {font-weight: 650; color: #101828; margin-bottom: 2px;}
.rf-step .d {font-size: .85rem; color: #667085; line-height: 1.4;}
.rf-file {font-size: 1.25rem; font-weight: 700; color: #101828; margin: 0 0 10px 0; word-break: break-word;}
.rf-stats {display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 18px;}
.rf-stat {border: 1px solid #eaecf0; border-radius: 10px; padding: 10px 14px;}
.rf-stat .k {font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; color: #98a2b3; font-weight: 600;}
.rf-stat .v {font-size: 1.02rem; font-weight: 650; color: #1d2939; margin-top: 2px;}
.rf-hero {border-radius: 14px; padding: 20px 24px; margin: 6px 0 8px 0; display: grid;
  grid-template-columns: 1fr auto; gap: 8px 24px; align-items: center;}
.rf-hero .k {font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; font-weight: 700; opacity: .8;}
.rf-hero .lvl {font-size: 2rem; font-weight: 800; line-height: 1.15;}
.rf-hero .score {font-size: 2.4rem; font-weight: 800; text-align: right; line-height: 1;}
.rf-hero .score small {font-size: .95rem; font-weight: 500; opacity: .65;}
.rf-hero .sub {font-size: .9rem; color: #475467;}
.rf-bar {grid-column: 1 / -1; position: relative; height: 8px; border-radius: 99px; margin-top: 6px;
  background: linear-gradient(90deg, #17b26a 0 43.3%, #f79009 43.3% 66.7%, #d92d20 66.7% 100%); opacity: .9;}
.rf-bar .m {position: absolute; top: -5px; width: 4px; height: 18px; border-radius: 2px; background: #101828;}
.rf-counts {display: flex; gap: 8px; flex-wrap: wrap; margin-top: 2px;}
.rf-count {font-size: .8rem; font-weight: 600; padding: 3px 10px; border-radius: 99px;}
.rf-pill {display: inline-block; padding: 2px 9px; border-radius: 99px; font-size: .7rem; font-weight: 700;
  letter-spacing: .04em;}
.rf-card {border: 1px solid #eaecf0; border-radius: 12px; padding: 16px 20px; margin: 0 0 14px 0;
  background: white; color: #1d2939; box-shadow: 0 1px 2px rgba(16,24,40,.04); position: relative; overflow: hidden;}
.rf-card .bar {position: absolute; left: 0; top: 0; bottom: 0; width: 4px;}
.rf-card .hd {display: flex; align-items: center; gap: 10px; font-size: 1.05rem; font-weight: 700; color: #101828;}
.rf-card .hd .sc {margin-left: auto; font-size: .85rem; color: #667085; font-weight: 600;}
.rf-card .plain {color: #667085; font-size: .85rem; margin: 2px 0 12px 0;}
.rf-card .lbl {font-size: .7rem; font-weight: 700; text-transform: uppercase; letter-spacing: .07em; color: #98a2b3;
  margin: 14px 0 6px 0;}
.rf-quote {background: #f9fafb; border-radius: 8px; padding: 10px 14px; margin: 0 0 6px 0; font-family: Georgia, serif;
  font-size: .88rem; line-height: 1.55; color: #344054;}
.rf-drv {display: flex; gap: 12px; align-items: baseline; padding: 6px 0; border-bottom: 1px solid #f2f4f7; font-size: .88rem;}
.rf-drv:last-child {border-bottom: none;}
.rf-drv .q {color: #667085; flex: 1;}
.rf-drv .a {color: #1d2939; font-weight: 600; flex: 1;}
.rf-drv .p {color: #98a2b3; font-size: .78rem; white-space: nowrap;}
.rf-note {font-size: .8rem; color: #98a2b3; margin-top: 6px;}
.rf-why {font-size: .92rem; line-height: 1.55; color: #1d2939;}
.rf-new {background: #f5f8ff; border-left: 3px solid #2e90fa; border-radius: 0 8px 8px 0; padding: 10px 14px;
  font-family: Georgia, serif; font-size: .9rem; line-height: 1.55; color: #1d2939;}
.rf-changed {font-size: .8rem; color: #667085; margin-top: 6px;}
.rf-warn {border-radius: 8px; padding: 8px 12px; margin-top: 12px; font-size: .85rem; background: #fffaeb; color: #b54708;}
.rf-miss {display: flex; gap: 10px; padding: 9px 0; border-bottom: 1px solid #f2f4f7;}
.rf-miss:last-child {border-bottom: none;}
.rf-miss .i {flex: none; width: 20px; height: 20px; border-radius: 50%; font-size: .72rem; font-weight: 800;
  display: flex; align-items: center; justify-content: center; margin-top: 1px;}
.rf-miss .n {font-weight: 650; font-size: .88rem; color: #1d2939;}
.rf-miss .m {font-size: .82rem; color: #667085; line-height: 1.4;}
.rf-chip {display: inline-block; background: #f2f4f7; color: #475467; border-radius: 99px; padding: 2px 10px;
  margin: 2px 4px 2px 0; font-size: .78rem;}
.rf-cand {font-size: .82rem; color: #667085; margin: 2px 0 8px 0; line-height: 1.45;}
@media (max-width: 900px) {.rf-steps, .rf-stats {grid-template-columns: repeat(2, 1fr);}}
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
        status.update(label="Analysis complete", state="complete", expanded=False)
    st.session_state["result"] = res
    st.session_state["side"] = "party_a"
    st.rerun()                                      # clears the progress box; results show below


# ------------------------------------------------------------------ helpers
def esc(s):
    return html.escape(" ".join(str(s).split()))


def nice(ct):
    return DISPLAY.get(ct, ct)


def pill(level):
    fg, bg, _ = COLORS[level]
    return f'<span class="rf-pill" style="background:{bg}; color:{fg}">{level.upper()}</span>'


def quotes_of(r):
    qs = r.get("quotes") or ([r["quote"]] if r.get("quote") else [])
    return [q for q in qs if q.strip()]


def driver_rows(ct, r, side, names):
    """(question, answer, points) for the rubric answers that added risk, biggest first."""
    if r.get("override"):
        return []
    params = rs.rubric()["clause_types"][ct]["parameters"]
    other = "party_b" if side == "party_a" else "party_a"
    rows = []
    for b in r.get("breakdown", []):
        if b["points"] <= 0:
            continue
        p, v = params[b["parameter"]], b["value"]
        if v == "unclear":
            ans = "Not stated in the clause"
        elif p.get("party_relative"):
            me = names[side] if names[side].strip().lower() == "you" else f"{names[side]} (you)"
            swap = {"you": me, "other": names[other], "both": "both parties"}
            ans = " ".join(swap.get(w, w) for w in v.split("_"))
        else:
            ans = p["values"].get(v, {}).get("means") or v.replace("_", " ")
        rows.append((p["question"], ans[:1].upper() + ans[1:], b["points"]))
    return rows[:3]


def clause_card(ct, r, ext, side, names, rewrite, note=None):
    fg, bg, strong = COLORS[r["level"]]
    plain = rs.rubric()["clause_types"][ct]["plain"]
    parts = [f'<div class="rf-card"><div class="bar" style="background:{strong}"></div>',
             f'<div class="hd">{esc(nice(ct))} {pill(r["level"])}<span class="sc">{r["score"]:.2f} / 3</span></div>',
             f'<div class="plain">{esc(plain)}</div>',
             '<div class="lbl">What the contract says</div>']
    parts += [f'<div class="rf-quote">“{esc(q)}”</div>' for q in quotes_of(ext)]
    parts.append('<div class="lbl">Why it scored this way</div>')
    rows = driver_rows(ct, r, side, names)
    if r.get("override"):
        parts.append(f'<div class="rf-why">{esc(r["override"])}</div>')
    elif rows:
        parts += [f'<div class="rf-drv"><span class="q">{esc(q)}</span><span class="a">{esc(a)}</span>'
                  f'<span class="p">+{pts:.2f}</span></div>' for q, a, pts in rows]
    else:
        parts.append('<div class="rf-why">No risky answers for this party.</div>')
    if r.get("unclear"):
        parts.append(f'<div class="rf-note">Not stated in the clause: '
                     f'{esc(", ".join(u.replace("_", " ") for u in r["unclear"]))} (scored as middle risk).</div>')
    if rewrite:
        parts.append('<div class="lbl">What this means for you</div>')
        parts.append(f'<div class="rf-why">{esc(rewrite["why_risky"])}</div>')
        parts.append('<div class="lbl">Suggested fairer wording</div>')
        parts.append(f'<div class="rf-new">{esc(rewrite["suggested_wording"])}</div>')
        if rewrite.get("what_changed"):
            parts.append(f'<div class="rf-changed"><b>What changed:</b> {esc(rewrite["what_changed"])}</div>')
    elif note:
        parts.append(f'<div class="rf-warn">{esc(note)}</div>')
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
def section(title):
    st.markdown(f'<div class="rf-section">{esc(title)}</div>', unsafe_allow_html=True)


def show_results(res):
    rated = res["rated"]
    names = rated["party_names"]
    found = [c for c in CLAUSE_TYPES if res["extraction"][c]["found"]]

    st.divider()
    st.markdown(f'<div class="rf-file">{esc(res["file"])}</div>', unsafe_allow_html=True)
    size = f"{res['pages']} pages · {res['words']:,} words" if res.get("pages") else f"{res['words']:,} words"
    calls = f"{res['llm']['new_calls']} new · {res['llm']['cached_calls']} cached"
    stats = [("Document", size), ("Contract type", rated["contract_type"].replace("_", " ").capitalize()),
             ("Clauses found", f"{len(found)} of 15"), ("LLM calls", calls)]
    st.markdown('<div class="rf-stats">' + "".join(
        f'<div class="rf-stat"><div class="k">{k}</div><div class="v">{esc(v)}</div></div>' for k, v in stats)
        + "</div>", unsafe_allow_html=True)

    side = st.segmented_control("View the risk for", SIDES, key="side", required=True,
                                format_func=lambda s: names[s])
    side = side or "party_a"
    other = "party_b" if side == "party_a" else "party_a"
    rep, rep_other = rated["report"][side], rated["report"][other]

    lvl = rep["overall_level"]
    fg, bg, strong = COLORS[lvl]
    c = rep["counts"]
    marker = min(max(rep["overall_score"] / 3, 0), 1) * 100
    counts = "".join(f'<span class="rf-count" style="background:white; color:{COLORS[k][0]}">{c[k]} {k.lower()}</span>'
                     for k in ("High", "Medium", "Low"))
    st.markdown(
        f'<div class="rf-hero" style="background:{bg}; border:1px solid {strong}33;">'
        f'<div><div class="k" style="color:{fg}">Overall risk for {esc(names[side])}</div>'
        f'<div class="lvl" style="color:{fg}">{lvl} risk</div>'
        f'<div class="rf-counts">{counts}</div></div>'
        f'<div class="score" style="color:{fg}">{rep["overall_score"]:.2f}<small> / 3</small></div>'
        f'<div class="rf-bar"><span class="m" style="left:calc({marker:.1f}% - 2px)"></span></div>'
        f'<div class="sub" style="grid-column: 1 / -1">Average of the 3 riskiest clauses. '
        f'For {esc(names[other])} it is {rep_other["overall_level"].lower()} ({rep_other["overall_score"]:.2f}).</div>'
        f'</div>', unsafe_allow_html=True)
    st.caption("Low below 1.3 · Medium 1.3 to 2.0 · High 2.0 and above. The score comes from the project's "
               "risk rubric; the LLM only answers the rubric's questions.")

    clauses = sorted(rep["clauses"].items(), key=lambda kv: -kv[1]["score"])
    risky = [(ct, r) for ct, r in clauses if r["level"] in ("High", "Medium")]
    low = [(ct, r) for ct, r in clauses if r["level"] == "Low"]

    left, right = st.columns([2.3, 1], gap="large")
    with left:
        section(f"Needs attention · {len(risky)}")
        if res.get("rewrite_error"):
            st.warning(f"The rewrite step failed, so the cards below show scores only. "
                       f"Click Analyze again to retry. ({res['rewrite_error']})")
        if res.get("rewrite_on", True):
            note = "The AI did not return an explanation or rewrite for this clause."
        else:
            note = "Turn on 'Explain risky clauses' and analyze again to get a rewrite."
        if not risky:
            st.success("No medium or high risk clauses for this party.")
        for ct, r in risky:
            clause_card(ct, r, res["extraction"][ct], side, names, res["rewrites"][side].get(ct),
                        None if res.get("rewrite_error") else note)
        if low:
            with st.expander(f"Low-risk clauses · {len(low)}"):
                for ct, r in low:
                    clause_card(ct, r, res["extraction"][ct], side, names, None)

    with right:
        section("Not found in this contract")
        flagged = {m["clause_type"] for m in rep["missing"]}
        rows = []
        for m in rep["missing"]:
            icon, mfg, mbg = MISSING_STYLE.get(m["flag"], MISSING_STYLE["info"])
            rows.append(f'<div class="rf-miss"><span class="i" style="background:{mbg}; color:{mfg}">{icon}</span>'
                        f'<div><div class="n">{esc(nice(m["clause_type"]))}</div>'
                        f'<div class="m">{esc(m["message"])}</div></div></div>')
        if rows:
            st.markdown("".join(rows), unsafe_allow_html=True)
        rest = [ct for ct in CLAUSE_TYPES if ct not in rep["clauses"] and ct not in flagged]
        if rest:
            st.markdown('<div class="rf-note" style="margin:10px 0 4px 0">Also not found</div>'
                        + "".join(f'<span class="rf-chip">{esc(nice(ct))}</span>' for ct in rest),
                        unsafe_allow_html=True)
        if not rep["missing"] and not rest:
            st.caption("All 15 clause types were found.")

        section("Download")
        stem = os.path.splitext(res["file"])[0][:60] or "contract"
        st.download_button("Clause table (CSV)", csv_bytes(res), f"{stem}_risk.csv", "text/csv",
                           icon=":material/download:", width="stretch")
        st.download_button("Full results (JSON)", json_bytes(res), f"{stem}_risk.json",
                           "application/json", icon=":material/download:", width="stretch")

    section("Behind the scenes")
    with st.expander("Candidate passages from the search step"):
        st.caption("The small embedding model (all-MiniLM-L6-v2 plus a keyword boost) picks these passages, "
                   "and only these are sent to the LLM. ✓ means the LLM quoted this clause type.")
        for ct in CLAUSE_TYPES:
            cands = res["candidates"].get(ct, [])
            mark = "✓" if res["extraction"][ct]["found"] else "–"
            previews = []
            for cnd in cands[:3]:
                p = " ".join(cnd["text"].split())
                previews.append(f'<div class="rf-cand">…{esc(p[:240])}{"…" if len(p) > 240 else ""}</div>')
            st.markdown(f"**{mark} {nice(ct)}** <span class='rf-note'>· {len(cands)} passages</span>"
                        + "".join(previews), unsafe_allow_html=True)
    with st.expander("Contract text as read from the file"):
        st.text(res["text"][:20000] + ("\n\n[... cut for display ...]" if len(res["text"]) > 20000 else ""))


# ------------------------------------------------------------------ page
with st.sidebar:
    st.markdown("### Settings")
    do_rewrite = st.toggle("Explain risky clauses and suggest fairer wording", value=True)
    st.caption(f"Model: **{llm.model_name()}** ({llm.BACKEND})")
    if llm.BACKEND == "gemini" and not os.getenv("GEMINI_API_KEY"):
        st.warning("No GEMINI_API_KEY found in .env.")
    st.caption("Each contract uses at most 3 LLM calls. Answers are cached, so opening a contract "
               "again is free.")
    if "result" in st.session_state and st.button("Start over", icon=":material/restart_alt:", width="stretch"):
        del st.session_state["result"]
        st.rerun()

st.markdown('<div class="rf-brand"><div class="rf-logo">🚩</div><div>'
            '<div class="t">Contract Red-Flagger</div>'
            '<div class="s">Find the risky clauses in a contract, see who they hurt, and get fairer wording.</div>'
            '</div></div>', unsafe_allow_html=True)

tab_names = ["Upload a PDF", "Paste text"]
have_cuad = os.path.exists(CUAD_PATH) and os.path.exists(SPLIT_PATH)
if have_cuad:
    tab_names.append("Try a CUAD test contract")
tabs = st.tabs(tab_names)

with tabs[0]:
    up = st.file_uploader("Contract file (PDF or TXT)", type=["pdf", "txt"], label_visibility="collapsed")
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
        st.caption(f"{up.name} · {f'{pages} pages · ' if pages else ''}{len(text.split()):,} words read")
        if st.button("Analyze contract", type="primary", key="go_pdf", icon=":material/search:"):
            analyze(text, up.name, pages, do_rewrite)

with tabs[1]:
    pasted = st.text_area("Contract text", height=200, placeholder="Paste the full contract text here...",
                          label_visibility="collapsed")
    if st.button("Analyze contract", type="primary", key="go_text", icon=":material/search:"):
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
        docs = cuad_test_contracts()
        title = st.selectbox("Contract", sorted(docs), label_visibility="collapsed")
        st.caption("Contracts from the CUAD test split. Their LLM answers are usually cached from the final "
                   "evaluation, so these are quick and free.")
        if st.button("Analyze contract", type="primary", key="go_cuad", icon=":material/search:"):
            analyze(docs[title], title, None, do_rewrite)

if "result" in st.session_state:
    show_results(st.session_state["result"])
else:
    steps = [("Search", "A small embedding model finds candidate passages for 15 clause types."),
             ("Extract", "The LLM quotes each clause, and every quote is checked word for word."),
             ("Score", "A risk rubric rates each clause Low, Medium or High for both parties."),
             ("Rewrite", "Risky clauses get a plain-English explanation and fairer wording.")]
    section("How it works")
    st.markdown('<div class="rf-steps">' + "".join(
        f'<div class="rf-step"><div class="n">{i}</div><div class="h">{h}</div><div class="d">{d}</div></div>'
        for i, (h, d) in enumerate(steps, 1)) + "</div>", unsafe_allow_html=True)
    st.caption("Text-based PDFs work best. Scanned PDFs need OCR first.")
