"""Contract Red-Flagger: the REST API (FastAPI).

    uvicorn api:app --host 0.0.0.0 --port 8000      # docs at http://localhost:8000/docs

Same pipeline as the Streamlit app (app.py), without the UI:
  1. search    src/retrieval.py finds candidate passages for the 15 clause types   (no LLM call)
  2. extract   src/extract.py quotes each clause, quotes checked word for word      (1 LLM call)
  3. score     src/rate.py + src/risk_score.py give Low / Medium / High per party   (1 LLM call)
  4. rewrite   src/rewrite.py explains risky clauses and suggests fairer wording    (1 LLM call)

Endpoints
  GET  /health         is the API up, which LLM backend, is the key set
  POST /analyze        multipart upload of a .pdf or .txt contract (field "file")
  POST /analyze/text   JSON body {"text": "...", "name": "...", "rewrite": true}

The LLM backend comes from LLM_BACKEND / GEMINI_API_KEY in the environment (or .env),
exactly as for the scripts and the app. Answers are cached in data/llm_cache/.
"""
import os
import sys
import threading
import time
from typing import Any, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

import llm                                           # noqa: E402
from extract import CLAUSE_TYPES, analyze_contract   # noqa: E402
from pdf_text import file_to_text, tidy              # noqa: E402
from rate import rate_contract                       # noqa: E402
from rewrite import rewrite_contract, targets        # noqa: E402

MIN_WORDS = 150
MAX_UPLOAD_BYTES = 50 * 1024 * 1024                  # same limit as the Streamlit app
SIDES = ("party_a", "party_b")


# ------------------------------------------------------------------ response models
# These describe the JSON for /docs. extra="allow" keeps any field the pipeline adds later.
class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class Health(BaseModel):
    status: Literal["ok"]
    llm_backend: str = Field(description="`gemini` or `ollama`, from LLM_BACKEND.")
    llm_model: str
    gemini_api_key_set: bool = Field(description="False means /analyze will answer 503 (Gemini backend).")
    search_model_loaded: bool = Field(description="The embedding model loads on the first analysis.")


class OverallRisk(BaseModel):
    level: Literal["Low", "Medium", "High"]
    score: float = Field(description="0 to 3: the average of this party's 3 riskiest clauses.")


class Summary(BaseModel):
    contract_type: str
    party_names: dict[str, str] = Field(description="Names for `party_a` (first party) and `party_b`.")
    clause_types_found: list[str] = Field(description="Which of the 15 clause types the contract contains.")
    overall: dict[str, OverallRisk] = Field(description="Overall risk for `party_a` and `party_b`.")
    rewrites_requested: int = Field(description="Medium/High clauses that should get a rewrite.")
    rewrites_returned: int


class ClauseExtraction(_Open):
    clause: str
    found: bool
    quotes: list[str] = Field(description="Exact text from the contract; every quote is checked word for word.")
    spans: list[list[int]] = Field(description="Character [start, end] of each quote in the contract text.")
    quote: str = Field(description="The first quote (kept for older clients).")
    span: Optional[list[int]] = None
    quotes_given: int = Field(description="Quotes the LLM returned.")
    quotes_fake: int = Field(description="Quotes thrown out because they were not in the contract.")
    made_up: bool
    missing_from_answer: bool


class BreakdownItem(_Open):
    parameter: str = Field(description="A rubric question, e.g. `payer`.")
    value: Any = Field(description="The LLM's answer to it.")
    value_score: Optional[float] = None
    weight: Optional[float] = None
    points: Optional[float] = None


class ClauseRisk(_Open):
    clause_type: str
    score: float
    level: Literal["Low", "Medium", "High"]
    override: Optional[str] = Field(None, description="A rubric rule that set the level directly, if one fired.")
    unclear: list[str] = Field(description="Rubric questions the clause does not answer (counted as middle risk).")
    breakdown: list[BreakdownItem]
    explanation: Optional[str] = None


class MissingClause(_Open):
    clause_type: str
    flag: Literal["warn", "good", "info"] = Field(description="Is the absence bad (`warn`), good, or neutral?")
    message: str


class PartyReport(_Open):
    contract_type: str
    overall_score: float
    overall_level: Literal["Low", "Medium", "High"]
    counts: dict[str, int] = Field(description="How many clauses are High / Medium / Low.")
    clauses: dict[str, ClauseRisk]
    missing: list[MissingClause]


class Rated(_Open):
    contract: str
    party_names: dict[str, str]
    contract_type: str
    ai_answers: dict[str, dict[str, Any]] = Field(description="The LLM's raw answers to the rubric questions.")
    invalid_answers: list[Any]
    report: dict[str, PartyReport] = Field(description="Risk report for `party_a` and `party_b`.")


class Rewrite(_Open):
    why_risky: str = Field(description="Plain-English explanation for that party.")
    suggested_wording: str = Field(description="A fairer version of the clause.")
    what_changed: Optional[str] = None


class LLMUsage(BaseModel):
    backend: str
    model: str
    new_calls: int = Field(description="LLM calls made for this request (at most 3).")
    cached_calls: int = Field(description="Answers served from data/llm_cache (free).")


class AnalyzeResponse(BaseModel):
    file: str
    words: int
    pages: Optional[int] = Field(None, description="Only for PDF uploads.")
    summary: Summary
    extraction: dict[str, ClauseExtraction] = Field(description="One entry for each of the 15 clause types.")
    rated: Rated
    rewrites: dict[str, dict[str, Rewrite]] = Field(
        description="For each party, a rewrite for each of its Medium/High clauses.")
    rewrite_on: bool
    rewrite_error: Optional[str] = Field(None, description="Set if only the rewrite step failed; scores are kept.")
    seconds: dict[str, float] = Field(description="Time spent on each step.")
    llm: LLMUsage
    text: Optional[str] = Field(None, description="The cleaned contract text, if `include_text` was set.")


class ErrorResponse(BaseModel):
    detail: str


# A real (shortened) answer for the CUAD contract SUNTRONCORP_05_17_2006-EX-10.22-MAINTENANCE AGREEMENT
_LD_QUOTE = ("The Investor, the Agent and the Lenders hereby acknowledge and agree that (a) an amount "
             "equal to the lesser of (i) the full amount of each Required Capital Contribution that has "
             "not been made by the Investor and (ii) the then-outstanding balance of the Obligations, "
             "represents a reasonable estimate of the damages which the Agent and the Lenders will "
             "sustain upon the occurrence of an Maintenance Event of Default hereunder, and (b) such "
             "lesser amount will be the full, agreed and liquidated damages resulting from the "
             "occurrence of any Maintenance Event of Default hereunder.")
EXAMPLE = {
    "file": "SUNTRONCORP_05_17_2006-EX-10.22-MAINTENANCE AGREEMENT.txt",
    "words": 4818,
    "summary": {
        "contract_type": "services",
        "party_names": {"party_a": "THAYER EQUITY INVESTORS IV, L.P.", "party_b": "U.S. BANK NATIONAL ASSOCIATION"},
        "clause_types_found": ["Minimum Commitment", "Governing Law", "Liquidated Damages"],
        "overall": {"party_a": {"level": "Medium", "score": 1.96}, "party_b": {"level": "Low", "score": 0.33}},
        "rewrites_requested": 2,
        "rewrites_returned": 2,
    },
    "extraction": {
        "Liquidated Damages": {
            "clause": "Liquidated Damages", "found": True, "quotes": [_LD_QUOTE], "spans": [[5964, 6540]],
            "quote": _LD_QUOTE, "span": [5964, 6540], "quotes_given": 1, "quotes_fake": 0,
            "made_up": False, "missing_from_answer": False},
        "Non-Compete": {
            "clause": "Non-Compete", "found": False, "quotes": [], "spans": [], "quote": "", "span": None,
            "quotes_given": 0, "quotes_fake": 0, "made_up": False, "missing_from_answer": False},
    },
    "rated": {
        "contract": "SUNTRONCORP_05_17_2006-EX-10.22-MAINTENANCE AGREEMENT",
        "party_names": {"party_a": "THAYER EQUITY INVESTORS IV, L.P.", "party_b": "U.S. BANK NATIONAL ASSOCIATION"},
        "contract_type": "services",
        "ai_answers": {"Liquidated Damages": {"payer": "party_a", "amount": "remaining_fees_or_multiple",
                                              "trigger": "any_breach_or_restriction"}},
        "invalid_answers": [],
        "report": {
            "party_a": {
                "contract_type": "services", "overall_score": 1.96, "overall_level": "Medium",
                "counts": {"High": 1, "Medium": 1, "Low": 1},
                "clauses": {"Liquidated Damages": {
                    "clause_type": "Liquidated Damages", "score": 3.0, "level": "High", "override": None,
                    "unclear": [],
                    "breakdown": [
                        {"parameter": "payer", "value": "you", "value_score": 3, "weight": 0.4, "points": 1.2},
                        {"parameter": "amount", "value": "remaining_fees_or_multiple", "value_score": 3,
                         "weight": 0.35, "points": 1.05},
                        {"parameter": "trigger", "value": "any_breach_or_restriction", "value_score": 3,
                         "weight": 0.25, "points": 0.75}],
                    "explanation": "Main drivers: payer = you, amount = remaining_fees_or_multiple."}},
                "missing": [{"clause_type": "Cap On Liability", "flag": "warn",
                             "message": "No limit on liability found: there is no ceiling on what either "
                                        "side can claim."}],
            },
        },
    },
    "rewrites": {
        "party_a": {"Liquidated Damages": {
            "why_risky": ("This clause forces you to pay a massive penalty based on unpaid capital "
                           "contributions or outstanding loan balances if any Maintenance Event of Default "
                           "occurs. Because this amount can be extremely high, you risk losing substantial "
                           "funds immediately upon a breach without regard to the actual harm suffered. This "
                           "leaves you vulnerable to severe financial loss for minor or technical "
                           "infractions."),
            "suggested_wording": ("THAYER EQUITY INVESTORS IV, L.P., the Agent and the Lenders hereby acknowledge "
                                   "and agree that upon the occurrence of a Maintenance Event of Default hereunder, "
                                   "the damages sustained by the Agent and the Lenders shall be limited to [15] "
                                   "percent of the actual and direct provable losses resulting from such default, "
                                   "which amount shall be the full and agreed liquidated damages."),
            "what_changed": ("Replaced the high penalty tied to unmade contributions with a reasonable "
                              "percentage cap on actual provable losses.")}},
        "party_b": {},
    },
    "rewrite_on": True,
    "rewrite_error": None,
    "seconds": {"search": 2.6, "extract": 2.7, "score": 5.3, "rewrite": 3.3},
    "llm": {"backend": "gemini", "model": "gemini-3.5-flash-lite", "new_calls": 3, "cached_calls": 0},
}

ERRORS = {
    413: {"model": ErrorResponse, "description": "File is larger than 50 MB."},
    415: {"model": ErrorResponse, "description": "Not a .pdf or .txt file."},
    422: {"description": "Fewer than 150 words of text (e.g. a scanned PDF), or a malformed request."},
    502: {"model": ErrorResponse, "description": "The LLM call failed (e.g. daily Gemini quota used up)."},
    503: {"model": ErrorResponse, "description": "GEMINI_API_KEY is not set in the container."},
}
OK_EXAMPLE = {200: {"content": {"application/json": {"example": EXAMPLE}}}}


# ------------------------------------------------------------------ app
DESCRIPTION = """
Upload a contract and find out **which clauses are risky, for whom, and how to make them fairer**.

Each analysis runs four steps:

| Step | What happens | LLM calls |
|------|--------------|-----------|
| 1. Search  | A small embedding model (all-MiniLM-L6-v2 + keywords) finds candidate passages for 15 clause types | 0 |
| 2. Extract | The LLM quotes each clause; every quote is checked word for word against the contract | 1 |
| 3. Score   | The LLM answers the risk rubric's questions; the rubric gives Low / Medium / High for **both** parties | 1 |
| 4. Rewrite | Plain-English reasons and fairer wording for every Medium or High clause | 1 |

So one contract costs at most 3 LLM calls, and every answer is cached: analysing the same contract again is free.

**Try it:** open `POST /analyze` below, click **Try it out**, choose a `.pdf` or `.txt` contract and press **Execute**.
A new contract takes about 15 seconds.

Prefer a visual report? The Streamlit app runs in the same container at
[http://localhost:8501](http://localhost:8501).
"""

TAGS = [
    {"name": "Analyze", "description": "Run the full pipeline on a contract and get the risk report as JSON."},
    {"name": "Status", "description": "Check that the API is up and configured."},
]

app = FastAPI(
    title="🚩 Contract Red-Flagger API",
    description=DESCRIPTION,
    version="1.0.0",
    openapi_tags=TAGS,
    swagger_ui_parameters={
        "tryItOutEnabled": True,            # no extra click before Execute
        "defaultModelsExpandDepth": 0,      # keep the schema list at the bottom collapsed
        "displayRequestDuration": True,
        "syntaxHighlight": {"theme": "obsidian"},
    },
)

# llm.py keeps module-level state (rate-limit timer, call counters), and the free Gemini tier
# allows ~15 requests/minute, so contracts are analysed one at a time.
_pipeline_lock = threading.Lock()
_retriever = None
_retriever_lock = threading.Lock()


def get_retriever():
    global _retriever
    with _retriever_lock:
        if _retriever is None:
            from retrieval import Retriever
            _retriever = Retriever()
    return _retriever


class _UseThese:
    """Hands analyze_contract() the passages the search step already found (as in app.py)."""
    def __init__(self, top):
        self.top = top

    def retrieve(self, text):
        return self.top


def run_pipeline(text, name, do_rewrite=True, include_text=False):
    """search -> extract -> score -> rewrite. Mirrors run_pipeline() in app.py."""
    before = dict(llm.STATS)
    t = {}

    t0 = time.time()
    top = get_retriever().retrieve(text)
    t["search"] = time.time() - t0

    t0 = time.time()
    extraction = analyze_contract(text, _UseThese(top))
    t["extract"] = time.time() - t0

    t0 = time.time()
    rated = rate_contract(text, extraction, title=os.path.splitext(name)[0])
    t["score"] = time.time() - t0

    rewrites, rewrite_error = {s: {} for s in SIDES}, None
    if do_rewrite:
        t0 = time.time()
        try:
            rewrites = rewrite_contract(rated, extraction)
        except Exception as e:                       # keep the scores even if this step fails
            rewrite_error = f"{type(e).__name__}: {e}"
        t["rewrite"] = time.time() - t0

    found = [c for c in CLAUSE_TYPES if extraction[c]["found"]]
    out = {
        "file": name,
        "words": len(text.split()),
        "summary": {
            "contract_type": rated["contract_type"],
            "party_names": rated["party_names"],
            "clause_types_found": found,
            "overall": {s: {"level": rated["report"][s]["overall_level"],
                            "score": rated["report"][s]["overall_score"]} for s in SIDES},
            "rewrites_requested": len(targets(rated)) if do_rewrite else 0,
            "rewrites_returned": sum(len(v) for v in rewrites.values()),
        },
        "extraction": extraction,
        "rated": rated,
        "rewrites": rewrites,
        "rewrite_on": do_rewrite,
        "rewrite_error": rewrite_error,
        "seconds": {k: round(v, 1) for k, v in t.items()},
        "llm": {"backend": llm.BACKEND, "model": llm.model_name(),
                "new_calls": llm.STATS["calls"] - before["calls"],
                "cached_calls": llm.STATS["cached"] - before["cached"]},
    }
    if include_text:
        out["text"] = text
    return out


def analyze(text, name, do_rewrite, include_text=False, pages=None):
    if len(text.split()) < MIN_WORDS:
        raise HTTPException(422, f"Only {len(text.split())} words of text were read (need at least "
                                 f"{MIN_WORDS}). A scanned PDF has no text layer: run OCR first, or send "
                                 f"the text to /analyze/text.")
    if llm.BACKEND == "gemini" and not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(503, "GEMINI_API_KEY is not set. Pass it to the container with "
                                 "`docker run -e GEMINI_API_KEY=...` or `--env-file .env`, "
                                 "or set LLM_BACKEND=ollama.")
    with _pipeline_lock:
        try:
            res = run_pipeline(text, name, do_rewrite, include_text)
        except RuntimeError as e:                    # quota used up, retries exhausted
            raise HTTPException(502, f"LLM call failed: {e}") from e
        except Exception as e:                       # network, bad model output, ...
            raise HTTPException(502, f"{type(e).__name__}: {e}") from e
    if pages is not None:
        res["pages"] = pages
    return res


# ------------------------------------------------------------------ endpoints
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health", tags=["Status"], summary="Health check", response_model=Health)
def health():
    """Is the API running, which LLM it uses, and is the API key set."""
    return {
        "status": "ok",
        "llm_backend": llm.BACKEND,
        "llm_model": llm.model_name(),
        "gemini_api_key_set": bool(os.getenv("GEMINI_API_KEY")),
        "search_model_loaded": _retriever is not None,
    }


@app.post("/analyze", tags=["Analyze"], summary="Analyze an uploaded contract (PDF or TXT)",
          response_model=AnalyzeResponse,
          responses={**OK_EXAMPLE, **ERRORS})
def analyze_file(
    file: UploadFile = File(..., description="The contract: a `.pdf` with a text layer, or a `.txt` file."),
    rewrite: bool = Form(True, description="Explain risky clauses and suggest fairer wording (1 extra LLM call)."),
    include_text: bool = Form(False, description="Also return the contract text as read from the file."),
):
    """Upload a contract and get the full risk report.

    Start with **`summary`**: overall risk for each party and which clause types were found.
    Details are in `extraction` (quotes), `rated` (rubric scores) and `rewrites` (fairer wording).
    """
    name = file.filename or "contract.txt"
    if not name.lower().endswith((".pdf", ".txt")):
        raise HTTPException(415, "Only .pdf and .txt files are supported.")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 50 MB.")
    try:
        text, pages = file_to_text(name, data)
    except Exception as e:
        raise HTTPException(400, f"Could not read this file: {type(e).__name__}: {e}") from e
    return analyze(text, name, rewrite, include_text, pages)


class TextRequest(BaseModel):
    text: str = Field(..., description="The full contract text (at least 150 words).")
    name: str = Field("pasted contract", description="Contract title; used to guess the contract type.")
    rewrite: bool = Field(True, description="Explain risky clauses and suggest fairer wording.")
    include_text: bool = Field(False, description="Also return the cleaned contract text.")

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "text": "THIS SUPPLY AGREEMENT is made between Acme Corp. (\"Supplier\") and Beta LLC "
                "(\"Customer\") ... (paste the whole contract, at least 150 words)",
        "name": "Supply Agreement",
        "rewrite": True,
        "include_text": False,
    }]})


@app.post("/analyze/text", tags=["Analyze"], summary="Analyze contract text sent as JSON",
          response_model=AnalyzeResponse, responses={**OK_EXAMPLE, **ERRORS})
def analyze_text(req: TextRequest):
    """Same as `POST /analyze`, but the contract text is sent in a JSON body."""
    return analyze(tidy(req.text), req.name, req.rewrite, req.include_text)
