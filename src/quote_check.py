"""Step 5: check that a quote from the LLM really appears in the contract.

    quote_is_real(quote, contract)  -> True / False
    find_quote(quote, contract)     -> (start, end) character offsets in the
                                       ORIGINAL contract text, or None

Both sides are normalised first: curly quotes and dashes become plain ASCII,
all whitespace (spaces, line breaks, tabs) collapses to one space, and case is
ignored. A quote with "..." in it is split into parts; every part must appear,
in order.

If the exact match fails, a second, word-level check allows the CONTRACT to
have a few extra words inside the quoted passage (CUAD texts often have page
footers like "40 Source: AIMMUNE THERAPEUTICS, INC., 8-K" in the middle of a
clause, or the model drops a word). Every word of the quote must still appear,
in order, so a quote with invented words still fails. Set allow_gaps=False to
turn this off.
"""
import re

_CHAR_MAP = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
    "–": "-", "—": "-", "‒": "-", "−": "-", "­": "",
    " ": " ",
}
_ELLIPSIS = re.compile(r"\s*(?:\.\s*\.\s*\.|…)\s*")
MIN_PART_CHARS = 15        # ignore tiny fragments around "..."


def _hyphen_break(text, i, out):
    """True for the space in a word that a PDF split over a line with a hyphen ("NON-\nCOMPETITION"):
    letter + hyphen, then at most one line break, then a letter. Page numbers ("-13-") and
    paragraph breaks are left alone."""
    if len(out) < 2 or out[-1] != "-" or not out[-2].isalpha():
        return False
    j = i
    while j < len(text) and text[j].isspace():
        j += 1
    return text[i:j].count("\n") <= 1 and j < len(text) and text[j].isalpha()


def _normalise_with_map(text):
    """Return (normalised_text, index_map) where index_map[i] is the position in
    `text` of normalised character i."""
    out, idx = [], []
    prev_space = True                      # drops leading whitespace
    for i, ch in enumerate(text):
        ch = _CHAR_MAP.get(ch, ch)
        if ch == "":
            continue
        if ch.isspace():
            if prev_space or _hyphen_break(text, i, out):
                continue
            ch, prev_space = " ", True
        else:
            prev_space = False
        out.append(ch.lower())
        idx.append(i)
    if out and out[-1] == " ":
        out.pop(); idx.pop()
    return "".join(out), idx


def normalise(text):
    return _normalise_with_map(text)[0]


MAX_GAP_WORDS = 15         # extra contract words allowed between two quote words
MAX_TOTAL_GAP = 0.3        # ... and in total, as a share of the quote's length
_WORD = re.compile(r"[a-z0-9]+(?:['$%.,-][a-z0-9]+)*|\$|%")


def _gap_match(quote, contract):
    q = _WORD.findall(normalise(quote.replace("...", " ").replace("\u2026", " ")))
    if len(q) < 8:
        return None
    norm_c, idx = _normalise_with_map(contract)
    words = [(m.group(), m.start(), m.end()) for m in _WORD.finditer(norm_c)]
    budget = max(MAX_GAP_WORDS, int(MAX_TOTAL_GAP * len(q)))
    for i, (w, _, _) in enumerate(words):
        if w != q[0]:
            continue
        j, skipped, ok = i, 0, True
        for qw in q[1:]:
            k = j + 1
            while k < len(words) and k - j - 1 <= MAX_GAP_WORDS and words[k][0] != qw:
                k += 1
            if k >= len(words) or words[k][0] != qw:
                ok = False
                break
            skipped += k - j - 1
            if skipped > budget:
                ok = False
                break
            j = k
        if ok:
            return idx[words[i][1]], idx[words[j][2] - 1] + 1
    return None


def find_quote(quote, contract, allow_gaps=True):
    """Character span of `quote` in `contract`, or None if it isn't there."""
    if not quote or not quote.strip():
        return None
    norm_c, idx = _normalise_with_map(contract)
    parts = [normalise(p).strip(" \"'") for p in _ELLIPSIS.split(quote)]
    parts = [p for p in parts if len(p) >= MIN_PART_CHARS] or \
            [p for p in parts if p]
    if not parts:
        return None

    pos, first = 0, None
    for p in parts:
        j = norm_c.find(p, pos)
        if j < 0:
            return _gap_match(quote, contract) if allow_gaps else None
        if first is None:
            first = j
        pos = j + len(p)
    return idx[first], idx[pos - 1] + 1


def quote_is_real(quote, contract):
    return find_quote(quote, contract) is not None


if __name__ == "__main__":
    # Quick tests: python src/quote_check.py
    contract = ("12.1  Non-Competition.  During the Term, Distributor shall not\n"
                "  sell any product that competes with the “Products” in the\n\n"
                "Territory — including   online sales.")
    real = [
        "Distributor shall not sell any product that competes with the \"Products\" in the Territory",
        "DURING THE TERM, DISTRIBUTOR SHALL NOT SELL",                   # case
        "During the Term, Distributor shall not sell any product ... including online sales.",  # ellipsis
        "Territory - including online sales.",                          # em dash vs hyphen
    ]
    fake = [
        "Distributor shall not sell any product that competes with the Products anywhere in the world",
        "During the Term, Supplier shall not sell",
        "",
        "including online sales ... During the Term",                    # parts out of order
    ]
    real.append("sell any product that competes with the Products in the Territory including online sales")  # page-break style gap
    contract2 = "Aimmune will be entitled, during the period 40\n\nSource: AIMMUNE THERAPEUTICS, INC., 8-K, 2/5/2020\n\nending on the last day"
    assert quote_is_real("Aimmune will be entitled, during the period ending on the last day", contract2)
    # a PDF line break right after a hyphen ("NON-\nCOMPETITION") must not hide a real quote
    contract3 = "FOR ANY BREACH OF SECTION 2.3 (NON-\nCOMPETITION), SECTION 7 (INTELLECTUAL PROPERTY) SHALL BE\nUNLIMITED."
    assert quote_is_real("for any breach of Section 2.3 (Non-Competition), Section 7 (Intellectual Property) shall be unlimited.", contract3)
    assert quote_is_real("BREACH OF SECTION 2.3 (NON- COMPETITION)", contract3)
    assert not quote_is_real("Aimmune will be entitled, during the period ending on the first day", contract2)
    assert not find_quote("Aimmune will be entitled, during the period ending on the last day", contract2, allow_gaps=False)
    for q in real:
        assert quote_is_real(q, contract), q
    for q in fake:
        assert not quote_is_real(q, contract), q
    s, e = find_quote(real[0], contract)
    assert contract[s:e].startswith("Distributor") and contract[s:e].endswith("Territory")
    print("quote_check: all", len(real) + len(fake), "tests passed")
