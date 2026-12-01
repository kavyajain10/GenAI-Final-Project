"""Step 5: check that a quote from the LLM really appears in the contract.

    quote_is_real(quote, contract)  -> True / False
    find_quote(quote, contract)     -> (start, end) character offsets in the
                                       ORIGINAL contract text, or None

Both sides are normalised first: curly quotes and dashes become plain ASCII,
all whitespace (spaces, line breaks, tabs) collapses to one space, and case is
ignored. A quote with "..." in it is split into parts; every part must appear,
in order.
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
            if prev_space:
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


def find_quote(quote, contract):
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
            return None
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
    for q in real:
        assert quote_is_real(q, contract), q
    for q in fake:
        assert not quote_is_real(q, contract), q
    s, e = find_quote(real[0], contract)
    assert contract[s:e].startswith("Distributor") and contract[s:e].endswith("Territory")
    print("quote_check: all", len(real) + len(fake), "tests passed")
