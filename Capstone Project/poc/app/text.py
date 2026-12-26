"""Shared text helpers: tokenizer, token estimate, PII patterns."""
import re

STOP = set("""a an the of to in on for and or is are was were be been do does did i me my we our you your it its this that
with at by from as if how what when where which who can may will shall must not no yes per than then there get gets have has
many much about also tell please give
في من على إلى عن هل ما ماذا كم هو هي أن او أو و""".split())

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_AR_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")


def normalize(text):
    text = _AR_DIACRITICS.sub("", text.lower())
    return text.translate(str.maketrans("أإآىة", "ااايه"))   # alef / ya / ta-marbuta forms


def _stem(tok):
    if tok.isascii():
        for suf in ("ing", "es", "s"):
            if len(tok) > len(suf) + 3 and tok.endswith(suf):
                return tok[: -len(suf)]
    elif tok.startswith("ال") and len(tok) > 4:
        return tok[2:]
    return tok


def tokens(text):
    return [_stem(t) for t in _TOKEN.findall(normalize(text)) if t not in STOP and len(t) > 1]


def est_tokens(text):
    """Cheap token estimate (about 4 characters per token)."""
    return max(1, len(text) // 4)


PII_PATTERNS = [
    ("IBAN", re.compile(r"\bSA\d{22}\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?966|0)5\d{8}(?!\d)")),
    ("NATIONAL_ID", re.compile(r"(?<!\d)[12]\d{9}(?!\d)")),
]


def mask_pii(text):
    """Replace PII with typed placeholders. Returns (masked_text, kinds_found)."""
    found = []
    for kind, pat in PII_PATTERNS:
        if pat.search(text):
            found.append(kind)
            text = pat.sub(f"[{kind}]", text)
    return text, found
