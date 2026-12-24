"""Write data/patterns.json: every regex the Python front end uses, with its `re`
flags (Python values: re.I = 2, re.S = 16) and dialect ("re" or the `regex` module)."""
import json, re
from pathlib import Path

import regex, spacy

nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
t = nlp.tokenizer
pats = []


def add(p, flags=0, dialect="re", src=""):
    (re if dialect == "re" else regex).compile(p, flags)
    pats.append({"pattern": p, "pyflags": int(flags), "dialect": dialect, "source": src})


I, S = re.I, re.S
add(t.prefix_search.__self__.pattern, 0, "re", "spacy prefix_search")
add(t.suffix_search.__self__.pattern, 0, "re", "spacy suffix_search")
add(t.infix_finditer.__self__.pattern, 0, "re", "spacy infix_finditer")
add(t.url_match.__self__.pattern, 0, "re", "spacy url_match")
add(r"^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\d?[,.]?\d)+|[-_]+|['‘’]{2,}|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*|[^-_\p{L}'‘’\d]|['‘’]+$",
    0, "regex", "misaki subtokenize")
for p in [r'\[([^\]]+)\]\(([^\)]*)\)', r'(?i)vs\.?$', r'([bcdgklmnprstvxz])\1ing$|cking$', r"[a-z']+$",
          r'[^a-z]+', r'^[0-9]+$']:
    add(p, 0, "re", "misaki en.py")
letters = re.escape("AIOWYbdfhijklmnpstuvwz'-.BCDEFGHJKLMNPQRSTUVXZacegoqrxy")
add(rf"(\d+)|([{letters}]+)|(.)", S, "re", "english.py Fallback._pieces")
add(r"(?<=[.!?…।])\s+|(?<=[。！？])", 0, "re", "frontend SENT_MULTI")
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
UNITS = ["km", "mi", "cm", "mm", "kg", "lb", "lbs", "oz", "ml", "l", "ft", "in", "hr", "hrs", "min", "mins",
         "sec", "secs", "ms", "gb", "mb", "kb", "tb", "hz", "khz", "mhz", "ghz", "kw", "mph", "kph"]
ROMAN_CTX = r"(?:chapter|section|part|volume|book|act|phase|appendix|world war|type|class|figure|table|step|stage)"
for p, f in [
    (r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", 0), (r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b", 0),
    (r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b", I),
    (r"\b(\d{1,2}):(\d{2})(?:\s*([ap]\.?m\.?))?", I), (r"\b(\d{1,2})\s*([ap])\.?m\.?(?![a-z])", I),
    (r"\D", 0), (r"\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]?\d{0,4}\b", 0),
    (r"\$\s?(\d[\d,]*(?:\.\d+)?)(?:\s?([KkMmBbTt])\b)?", 0), (r"\b(\d[\d,]*(?:\.\d+)?)\s*([KMBT])\b", 0),
    (r"\b(\d{1,3})/(\d{1,3})\b", 0), (r"\b(\d+)\.(\d+)\.(\d+)\b", 0),
    (r"\b(\d[\d,]*(?:\.\d+)?)\s?(" + "|".join(sorted(UNITS, key=len, reverse=True)) + r")\b", I),
    (r"([-−]?[\d.]+)\s?°\s?([CF])\b", 0),
    (r"\bSt\.\s+(?=[A-Z])", 0), (r"\bSt\.(?=\s*$)", 0), (r"\bSt\.(?=\s*[\"'\)])", 0), (r"\bSt\.(?!\s+[A-Z])", 0),
    (r"\bAve\.", 0), (r"\bNo\.\s*(?=\d)", 0), (r"\bMon\.", 0), (r"\bmr\.", I),
    (rf"\b({ROMAN_CTX})\s+([IVX]{{1,4}})\b", I), (r"\b(\d+)(?:st|nd|rd|th)\b", I),
    (r"\b(\d+)\s?[-–—]\s?(\d+)\b", 0), (r"\d{4}", 0), (r"(?<![\w.])[-−](\d)", 0), (r"\b\d[\d,]*(?:\.\d+)?\b", 0),
    (r"[_*`^|\\/\[\]{}<>]", 0), (r"\s+([.,!?;])", 0), (r"([.,!?;])(?=[^\s\"',.!?;])", 0), (r"\s{2,}", 0),
    (r"https?://\S+|www\.\S+", 0), (r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", 0), (r"\be\.\s?g\.", I), (r"\bi\.\s?e\.", I),
    (r"\betc\.", I), (r"\bvs\.?\b", I)]:
    add(p, f, "re", "tts_norm.py")
(Path(__file__).resolve().parent / "data/patterns.json").write_text(json.dumps(pats, ensure_ascii=False, indent=0), encoding="utf-8")
print(len(pats), "patterns")
