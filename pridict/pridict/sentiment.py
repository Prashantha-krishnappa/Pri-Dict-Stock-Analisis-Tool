"""Basic news sentiment.

Headlines are fetched from the Google News RSS feed (same source as the original
notebook) and scored with a small finance lexicon (English + a few Hindi terms).

Honest limitations
  * The score is DISPLAYED as context; it is NOT an input to the ML model,
    because no historical news archive was available to train on. (The original
    notebook copied one current score onto 7 years of history, which carries no
    information, and its Hindi scorer was a heuristic on embedding means.)
  * A lexicon scorer is crude: it can't read context or sarcasm.
  * Optional: set SENTIMENT_BACKEND=finbert (needs `pip install transformers torch`)
    to score English headlines with ProsusAI/finbert instead. That path downloads
    a model on first use and was NOT exercised in the build environment.
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import requests

from . import config

POSITIVE = {
    "surge", "surges", "surged", "jump", "jumps", "jumped", "rally", "rallies", "gain", "gains", "gained",
    "rise", "rises", "rose", "soar", "soars", "beat", "beats", "record", "upgrade", "upgrades", "upgraded",
    "profit", "profits", "growth", "strong", "stronger", "bullish", "outperform", "outperforms", "buy",
    "boost", "boosts", "expands", "expansion", "wins", "win", "order", "orders", "dividend", "buyback",
    "recovery", "recovers", "upbeat", "optimistic", "positive", "high", "highs", "rebound", "rebounds",
    "तेजी", "उछाल", "मुनाफा", "बढ़त", "बढ़ा", "रिकॉर्ड", "लाभ", "मजबूत",
}
NEGATIVE = {
    "fall", "falls", "fell", "drop", "drops", "dropped", "plunge", "plunges", "slump", "slumps", "loss",
    "losses", "miss", "misses", "missed", "downgrade", "downgrades", "downgraded", "weak", "weaker",
    "bearish", "underperform", "sell", "probe", "fraud", "penalty", "fine", "fined", "lawsuit", "layoffs",
    "cut", "cuts", "decline", "declines", "crash", "concern", "concerns", "risk", "warning", "slowdown",
    "debt", "default", "resign", "resigns", "negative", "low", "lows", "tumble", "tumbles",
    "गिरावट", "नुकसान", "घाटा", "गिरा", "कमजोर", "मंदी", "जुर्माना",
}
NEGATORS = {"not", "no", "never", "without", "fails", "failed"}
# Split on whitespace/punctuation. (\w would shred Devanagari: vowel signs are not word chars.)
_TOKEN = re.compile(r"[^\s.,;:!?\"“”‘’()\[\]{}|/\\–—\-]+")


def score_headline(text: str) -> float:
    """Return a score in [-1, 1] for one headline (lexicon method)."""
    tokens = [t.lower() for t in _TOKEN.findall(text)]
    pos = neg = 0
    for i, tok in enumerate(tokens):
        flip = i > 0 and tokens[i - 1] in NEGATORS
        if tok in POSITIVE:
            neg, pos = (neg + 1, pos) if flip else (neg, pos + 1)
        elif tok in NEGATIVE:
            pos, neg = (pos + 1, neg) if flip else (pos, neg + 1)
    total = pos + neg
    return 0.0 if total == 0 else (pos - neg) / total


def _finbert_scorer():
    from transformers import pipeline  # optional heavy dependency
    clf = pipeline("text-classification", model="ProsusAI/finbert", top_k=None)

    def score(text: str) -> float:
        out = {d["label"].lower(): d["score"] for d in clf(text[:512])[0]}
        return out.get("positive", 0.0) - out.get("negative", 0.0)
    return score


_finbert = None


def _scorer():
    global _finbert
    if os.environ.get("SENTIMENT_BACKEND", "lexicon").lower() == "finbert":
        if _finbert is None:
            _finbert = _finbert_scorer()
        return _finbert, "finbert"
    return score_headline, "lexicon"


def fetch_headlines(query: str, lang: str = "en", n: int = 10, timeout: int = 8) -> list[str]:
    """Google News RSS headlines. Raises requests.RequestException on network problems."""
    if config.OFFLINE:
        raise requests.ConnectionError("offline mode (PRIDICT_OFFLINE=1)")
    q = quote_plus(query)
    if lang == "en":
        url = f"https://news.google.com/rss/search?q={q}+stock+india&hl=en&gl=IN&ceid=IN:en"
    else:
        url = f"https://news.google.com/rss/search?q={q}&hl=hi&gl=IN&ceid=IN:hi"
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 Pri-Dict"})
    r.raise_for_status()
    return parse_rss_titles(r.text, n)


def parse_rss_titles(xml_text: str, n: int = 10) -> list[str]:
    root = ET.fromstring(xml_text)
    return [(it.findtext("title") or "").strip() for it in root.iter("item")][:n]


def label_for(score: float) -> str:
    return "Positive" if score > 0.15 else "Negative" if score < -0.15 else "Neutral"


def analyse(ticker: str, headlines: list[tuple[str, str]] | None = None) -> dict:
    """Aggregate sentiment for a ticker. `headlines` may be injected (tests / offline demos)."""
    name = config.UNIVERSE.get(ticker, (ticker.split(".")[0], ""))[0]
    note = None
    if headlines is None:
        headlines = []
        try:
            headlines += [("en", h) for h in fetch_headlines(name, "en", 10)]
            headlines += [("hi", h) for h in fetch_headlines(name, "hi", 5)]
        except (requests.RequestException, ET.ParseError) as e:
            note = f"News feed unavailable ({type(e).__name__}); sentiment not computed."
            headlines = []

    if not headlines:
        return {"available": False, "score": None, "label": "Unavailable", "n_headlines": 0,
                "headlines": [], "backend": None,
                "note": note or "No headlines found.", "used_in_model": False}

    score_fn, backend = _scorer()
    items = []
    for lang, h in headlines:
        s = score_headline(h) if lang == "hi" and backend == "finbert" else score_fn(h)
        items.append({"headline": h, "lang": lang, "score": round(float(s), 3)})
    mean = sum(i["score"] for i in items) / len(items)
    return {"available": True, "score": round(mean, 3), "label": label_for(mean),
            "n_headlines": len(items), "headlines": items[:8], "backend": backend,
            "note": "Context only; not an input to the prediction model.", "used_in_model": False}
