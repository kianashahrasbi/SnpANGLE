import hashlib
import json
from pathlib import Path
from diskcache import Cache

CACHE_ROOT = Path(__file__).parent / "cache"
_articles_cache = Cache(str(CACHE_ROOT / "articles"))
_extractions_cache = Cache(str(CACHE_ROOT / "extractions"))


# Article cache
def _article_key(pmid):
    return f"article:{pmid}"


def get_articles(pmids):
    """Returns {pmid: article_dict} for whichever of the given PMIDs are
    already cached. Missing ones are simply absent from the result."""
    found = {}
    for pmid in pmids:
        val = _articles_cache.get(_article_key(pmid))
        if val is not None:
            found[pmid] = val
    return found


def save_articles(articles):
    for a in articles:
        if a and a.get("pmid"):
            _articles_cache.set(_article_key(a["pmid"]), a)


# Rule-based extraction cache
# extract_rulebased() runs a full spaCy NLP pass per abstract, which is the
# slow step — caching it (not just the raw article fetch) is what actually
# lets a repeated search skip re-processing already-seen PMIDs.
def _rulebased_key(pmid):
    return f"rulebased:{pmid}"


_NO_ASSOC = {"__no_associations__": True}


def get_rulebased_batch(pmids):
    """Returns {pmid: result_or_None} for whichever PMIDs already have a
    cached rule-based extraction. result is None if that abstract was
    previously found to have no significant SNP associations."""
    found = {}
    for pmid in pmids:
        val = _extractions_cache.get(_rulebased_key(pmid))
        if val is not None:
            found[pmid] = None if val == _NO_ASSOC else val
    return found


def save_rulebased(pmid, result):
    _extractions_cache.set(_rulebased_key(pmid), _NO_ASSOC if result is None else result)


# LangExtract extraction cache
def fields_signature(prompt: str, fields: list) -> str:
    """Hash the prompt text + field list into a short, stable signature."""
    blob = json.dumps({"prompt": prompt, "fields": fields}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def extraction_key(pmid, model, sig):
    return f"extract:{pmid}|{model}|{sig}"


def get_extraction(pmid, model, sig):
    return _extractions_cache.get(extraction_key(pmid, model, sig))


def save_extraction(pmid, model, sig, rows):
    _extractions_cache.set(extraction_key(pmid, model, sig), rows)


# LangExtract per-(pmid, tier) memoization for notebook-driven batch runs
# (e.g. cost_efficiency_analysis.ipynb's Part 4/5 comparisons), which call
# extract_langextract() directly rather than through the prompt/field
# signature scheme get_extraction()/save_extraction() above are for. Good
# enough as long as the prompt isn't changing between runs.
def _langextract_key(pmid, tier):
    return f"langextract:{tier}:{pmid}"


def get_langextract_cached(pmid, tier):
    return _extractions_cache.get(_langextract_key(pmid, tier))


def save_langextract_cached(pmid, tier, rows):
    _extractions_cache.set(_langextract_key(pmid, tier), rows)


def clear_cache():
    _articles_cache.clear()
    _extractions_cache.clear()
