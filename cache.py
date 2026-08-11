import hashlib
import json
from pathlib import Path
from diskcache import Cache

CACHE_DIR = Path(__file__).parent / ".snpangle_cache"
_cache = Cache(str(CACHE_DIR))

# Article cache
def _article_key(pmid):
    return f"article:{pmid}"


def get_articles(pmids):
    """Returns {pmid: article_dict} for whichever of the given PMIDs are
    already cached. Missing ones are simply absent from the result."""
    found = {}
    for pmid in pmids:
        val = _cache.get(_article_key(pmid))
        if val is not None:
            found[pmid] = val
    return found


def save_articles(articles):
    for a in articles:
        if a and a.get("pmid"):
            _cache.set(_article_key(a["pmid"]), a)


# LangExtract extraction cache
def fields_signature(prompt: str, fields: list) -> str:
    """Hash the prompt text + field list into a short, stable signature."""
    blob = json.dumps({"prompt": prompt, "fields": fields}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def extraction_key(pmid, model, sig):
    return f"extract:{pmid}|{model}|{sig}"


def get_extraction(pmid, model, sig):
    return _cache.get(extraction_key(pmid, model, sig))


def save_extraction(pmid, model, sig, rows):
    _cache.set(extraction_key(pmid, model, sig), rows)


def clear_cache():
    _cache.clear()
