import datetime
import hashlib
import json
from pathlib import Path
from diskcache import Cache

CACHE_ROOT = Path(__file__).parent / "cache"
_articles_cache = Cache(str(CACHE_ROOT / "articles"))
_extractions_cache = Cache(str(CACHE_ROOT / "extractions"))
_gwas_catalog_cache = Cache(str(CACHE_ROOT / "gwas_catalog"))


# Article cache
def _article_key(pmid):
    return f"article:{pmid}"


def get_articles(pmids):
    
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



def _rulebased_key(pmid):
    return f"rulebased:{pmid}"


_NO_ASSOC = {"__no_associations__": True}


def get_rulebased_batch(pmids):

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
    
    val = _extractions_cache.get(extraction_key(pmid, model, sig))
    if val is None:
        return None
    if isinstance(val, list):
        return {"rows": val, "visualization": None}
    return val


def save_extraction(pmid, model, sig, rows, visualization=None):
    _extractions_cache.set(
        extraction_key(pmid, model, sig),
        {"rows": rows, "visualization": visualization},
    )


def _langextract_key(pmid, tier):
    return f"langextract:{tier}:{pmid}"


def get_langextract_cached(pmid, tier):
    return _extractions_cache.get(_langextract_key(pmid, tier))


def save_langextract_cached(pmid, tier, rows):
    _extractions_cache.set(_langextract_key(pmid, tier), rows)


GWAS_CATALOG_TTL_SECONDS = 30 * 24 * 60 * 60


def get_gwas_catalog(disease_trait: str):
    return _gwas_catalog_cache.get(f"gwas_catalog:{disease_trait}")


def save_gwas_catalog(disease_trait: str, pmid_assocs: dict):
    _gwas_catalog_cache.set(f"gwas_catalog:{disease_trait}", pmid_assocs, expire=GWAS_CATALOG_TTL_SECONDS)


def clear_cache():
    _articles_cache.clear()
    _extractions_cache.clear()
    _gwas_catalog_cache.clear()


try:
    from zoneinfo import ZoneInfo
    _PACIFIC_TZ = ZoneInfo("America/Los_Angeles")
except Exception:  # tz database missing on the host
    _PACIFIC_TZ = None


def _quota_day() -> str:
    """The date the free-tier daily quota is bucketed by."""
    tz = _PACIFIC_TZ or datetime.timezone.utc
    return datetime.datetime.now(tz).date().isoformat()


def _model_exhausted_key(model: str) -> str:
    return f"gemini_exhausted:{_quota_day()}:{model}"


def mark_model_exhausted(model: str):
    _extractions_cache.set(_model_exhausted_key(model), True, expire=2 * 24 * 60 * 60)


def clear_model_exhausted(model: str):
    _extractions_cache.delete(_model_exhausted_key(model))


def is_model_exhausted(model: str) -> bool:
    return bool(_extractions_cache.get(_model_exhausted_key(model)))


MODEL_COOLDOWN_SECONDS = 600


def _model_cooldown_key(model: str) -> str:
    return f"gemini_cooldown:{model}"


def mark_model_cooldown(model: str):
    _extractions_cache.set(_model_cooldown_key(model), True, expire=MODEL_COOLDOWN_SECONDS)


def clear_model_cooldown(model: str):
    _extractions_cache.delete(_model_cooldown_key(model))


def is_model_cooling_down(model: str) -> bool:
    return bool(_extractions_cache.get(_model_cooldown_key(model)))


_LAST_USED_MODEL_KEY = "gemini_last_used_model"
_LAST_USED_MODEL_TTL_SECONDS = 120


def mark_model_in_use(model: str):
    _extractions_cache.set(_LAST_USED_MODEL_KEY, model, expire=_LAST_USED_MODEL_TTL_SECONDS)


def get_model_in_use():
    return _extractions_cache.get(_LAST_USED_MODEL_KEY)


def _preferred_model_key() -> str:
    return f"gemini_preferred_model:{_quota_day()}"


def set_preferred_model(model: str):
    _extractions_cache.set(_preferred_model_key(), model, expire=2 * 24 * 60 * 60)


def get_preferred_model():
    return _extractions_cache.get(_preferred_model_key())
