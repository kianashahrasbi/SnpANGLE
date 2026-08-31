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
    """Returns {"rows": [...], "visualization": html_or_None}, or None if
    uncached. Older cache entries stored just the rows list directly -
    normalize those to the same shape with visualization=None."""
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


# GWAS Catalog association cache, keyed by disease-trait string. The nested
# per-study/per-association REST pagination in cost_efficiency_analysis.ipynb
# is slow (one HTTP round-trip per study just to list its associations, with
# no progress feedback), so a re-run should never have to redo it from
# scratch. 30-day expiry since the catalog is periodically updated.
GWAS_CATALOG_TTL_SECONDS = 30 * 24 * 60 * 60


def get_gwas_catalog(disease_trait: str):
    return _gwas_catalog_cache.get(f"gwas_catalog:{disease_trait}")


def save_gwas_catalog(disease_trait: str, pmid_assocs: dict):
    _gwas_catalog_cache.set(f"gwas_catalog:{disease_trait}", pmid_assocs, expire=GWAS_CATALOG_TTL_SECONDS)


def clear_cache():
    _articles_cache.clear()
    _extractions_cache.clear()
    _gwas_catalog_cache.clear()


# Per-model Gemini "skip for now" tracking, for today only (self-cleaning
# after 2 days). Google doesn't expose a live quota-remaining check to a
# plain API key, but we do see a real 429/RESOURCE_EXHAUSTED the moment a
# model's quota is actually hit, and a 404/not-found the moment a model id
# isn't callable - record either, and clear it the next time that model
# serves a request successfully (covers per-minute limits recovering, and a
# not-yet-released model id going live, on the next calendar day).
try:
    from zoneinfo import ZoneInfo
    _PACIFIC_TZ = ZoneInfo("America/Los_Angeles")
except Exception:  # tz database missing on the host
    _PACIFIC_TZ = None


def _quota_day() -> str:
    """The date the free-tier daily quota is bucketed by. Google resets it at
    midnight Pacific, so the 'exhausted today' flag has to be keyed by the
    Pacific date -- keying it by the server's local/UTC date un-parks a model
    hours early or holds it parked hours after quota has actually come back.
    Falls back to UTC if the host has no tz database."""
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


# Short per-model back-off, separate from the day-long "exhausted" park above.
# Free-tier Gemini trips a *per-minute* rate limit constantly under even light
# interactive use; that is not the daily quota running out and must not drop
# the model out of the fallback chain for the rest of the day. Only a 429 that
# explicitly names the per-minute bucket gets one of these now (a bare
# RESOURCE_EXHAUSTED is treated as day-exhausted -- see is_daily_quota_error in
# app.py), so the window can be generous: long enough that a cooling-down model
# isn't re-probed with a real API call every minute-and-a-half, short enough to
# recover well within the quota day.
MODEL_COOLDOWN_SECONDS = 600


def _model_cooldown_key(model: str) -> str:
    return f"gemini_cooldown:{model}"


def mark_model_cooldown(model: str):
    _extractions_cache.set(_model_cooldown_key(model), True, expire=MODEL_COOLDOWN_SECONDS)


def clear_model_cooldown(model: str):
    _extractions_cache.delete(_model_cooldown_key(model))


def is_model_cooling_down(model: str) -> bool:
    return bool(_extractions_cache.get(_model_cooldown_key(model)))


# Which Gemini model most recently served a successful extraction, app-wide.
# Kept in the shared disk cache (not a per-process global) so every gunicorn
# worker reports the same thing, with a short TTL so "in use" honestly means
# "served a call in the last couple of minutes" rather than "was used at some
# point since this worker started".
_LAST_USED_MODEL_KEY = "gemini_last_used_model"
_LAST_USED_MODEL_TTL_SECONDS = 120


def mark_model_in_use(model: str):
    _extractions_cache.set(_LAST_USED_MODEL_KEY, model, expire=_LAST_USED_MODEL_TTL_SECONDS)


def get_model_in_use():
    return _extractions_cache.get(_LAST_USED_MODEL_KEY)


# Which model the fallback chain should *try first*, app-wide. Distinct from
# "in use" above: this is a sticky pointer, rewritten every time a model serves
# a successful extraction. The fallback chain is ordered best-quality-first, so
# its top entry is a pro model that will 429 on the free tier; without this
# pointer every Extract click would re-walk past it. Once the quota day's first
# request has discovered which model actually works, this pins it and every
# later request that day starts there directly.
#
# Keyed by _quota_day() so it clears at midnight Pacific in lockstep with the
# "exhausted" flags -- when pro un-parks for the new day, the pointer is gone
# too and the next request re-probes `pro` from the top of the chain.
def _preferred_model_key() -> str:
    return f"gemini_preferred_model:{_quota_day()}"


def set_preferred_model(model: str):
    _extractions_cache.set(_preferred_model_key(), model, expire=2 * 24 * 60 * 60)


def get_preferred_model():
    return _extractions_cache.get(_preferred_model_key())
