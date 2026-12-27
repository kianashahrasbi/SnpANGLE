import concurrent.futures
import json
import os
import re
import threading
import time
from dotenv import load_dotenv
from flask import Flask, render_template, request, Response, stream_with_context, jsonify, send_from_directory
from werkzeug.middleware.proxy_fix import ProxyFix
import langextract as lx
import retriever
import europe_pmc
import cache
from live_pipeline import (PROMPT_LIVE, EXAMPLES_LIVE, LIVE_FIELDS,
                           build_associations, get_api_key, parse_p_bounds,
                           order_rows_by_appearance)
os.chdir(os.path.dirname(os.path.abspath(__file__)))
load_dotenv()
app = Flask(__name__)

# Behind nginx: honor X-Forwarded-{For,Proto,Host,Prefix} so url_for /
# request.script_root reflect the public URL when served under a sub-path.
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)

# regex pre-filter for the result table: does the abstract name at least one rsID anywhere. 
SNP_ID_RE = re.compile(r'\brs\d+\b', re.IGNORECASE)


def has_snp_evidence(abstract: str) -> bool:
    return bool(abstract) and bool(SNP_ID_RE.search(abstract))


_TITLE_NORM_RE = re.compile(r'[^a-z0-9]+')


def _norm_title(title: str) -> str:
    """Collapse a title to lowercase alphanumerics for cross-source matching."""
    return _TITLE_NORM_RE.sub("", (title or "").lower())


LANGEXTRACT_FIELDS = LIVE_FIELDS


_P_LABEL_RE = re.compile(r'\s*\((?:not significant|borderline)\)$')


def format_pvalue_display(raw: str | None) -> str:
    """The p-value as written, labelled if it is not clearly below 0.05. Safe to
    re-apply to an already labelled value."""
    if not raw:
        return ""
    raw = _P_LABEL_RE.sub("", raw)
    bounds = parse_p_bounds(raw)
    if bounds is None:
        return raw
    low, high = bounds
    if low < 0.05 < high:  # a range that crosses the threshold
        return f"{raw} (borderline)"
    # "P<0.05" / "p ≤ 0.05" is an upper bound: the true p is below it, so it is significant.
    if re.match(r'^\s*p\s*[<≤]', raw, re.IGNORECASE) and high <= 0.05:
        return raw
    if low >= 0.05:
        return f"{raw} (not significant)"
    return raw


def relabel_pvalues(rows: list) -> list:
    """Refresh labels on cached rows, which were stored with the label of their day."""
    return [{**row, "Pvalue": format_pvalue_display(row.get("Pvalue"))} for row in rows]


FIELDS_SIGNATURE = cache.fields_signature(PROMPT_LIVE, LANGEXTRACT_FIELDS)

# How long one /extract HTTP call waits on the job before telling the client to poll again.
EXTRACT_WAIT_SECONDS = int(os.environ.get("EXTRACT_WAIT_SECONDS", "15"))
# Hard ceiling on a single job's wall time; past this the client is told to give up rather than keep polling.
EXTRACT_TIMEOUT_SECONDS = int(os.environ.get("EXTRACT_TIMEOUT_SECONDS", "300"))
GEMINI_HTTP_TIMEOUT_MS = int(
    float(os.environ.get("GEMINI_HTTP_TIMEOUT_SECONDS", "30")) * 1000)
_extract_pool = concurrent.futures.ThreadPoolExecutor(
    max_workers=int(os.environ.get("EXTRACT_WORKERS", "4")),
    thread_name_prefix="extract",
)

# pmid -> (future, started_at). One shared extraction job per pmid so repeated
# client polls ride the same future instead of fanning out into duplicate Gemini calls.
_inflight_lock = threading.Lock()
_inflight: dict[str, tuple] = {}


def _remove_inflight(pmid: str) -> None:
    with _inflight_lock:
        _inflight.pop(pmid, None)


GEMINI_FALLBACK_MODELS = [
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.1-pro-preview",
]

DEFAULT_START_MODEL = os.environ.get("GEMINI_START_MODEL", "gemini-3.5-flash")

def is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(s in msg for s in ("resource_exhausted", "quota", "rate limit", "429"))


def is_daily_quota_error(exc: Exception) -> bool:

    if not is_quota_error(exc):
        return False
    msg = str(exc).lower()
    if any(s in msg for s in ("perday", "per day", "per-day", "daily limit", "/day")):
        return True
    per_minute = any(
        s in msg for s in ("perminute", "per minute", "per-minute",
                           "requests per minute", "/min")
    )
    return not per_minute


def is_model_unavailable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(s in msg for s in (
        "not_found", "is not found for api version",
        "is not supported for generatecontent", "does not exist",
    )) or (" 404 " in f" {msg} " or msg.startswith("404"))


def call_gemini_model(model_id: str, text: str, tier: str, max_retries: int = 2):
    for attempt in range(max_retries):
        try:
            result = lx.extract(
                text_or_documents=text,
                prompt_description=PROMPT_LIVE,
                examples=EXAMPLES_LIVE,
                model_id=model_id,
                api_key=get_api_key(tier),
                temperature=0.0,
                max_char_buffer=4000,
                language_model_params={
                    "max_retries": 0,
                    "http_options": {"timeout": GEMINI_HTTP_TIMEOUT_MS},
                },
            )
            cache.clear_model_exhausted(model_id)
            cache.clear_model_cooldown(model_id)
            cache.mark_model_in_use(model_id)
            # Pin this model as the chain's starting point for the rest of the quota day
            cache.set_preferred_model(model_id)
            return result
        except Exception as exc:
            if is_model_unavailable_error(exc) or is_daily_quota_error(exc):
                cache.mark_model_exhausted(model_id)
                raise
            if is_quota_error(exc):
                if "pro" in model_id:
                    
                    cache.mark_model_exhausted(model_id)
                else:
                    
                    cache.mark_model_cooldown(model_id)
                raise
            if attempt == max_retries - 1:
                raise
            time.sleep((2 ** attempt) + 0.5)


def render_extraction_visualization(result) -> str | None:
    """Renders LangExtract's built-in highlighted-text visualization for one
    extraction result as a self-contained HTML string."""
    try:
        html = lx.visualize(result)
        return html.data if hasattr(html, "data") else html
    except Exception as exc:
        print(f"Visualization render failed: {exc}")
        return None


def extract_with_gemini_fallback(pmid: str, text: str, tier: str):
    """Tries GEMINI_FALLBACK_MODELS in order: checks each model's cache first, then
    calls the API, skipping to the next model only on a quota error."""
    if not isinstance(text, str) or not text.strip():
        return None, [], None, False
    
    for model_id in GEMINI_FALLBACK_MODELS:
        cached = cache.get_extraction(pmid, model_id, FIELDS_SIGNATURE)
        if cached is not None:
            return model_id, relabel_pvalues(cached["rows"]), cached["visualization"], True

    
    preferred = cache.get_preferred_model()
    if preferred not in GEMINI_FALLBACK_MODELS:
        preferred = DEFAULT_START_MODEL
    attempt_order = [preferred] + [m for m in GEMINI_FALLBACK_MODELS if m != preferred]

    last_exc = None
    for model_id in attempt_order:
        if cache.is_model_exhausted(model_id) or cache.is_model_cooling_down(model_id):
            continue
        try:
            print(f"Calling LangExtract with Gemini model={model_id} tier={tier}")
            result = call_gemini_model(model_id, text, tier)
        except Exception as exc:
            print(f"{model_id} failed ({exc}); trying next model.")
            last_exc = exc
            continue

        extractions = [
            {"class": e.extraction_class, "text": e.extraction_text,
             "start": e.char_interval.start_pos}
            for e in result.extractions if e.char_interval is not None
        ]
        parsed = build_associations(extractions)
        study_objective = parsed["study_objective"] or ""
        study_phenotypes = "; ".join(parsed["study_phenotypes"])
        study_outcome = parsed["study_outcome"] or ""

        rows = []
        for assoc in parsed["associations"]:
            rows.append({
                "SNPID": assoc["SNPID"],
                "Phenotype": assoc["Phenotype"] or "",
                "Pvalue": format_pvalue_display(assoc["Pvalue"]),
                "ORvalue": assoc["OR"],
                "EvidenceSentence": assoc["Sentence"],
                "StudyObjective": study_objective,
                "StudyPhenotype": study_phenotypes,
                "StudyOutcome": study_outcome,
                "Ethnicity": assoc["Ethnicity"] or "",
                "PatientSize": assoc["PatientSize"] or "",
                "ControlSize": assoc["ControlSize"] or "",
                "CohortSize": assoc["CohortSize"],
            })

        # No SNP association found, but the abstract still stated a study objective and/or an overall cohort.
        pl = parsed.get("paper_level")
        if not rows and (study_objective or study_phenotypes or study_outcome or pl):
            pl = pl or {}
            rows.append({
                "SNPID": None,
                "Phenotype": "",
                "Pvalue": "",
                "ORvalue": "",
                "EvidenceSentence": "",
                "StudyObjective": study_objective,
                "StudyPhenotype": study_phenotypes,
                "StudyOutcome": study_outcome,
                "Ethnicity": pl.get("Ethnicity") or "",
                "PatientSize": pl.get("PatientSize") or "",
                "ControlSize": pl.get("ControlSize") or "",
                "CohortSize": pl.get("CohortSize", ""),
            })

        visualization_html = render_extraction_visualization(result)

        cache.save_extraction(pmid, model_id, FIELDS_SIGNATURE, rows, visualization_html)
        return model_id, rows, visualization_html, False

    raise last_exc if last_exc else RuntimeError("All fallback Gemini models failed")


def sse(payload: dict) -> str:
    return "data: " + json.dumps(payload) + "\n\n"


# Routes
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/dna.jpg")
def dna_image():
    return send_from_directory(app.template_folder, "dna.jpg")


@app.route("/dna-logo.png")
def dna_logo_image():
    return send_from_directory(app.template_folder, "dna-logo.png")


@app.route("/search")
def search():
    
    mode = request.args.get("mode", "disease").strip().lower()
    query_input = request.args.get("q", request.args.get("disease", "")).strip()
    year1 = request.args.get("year1", "2000").strip() or "2000"
    year2 = request.args.get("year2", "2026").strip() or "2026"
    max_results = int(request.args.get("max_results", 11999))

    if not query_input:
        def err():
            message = "Please enter a SNP ID." if mode == "snp" else "Please enter a disease or trait."
            yield sse({"type": "error", "message": message})
        return Response(stream_with_context(err()), mimetype="text/event-stream")

    if mode == "snp" and not retriever.is_valid_snp_id(query_input):
        def err():
            yield sse({"type": "error", "message": "Please enter a valid SNP ID, e.g. rs28937569."})
        return Response(stream_with_context(err()), mimetype="text/event-stream")

    def generate():
        try:
            query = (
                retriever.build_snp_query(query_input, year1, year2) if mode == "snp"
                else retriever.build_disease_query(query_input, year1, year2)
            )
            epmc_query = (
                europe_pmc.build_snp_query(query_input, year1, year2) if mode == "snp"
                else europe_pmc.build_disease_query(query_input, year1, year2)
            ) if europe_pmc.ENABLED else ""

            yield sse({"type": "progress", "message": (
                "Query built. Searching PubMed & Europe PMC…"
                if europe_pmc.ENABLED else "Query built. Searching PubMed…"
            )})

            # max_results is a combined budget across both sources. Each source is queried newest-first and capped at the full budget
            # then the two streams are merged by date and the newest max_results are kept, the trim happens client-side once both have arrived.
            budget = max_results

            id_list, pubmed_total = retriever.get_pubmed_ids(query, max_results=budget)
            yield sse({"type": "progress", "message": (
                f"Retrieving {len(id_list)} papers from PubMed…"
            )})

            # PubMed titles / DOIs / PMIDs seen so far, so a preprint that has
            # since been published (or that Europe PMC returns twice) is only counted once.
            seen_pmids, seen_dois, seen_titles = set(), set(), set()
            fetched = 0

            batches = [id_list[i:i + 200] for i in range(0, len(id_list), 200)]
            for idx, batch in enumerate(batches, 1):
                already = cache.get_articles(batch)
                to_fetch = [pid for pid in batch if pid not in already]

                raw = retriever.get_pubmed_articles_batch(to_fetch) if to_fetch else []
                fresh = [a for a in (retriever.parse_article(r) for r in raw) if a]
                cache.save_articles(fresh)

                articles = list(already.values()) + fresh
                citation_counts = retriever.get_citation_counts([a["pmid"] for a in articles])
                for a in articles:
                    a["citation_count"] = citation_counts.get(a["pmid"], 0)

                    a["abstract"] = retriever.clean_abstract(a["abstract"])
                    a["has_snp_evidence"] = has_snp_evidence(a["abstract"])
                    # Backfill fields absent on articles cached before the multi-source change.
                    a.setdefault("source", "pubmed")
                    a.setdefault("doi", "")
                    a.setdefault("url", f"https://www.ncbi.nlm.nih.gov/pubmed/{a['pmid']}")
                    seen_pmids.add(str(a["pmid"]))
                    if a.get("doi"):
                        seen_dois.add(a["doi"])
                    if a.get("title"):
                        seen_titles.add(_norm_title(a["title"]))

                fetched += len(articles)
                pct = int(idx / len(batches) * 100)
                yield sse({
                    "type": "articles",
                    "articles": articles,
                    "fetched": fetched,
                    "pct": pct,
                    "message": f"Batch {idx}/{len(batches)}, {fetched} papers fetched ({pct}%)",
                })

                del already, to_fetch, raw, fresh, articles, citation_counts

            # Europe PMC preprint 
            preprints = []
            preprint_total = 0
            if europe_pmc.ENABLED:
                yield sse({"type": "progress", "message": "Searching Europe PMC preprints…"})
                try:
                    raw_ppr, preprint_total = europe_pmc.search(epmc_query, max_results=budget)
                    print(
                        f"[Europe PMC] {preprint_total} preprint match(es); "
                        f"retrieved {len(raw_ppr)} (cap {europe_pmc.HARD_CAP})"
                    )
                except Exception as exc:
                    raw_ppr = []
                    print(f"[Europe PMC] search failed: {exc}")
                    yield sse({"type": "progress", "message": (
                        f"Europe PMC unavailable ({exc}); showing PubMed results only."
                    )})

                for p in raw_ppr:
                    published = p.pop("published_pmids", [])
                    norm_title = _norm_title(p["title"])
                    if p["doi"] and p["doi"] in seen_dois:
                        continue
                    if norm_title and norm_title in seen_titles:
                        continue
                    if any(pid in seen_pmids for pid in published):
                        continue
                    if p["doi"]:
                        seen_dois.add(p["doi"])
                    if norm_title:
                        seen_titles.add(norm_title)
                    p["abstract"] = retriever.clean_abstract(p["abstract"])
                    p["has_snp_evidence"] = has_snp_evidence(p["abstract"])
                    preprints.append(p)

                print(
                    f"[Europe PMC] {len(preprints)} preprint(s) kept after "
                    f"de-duplication against PubMed"
                )
                cache.save_articles(preprints)
                if preprints:
                    yield sse({
                        "type": "articles",
                        "articles": preprints,
                        "fetched": fetched + len(preprints),
                        "pct": 100,
                        "message": (
                            f"Found {len(preprints)} preprint(s) from Europe PMC."
                        ),
                    })

            yield sse({
                "type": "done",
                "budget": budget,
                "pubmed_total": pubmed_total,
                "preprint_total": preprint_total,
                "pubmed_fetched": fetched,
                "preprint_fetched": len(preprints),
                "query": query,
                "epmc_query": epmc_query,
            })

        except Exception as e:
            yield sse({"type": "error", "message": str(e)})

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/extract", methods=["POST"])
def extract_route():
    data = request.get_json(silent=True) or {}
    pmid = str(data.get("pmid", "")).strip()
    if not pmid:
        return jsonify(error="Missing pmid"), 400

    article = cache.get_articles([pmid]).get(pmid)

    if not article or not article.get("abstract"):
        return jsonify(error=f"No abstract on file for {pmid}. Run a search again."), 404


    abstract = retriever.clean_abstract(article["abstract"])

    # Fast path: a previous run already cached an extraction for this abstract.
    for model_id in GEMINI_FALLBACK_MODELS:
        hit = cache.get_extraction(pmid, model_id, FIELDS_SIGNATURE)
        if hit is not None:
            return jsonify({
                "pmid": pmid,
                "cached": True,
                "model": model_id,
                "elapsed_seconds": 0.0,
                "associations": order_rows_by_appearance(relabel_pvalues(hit["rows"]), abstract),
                "has_visualization": bool(hit["visualization"]),
            })

    with _inflight_lock:
        entry = _inflight.get(pmid)
        if entry is None:
            future = _extract_pool.submit(
                extract_with_gemini_fallback, pmid, abstract, "free")
            entry = (future, time.time())
            _inflight[pmid] = entry
            future.add_done_callback(lambda f, k=pmid: _remove_inflight(k))
        future, started_at = entry

    try:
        model_id, rows, visualization_html, cached = future.result(
            timeout=EXTRACT_WAIT_SECONDS)
    except concurrent.futures.TimeoutError:
        age = time.time() - started_at
        if age > EXTRACT_TIMEOUT_SECONDS:
            return jsonify(error=(
                f"Extraction still unfinished after {int(age)}s. The model is "
                "slow or unreachable right now. Try again later; a result may be "
                "cached by then."
            )), 504
        return jsonify(status="running", pmid=pmid,
                       elapsed_seconds=round(age, 1)), 202
    except Exception as exc:
        return jsonify(error=f"Extraction failed: {exc}"), 502

    return jsonify({
        "pmid": pmid,
        "cached": cached,
        "model": model_id,
        "elapsed_seconds": round(time.time() - started_at, 2),
        "associations": order_rows_by_appearance(rows, abstract),
        "has_visualization": bool(visualization_html),
    })


@app.route("/extract/viz")
def extract_viz_route():
    """The stored LangExtract visualization HTML for one (pmid, model), read
    straight from the extraction cache."""
    pmid = request.args.get("pmid", "").strip()
    model = request.args.get("model", "").strip()
    if not pmid or not model:
        return "Missing pmid or model", 400
    entry = cache.get_extraction(pmid, model, FIELDS_SIGNATURE)
    html = (entry or {}).get("visualization") if entry else None
    if not html:
        return "No visualization on file", 404
    return Response(html, mimetype="text/html", headers={"Cache-Control": "private, max-age=3600"})


@app.route("/usage")
def usage_route():
    """Per-model Gemini status for the current quota day:
    "exhausted" once a real 429/RESOURCE_EXHAUSTED or a 404/not-found has come back for that model,
    "in_use" for the model that last served a request successfully within the
    past couple of minutes, otherwise "available". All state lives in the
    shared disk cache, so every gunicorn worker reports the same thing.

    Exhaustion is checked before "in_use": the fallback chain means the model
    that most recently succeeded is often the very next one to hit its quota,
    and when that happens it must read as exhausted, not "working"."""
    recent_model = cache.get_model_in_use()
    models = []
    for model_id in GEMINI_FALLBACK_MODELS:
        if cache.is_model_exhausted(model_id):
            status = "exhausted"
        elif model_id == recent_model:
            status = "in_use"
        else:
            status = "available"
        models.append({"model": model_id, "status": status})
    return jsonify(models=models, current_model=recent_model)


@app.errorhandler(500)
def server_error(e):
    return jsonify(error=str(e)), 500


if __name__ == "__main__":

    debug_raw = os.environ.get("SNPANGLE_DEBUG") or os.environ.get("FLASK_DEBUG", "")
    debug = debug_raw.lower() in ("1", "true", "yes")
    host = os.environ.get("SNPANGLE_HOST", "0.0.0.0")
    port = int(os.environ.get("SNPANGLE_PORT") or os.environ.get("PORT", "5001"))
    app.run(debug=debug, host=host, threaded=True, port=port, use_reloader=False)
