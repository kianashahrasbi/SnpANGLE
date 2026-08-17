import json
import os
import re
import threading
import time
from dotenv import load_dotenv
from flask import Flask, render_template, request, Response, stream_with_context, jsonify, send_from_directory
from nltk.tokenize import wordpunct_tokenize
import langextract as lx
import retriever
import rulebased_pipeline as rb
import langextract_pipeline as langex
import cache
os.chdir(os.path.dirname(os.path.abspath(__file__)))
load_dotenv()
app = Flask(__name__)

# Quick, regex-only pre-filter (no spaCy) for the "likely has SNP findings"
# table toggle: does the abstract mention at least one rsID AND at least one
# statistical-result marker, anywhere, independent of the stricter
# same-sentence/significance pairing the rule-based pipeline requires.
SNP_ID_RE = re.compile(r'\brs\d+\b', re.IGNORECASE)
STAT_RESULT_RE = re.compile(
    r'(p\s*[<=>≤≥]\s*[\d.]|p-value|odds ratio|\bOR\s*[=:]|95%\s*CI|confidence interval|hazard ratio|\bHR\s*[=:])',
    re.IGNORECASE,
)


def has_snp_evidence(abstract: str) -> bool:
    if not abstract:
        return False
    return bool(SNP_ID_RE.search(abstract)) and bool(STAT_RESULT_RE.search(abstract))

sessions = {}
_sessions_lock = threading.Lock()
SESSION_TTL_SECONDS = 2 * 60 * 60


def tab_id():
    return request.args.get("tab_id") or request.headers.get("X-Tab-Id") or "default"


def prune_sessions_locked():
    cutoff = time.time() - SESSION_TTL_SECONDS
    for tid in [tid for tid, s in sessions.items() if s["ts"] < cutoff]:
        del sessions[tid]


def reset_session(tab_id):
    with _sessions_lock:
        prune_sessions_locked()
        sessions[tab_id] = {"query_label": None, "articles": [], "ts": time.time()}


LANGEXTRACT_FIELDS = ["SNPID", "Pvalue", "OR", "Sentence",
                       "PatientSize", "ControlSize", "Ethnicity"]
FIELDS_SIGNATURE = cache.fields_signature(langex.PROMPT_FULL, LANGEXTRACT_FIELDS)

GEMINI_FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-flash-lite"]


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(s in msg for s in ("resource_exhausted", "quota", "rate limit", "429"))


def _call_gemini_model(model_id: str, text: str, tier: str, max_retries: int = 2):
    """Attempts for a single model. Raises immediately on a quota error (so
    the caller can move to the next model); retries in place, with backoff,
    on other transient errors."""
    for attempt in range(max_retries):
        try:
            return lx.extract(
                text_or_documents=text,
                prompt_description=langex.PROMPT_FULL,
                examples=langex.EXAMPLES_FULL,
                model_id=model_id,
                api_key=langex.get_api_key(tier),
                temperature=0.0,
                max_char_buffer=4000,
            )
        except Exception as exc:
            if _is_quota_error(exc) or attempt == max_retries - 1:
                raise
            time.sleep((2 ** attempt) + 0.5)


def extract_with_gemini_fallback(pmid: str, text: str, tier: str):
    """Returns (model_id, rows, cached). Tries GEMINI_FALLBACK_MODELS in
    order: checks each model's cache first, then calls the API, skipping to
    the next model only on a quota error."""
    if not isinstance(text, str) or not text.strip():
        return None, [], False
    tokens = set(wordpunct_tokenize(text))
    if not any(t.startswith("rs") for t in tokens):
        return None, [], False

    for model_id in GEMINI_FALLBACK_MODELS:
        cached_rows = cache.get_extraction(pmid, model_id, FIELDS_SIGNATURE)
        if cached_rows is not None:
            return model_id, cached_rows, True

    last_exc = None
    for model_id in GEMINI_FALLBACK_MODELS:
        try:
            print(f"[app] Calling LangExtract with Gemini model={model_id} tier={tier}")
            result = _call_gemini_model(model_id, text, tier)
        except Exception as exc:
            print(f"[app] {model_id} failed ({exc}); trying next model.")
            last_exc = exc
            continue

        extractions = [
            {"class": e.extraction_class, "text": e.extraction_text}
            for e in result.extractions if e.char_interval is not None
        ]
        parsed = langex.build_associations(extractions)
        patient_size, control_size = parsed["patient_size"], parsed["control_size"]
        cohort_size, ethnicity = parsed["cohort_size"], parsed["ethnicity"]

        rows = []
        for assoc in parsed["associations"]:
            if not assoc["Pvalue"] and not assoc["OR"]:
                continue
            rows.append({
                "SNPID": assoc["SNPID"],
                "Pvalue": assoc["Pvalue"],
                "ORvalue": assoc["OR"],
                "EvidenceSentence": assoc["Sentence"],
                "Ethnicity": ethnicity or "",
                "PatientSize": patient_size or "",
                "ControlSize": control_size or "",
                "CohortSize": cohort_size,
            })

        time.sleep(1.5)
        cache.save_extraction(pmid, model_id, FIELDS_SIGNATURE, rows)
        return model_id, rows, False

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


@app.route("/search")
def search():
    """Stream a disease- or SNP-ID-based search over SSE: build query ->
    fetch IDs -> fetch citation metadata in batches of 200. No extraction
    happens here — that now only runs per-row, on demand, via /extract."""
    mode = request.args.get("mode", "disease").strip().lower()
    query_input = request.args.get("q", request.args.get("disease", "")).strip()
    year1 = request.args.get("year1", "2000").strip() or "2000"
    year2 = request.args.get("year2", "2026").strip() or "2026"
    max_results = int(request.args.get("max_results", 10000))

    if not query_input:
        def err():
            message = "Please enter a SNP ID." if mode == "snp" else "Please enter a disease or trait."
            yield sse({"type": "error", "message": message})
        return Response(stream_with_context(err()), mimetype="text/event-stream")

    if mode == "snp" and not retriever.is_valid_snp_id(query_input):
        def err():
            yield sse({"type": "error", "message": "Please enter a valid SNP ID, e.g. rs28937569."})
        return Response(stream_with_context(err()), mimetype="text/event-stream")

    tid = tab_id()
    reset_session(tid)
    with _sessions_lock:
        sessions[tid]["query_label"] = query_input

    def generate():
        try:
            query = (
                retriever.build_snp_query(query_input, year1, year2) if mode == "snp"
                else retriever.build_disease_query(query_input, year1, year2)
            )
            yield sse({"type": "progress", "message": "Query built. Contacting PubMed…"})

            id_list, total = retriever.get_pubmed_ids(query, max_results=max_results)
            yield sse({"type": "progress", "message": f"Found {total} records. Fetching {len(id_list)}…"})

            if not id_list:
                yield sse({"type": "done", "total": 0, "fetched": 0, "articles": [], "query": query})
                return

            all_articles = []
            batches = [id_list[i:i + 200] for i in range(0, len(id_list), 200)]
            for idx, batch in enumerate(batches, 1):
                already = cache.get_articles(batch)
                to_fetch = [pid for pid in batch if pid not in already]
                if already:
                    print(f"[cache] {len(already)} article(s) already cached, skipping PubMed fetch for those.")

                raw = retriever.get_pubmed_articles_batch(to_fetch) if to_fetch else []
                fresh = [a for a in (retriever.parse_article(r) for r in raw) if a]
                cache.save_articles(fresh)

                all_articles.extend(list(already.values()) + fresh)

                pct = int(idx / len(batches) * 100)
                yield sse({
                    "type": "progress",
                    "message": f"Batch {idx}/{len(batches)} — {len(all_articles)} papers fetched so far ({pct}%)",
                    "pct": pct,
                })

            yield sse({"type": "progress", "message": "Looking up citation counts…", "pct": 100})
            citation_counts = retriever.get_citation_counts([a["pmid"] for a in all_articles])
            for a in all_articles:
                a["citation_count"] = citation_counts.get(a["pmid"], 0)
                a["has_snp_evidence"] = has_snp_evidence(a["abstract"])

            with _sessions_lock:
                if tid in sessions:
                    sessions[tid]["articles"] = all_articles
                    sessions[tid]["ts"] = time.time()

            yield sse({
                "type": "done",
                "total": total,
                "fetched": len(all_articles),
                "articles": all_articles,
                "query": query,
            })

        except Exception as e:
            yield sse({"type": "error", "message": str(e)})

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/export", methods=["POST"])
def export():
    """CSV export of whatever flattened rows the client currently has
    filtered/rendered — same client-drives-the-export pattern as DUHT."""
    data = request.get_json(silent=True)
    if not data or "rows" not in data:
        return "No data", 400

    import csv
    import io
    buf = io.StringIO()
    fields = ["pmid", "title", "journal", "authors", "date", "citation_count", "keywords", "abstract"]
    writer = csv.DictWriter(buf, fieldnames=fields, delimiter=",", extrasaction="ignore")
    writer.writeheader()
    for row in data["rows"]:
        writer.writerow(row)

    disease_label = data.get("disease_label", "results").replace(" ", "_")
    filename = f"snpangle_{disease_label}_{data.get('year1', '')}_{data.get('year2', '')}.csv"

    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


EXTRACT_METHODS = {"rulebased", "langextract"}


@app.route("/extract", methods=["POST"])
def extract_route():
    """Run extraction (rule-based or LangExtract, chosen per-row by the
    user) on one abstract, on demand, for the side panel. Looks the abstract
    up from the current session by PMID — the client never has to resend
    abstract text — and checks the diskcache before redoing spaCy/Gemini
    work."""
    data = request.get_json(silent=True) or {}
    pmid = str(data.get("pmid", "")).strip()
    method = str(data.get("method", "")).strip()
    if not pmid:
        return jsonify(error="Missing pmid"), 400
    if method not in EXTRACT_METHODS:
        return jsonify(error="Invalid extraction method"), 400

    with _sessions_lock:
        sess = sessions.get(tab_id())
        article = next((a for a in sess["articles"] if a["pmid"] == pmid), None) if sess else None

    if not article:
        return jsonify(error=f"No abstract on file for PMID {pmid}. Run a search again."), 404

    if method == "rulebased":
        cached_rb = cache.get_rulebased_batch([pmid])
        if pmid in cached_rb:
            return jsonify({
                "pmid": pmid, "method": method, "cached": True,
                "associations": rb.flatten_result(cached_rb[pmid]),
            })

        t0 = time.time()
        result = rb.extract_rulebased(pmid, article["title"], article["date"], article["abstract"])
        cache.save_rulebased(pmid, result)
        return jsonify({
            "pmid": pmid, "method": method, "cached": False,
            "elapsed_seconds": round(time.time() - t0, 2),
            "associations": rb.flatten_result(result),
        })

    t0 = time.time()
    model_id, rows, cached = extract_with_gemini_fallback(pmid, article["abstract"], tier="free")

    return jsonify({
        "pmid": pmid,
        "method": method,
        "cached": cached,
        "model": model_id,
        "elapsed_seconds": round(time.time() - t0, 2),
        "associations": rows,
    })


@app.route("/research_stats", methods=["POST"])
def research_stats():
    """Batch-compare rule-based vs LangExtract (free tier) extraction across
    a set of papers already on file for this session (whatever the client
    currently has filtered/visible), streaming progress over SSE since
    LangExtract calls are rate-limited and can take a while per paper."""
    data = request.get_json(silent=True) or {}
    requested = [str(p).strip() for p in data.get("pmids", []) if str(p).strip()]
    if not requested:
        return jsonify(error="No papers to analyze."), 400

    with _sessions_lock:
        sess = sessions.get(tab_id())
        articles_by_pmid = {a["pmid"]: a for a in sess["articles"]} if sess else {}

    pmids = [p for p in requested if p in articles_by_pmid]
    skipped = [p for p in requested if p not in articles_by_pmid]
    if not pmids:
        return jsonify(error="No matching papers on file for this session. Run a search again."), 404

    def generate():
        try:
            per_paper = []
            rb_total = lx_total = 0
            rb_with_assoc = lx_with_assoc = 0

            yield sse({
                "type": "progress", "pct": 0,
                "message": f"Starting batch analysis of {len(pmids)} paper(s)…",
            })

            for idx, pmid in enumerate(pmids, 1):
                article = articles_by_pmid[pmid]

                cached_rb = cache.get_rulebased_batch([pmid])
                if pmid in cached_rb:
                    rb_rows = rb.flatten_result(cached_rb[pmid])
                else:
                    rb_result = rb.extract_rulebased(pmid, article["title"], article["date"], article["abstract"])
                    cache.save_rulebased(pmid, rb_result)
                    rb_rows = rb.flatten_result(rb_result)

                _, lx_rows, _ = extract_with_gemini_fallback(pmid, article["abstract"], tier="free")

                rb_count, lx_count = len(rb_rows), len(lx_rows)
                rb_total += rb_count
                lx_total += lx_count
                if rb_count:
                    rb_with_assoc += 1
                if lx_count:
                    lx_with_assoc += 1

                per_paper.append({
                    "pmid": pmid, "title": article["title"],
                    "rulebased_count": rb_count, "langextract_count": lx_count,
                })

                yield sse({
                    "type": "progress",
                    "pct": int(idx / len(pmids) * 100),
                    "message": f"Analyzed {idx}/{len(pmids)} papers — PMID {pmid}",
                })

            n = len(pmids)
            yield sse({
                "type": "done",
                "papers_analyzed": n,
                "skipped": skipped,
                "rulebased": {
                    "total_associations": rb_total,
                    "papers_with_associations": rb_with_assoc,
                    "avg_per_paper": round(rb_total / n, 2),
                },
                "langextract": {
                    "total_associations": lx_total,
                    "papers_with_associations": lx_with_assoc,
                    "avg_per_paper": round(lx_total / n, 2),
                },
                "per_paper": per_paper,
            })
        except Exception as e:
            yield sse({"type": "error", "message": str(e)})

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.errorhandler(500)
def server_error(e):
    return jsonify(error=str(e)), 500


if __name__ == "__main__":
    app.run(debug=True, threaded=True, port=5001, use_reloader=False)
