import os
import re
import time

import requests

import retriever

SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

# Safety ceiling: Measured live hitCounts for the actual build_disease_query() (disease phrase + SNP anchor, both scoped to TITLE/ABSTRACT, SRC:PPR, 2000-2026) on 2026-09-02:
# breast cancer 283  obesity 450   type 2 diabetes 506   cancer 1290  
HARD_CAP = 2000
PAGE_SIZE = 1000
HTTP_TIMEOUT = 30

ENABLED = os.environ.get("EUROPE_PMC_ENABLED", "1").strip().lower() not in (
    "0", "false", "no", "off",
)


# Same title/abstract term list the PubMed query's text-word clause is built from (retriever._tiab_clause). Preprints carry no MeSH.
SNP_TIAB_TERMS = [
    t for terms in retriever.SNP_MESH_TERMS.values() for t in terms
]


def _phrase_clause(term: str) -> str:
    t = term.replace('"', "").strip()
    return f'(TITLE:"{t}" OR ABSTRACT:"{t}")'


def _disease_variants(disease: str) -> list:
    variants = [disease.strip()]
    if "-" in disease:
        variants.append(disease.replace("-", ""))
    return [v for v in variants if v]


def _base_clause(year1: str, year2: str) -> str:
    return f'(SRC:PPR) AND (PUB_YEAR:[{year1} TO {year2}])'


def build_disease_query(disease: str, year1: str, year2: str) -> str:
    disease_clause = " OR ".join(_phrase_clause(v) for v in _disease_variants(disease))
    snp_clause = " OR ".join(_phrase_clause(t) for t in SNP_TIAB_TERMS)
    return f'{_base_clause(year1, year2)} AND ({disease_clause}) AND ({snp_clause})'


def build_snp_query(snp_id: str, year1: str, year2: str) -> str:
    normalized = retriever.normalize_snp_id(snp_id)
    return f'{_base_clause(year1, year2)} AND {_phrase_clause(normalized)}'


def _get_with_retry(params: dict, max_retries: int = 3) -> dict:
    attempt = 1
    while True:
        try:
            resp = requests.get(SEARCH_URL, params=params, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as err:
            status = getattr(err.response, "status_code", None)
            retryable = status is None or 500 <= status <= 599
            if not retryable or attempt >= max_retries:
                raise
            print(f"Europe PMC request failed ({err}); attempt {attempt}/{max_retries}")
            time.sleep(5)
            attempt += 1


# Europe PMC serves preprint abstracts as JATS fragments: section headers in <title>…</title>, body in <p>…</p>, plus the usual inline markup.
_JATS_SECTION_RE = re.compile(r'<title>\s*(.*?)\s*</title>', re.IGNORECASE | re.DOTALL)
_JATS_TAG_RE = re.compile(r'<[^>]+>')


def _clean_epmc_abstract(text: str) -> str:
    if not text:
        return ""

    def _section(match):
        label = match.group(1).strip()
        return "" if label.lower() == "abstract" else f"{label}: "

    text = _JATS_SECTION_RE.sub(_section, text)  
    text = _JATS_TAG_RE.sub(" ", text)           
    return retriever.clean_abstract(text)         


def _published_pmids(result: dict) -> list:
    """PMIDs of any journal version Europe PMC has linked to this preprint.
    Used by the caller to drop a preprint whose published article is already
    in the PubMed result set."""
    out = []
    ccl = (result.get("commentCorrectionList") or {}).get("commentCorrection", []) or []
    for cc in ccl:
        if str(cc.get("type", "")).strip().lower() != "preprint of":
            continue
        if str(cc.get("source", "")).strip().upper() != "MED":
            continue
        cid = str(cc.get("id") or "").strip()
        if cid:
            out.append(cid)
    return out


def _parse_result(result: dict) -> dict:
    ext_id = str(result.get("id") or "").strip()
    src = str(result.get("source") or "PPR").strip()
    doi = str(result.get("doi") or "").strip().lower()

    keywords = (result.get("keywordList") or {}).get("keyword", []) or []
    # Preprint server name (bioRxiv, medRxiv, Research Square, Preprints.org…).
    journal = (
        (result.get("bookOrReportDetails") or {}).get("publisher")
        or ((result.get("journalInfo") or {}).get("journal") or {}).get("title")
        or result.get("journalTitle")
        or result.get("publisher")
        or "Preprint"
    )

    date = result.get("firstPublicationDate") or ""
    if not date and result.get("pubYear"):
        date = f'{result["pubYear"]}-01-01'

    return {
        "pmid": ext_id,  # opaque record id, e.g. "PPR512345"
        "title": str(result.get("title") or "").strip(),
        "date": date,
        "abstract": _clean_epmc_abstract(result.get("abstractText") or ""),
        "journal": str(journal),
        "authors": str(result.get("authorString") or ""),
        "keywords": [str(k) for k in keywords],
        "doi": doi,
        "source": "preprint",
        "url": f"https://europepmc.org/article/{src}/{ext_id}" if ext_id else "",
        "citation_count": int(result.get("citedByCount") or 0),
        "published_pmids": _published_pmids(result),
    }


def search(query: str, max_results: int = HARD_CAP):
    want = min(int(max_results), HARD_CAP)
    articles, cursor, total = [], "*", 0
    print(f"[Europe PMC] query: {query}")

    while len(articles) < want:
        data = _get_with_retry({
            "query": query,
            "format": "json",
            "resultType": "core",
            "sort": "P_PDATE_D desc",  # newest publication date first
            "pageSize": min(PAGE_SIZE, want - len(articles)),
            "cursorMark": cursor,
        })
        total = int(data.get("hitCount", 0))
        results = (data.get("resultList") or {}).get("result", []) or []
        if not results:
            break
        articles.extend(_parse_result(r) for r in results)
        print(f"[Europe PMC]   page fetched — {len(articles)}/{total} preprints so far")

        next_cursor = data.get("nextCursorMark")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor

    kept = articles[:want]
    capped = " (capped)" if total > want else ""
    print(f"[Europe PMC] {total} preprint match(es); returning {len(kept)}{capped}")
    return kept, total


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    y1, y2 = "2000", "2026"
    if args and args[0] == "--snp":
        q = build_snp_query(args[1], y1, y2)
    else:
        q = build_disease_query(" ".join(args) or "pcos", y1, y2)
    found, hit_count = search(q)
    print(f"\nhitCount={hit_count}, retrieved={len(found)}")

