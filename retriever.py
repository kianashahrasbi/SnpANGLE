import datetime
import html
import re
import time
from http.client import IncompleteRead
from urllib.error import HTTPError

import requests
from Bio import Entrez

Entrez.email = "k.shahrasbi@liacs.leidenuniv.nl"

TRANSIENT_ERRORS = (IncompleteRead, ConnectionError, OSError)

ICITE_URL = "https://icite.od.nih.gov/api/pubs"
ICITE_BATCH_SIZE = 800  


def get_citation_counts(pmids: list) -> dict:
    """Look up citation counts for a list of PMIDs via NIH's iCite API
    (https://icite.od.nih.gov). Missing/failed lookups are simply absent
    from the returned dict."""
    counts = {}
    pmids = [str(p) for p in pmids if p]
    if not pmids:
        return counts

    batches = [pmids[i:i + ICITE_BATCH_SIZE] for i in range(0, len(pmids), ICITE_BATCH_SIZE)]
    for batch in batches:
        try:
            resp = requests.get(ICITE_URL, params={"pmids": ",".join(batch)}, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            for rec in data.get("data", []):
                pmid = str(rec.get("pmid", "")).strip()
                cc = rec.get("citation_count")
                if pmid and cc is not None:
                    counts[pmid] = int(cc)
        except Exception as e:
            print(f"Warning: iCite citation lookup failed for a batch of {len(batch)}: {e}")

    return counts

# MeSH-grounded SNP/genetic-association anchor.
# Search terms are derived exclusively from the Entry Terms listed under
# the Main Heading (Descriptor) Terms section of the MeSH Browser
# (meshb.nlm.nih.gov), accessed August 2026.
#
# MeSH descriptors used:
#   - Polymorphism, Single Nucleotide (D020641)
#   - Genetic Predisposition to Disease (D020022)
#   - Genome-Wide Association Study (D055106)

SNP_MESH_TERMS = {
    "Polymorphism, Single Nucleotide": [
        "SNPs",
        "Single Nucleotide Polymorphism",
    ],
    "Genetic Predisposition to Disease": [
        "Genetic Predisposition",
        "Genetic Susceptibility",
        "Predisposition, Genetic",
        "Susceptibility, Genetic",
    ],
    "Genome-Wide Association Study": [
        "GWA Study",
        "Genome Wide Association Analysis",
        "Genome Wide Association Scan",
        "Genome Wide Association Studies",
        "Genome Wide Association Study",
        "Whole Genome Association Analysis",
        "Whole Genome Association Study",
    ],
}


_mesh_clause = " OR ".join(f'"{d}"[MeSH Terms]' for d in SNP_MESH_TERMS)
_tiab_clause = " OR ".join(
    f'"{t}"[tiab]' for terms in SNP_MESH_TERMS.values() for t in terms
)
SNP_MESH_ANCHOR = f'(({_mesh_clause}) OR ({_tiab_clause}))'


def build_disease_query(disease: str, year1: str, year2: str) -> str:
    variants = [disease]
    if '-' in disease:
        variants.append(disease.replace("-", ""))

    disease_clause = " OR ".join(
        f'("{v}"[tiab] OR "{v}"[MeSH Terms])' for v in variants
    )
    return (
        f'(("{year1}"[Date - Publication] : "{year2}"[Date - Publication])) '
        f'AND ({disease_clause}) AND {SNP_MESH_ANCHOR}'
    )


SNP_ID_PATTERN = re.compile(r'^\s*rs\s*\d+\s*$', re.IGNORECASE)


def is_valid_snp_id(raw: str) -> bool:
    return bool(SNP_ID_PATTERN.match(raw or ""))


def normalize_snp_id(raw: str) -> str:
    match = re.match(r'^\s*rs\s*(\d+)\s*$', raw or "", re.IGNORECASE)
    return f"rs{match.group(1)}" if match else (raw or "").strip()


def build_snp_query(snp_id: str, year1: str, year2: str) -> str:
    normalized = normalize_snp_id(snp_id)
    return (
        f'(("{year1}"[Date - Publication] : "{year2}"[Date - Publication])) '
        f'AND ("{normalized}"[tiab])'
    )


def _esearch_with_retry(term, retmax, retstart=0, sort="pub_date", max_retries=3):
    attempt = 1
    while True:
        try:
            handle = Entrez.esearch(
                db="pubmed", term=term, RetMax=retmax, RetStart=retstart, sort=sort
            )
            return Entrez.read(handle)
        except HTTPError as err:
            if not (500 <= err.code <= 599) or attempt >= max_retries:
                raise
            print(f"Received error from server {err}. Attempt {attempt}/{max_retries}")
        except TRANSIENT_ERRORS as err:
            if attempt >= max_retries:
                raise
            print(f"Transient network error during esearch: {err}. Attempt {attempt}/{max_retries}")
        time.sleep(15)
        attempt += 1


ESEARCH_PAGE_SIZE = 5000

PUBMED_ESEARCH_HARD_LIMIT = 9999


def get_pubmed_ids(query: str, max_results: int = 10000):
    total = int(_esearch_with_retry(query, retmax=1)["Count"])

    want = min(total, max_results, PUBMED_ESEARCH_HARD_LIMIT)
    id_list = []
    while len(id_list) < want:
        page_size = min(ESEARCH_PAGE_SIZE, want - len(id_list))
        page_ids = _esearch_with_retry(query, retmax=page_size, retstart=len(id_list))["IdList"]
        if not page_ids:
            break
        id_list.extend(page_ids)

    return id_list, total


def get_pubmed_articles_batch(id_batch, max_retries: int = 3):

    if not id_batch:
        return []
    attempt = 1
    while attempt <= max_retries:
        try:
            fetch_handle = Entrez.efetch(
                db="pubmed", id=id_batch, rettype="null", retmode="xml", parsed=True
            )
            data = Entrez.read(fetch_handle)
            fetch_handle.close()
            return data.get("PubmedArticle", [])
        except HTTPError as err:
            if 500 <= err.code <= 599:
                print(f"Received error from server {err}. Attempt {attempt}/{max_retries}")
                attempt += 1
                time.sleep(15)
            else:
                raise
        except TRANSIENT_ERRORS as err:
            print(f"Transient network error during efetch: {err}. Attempt {attempt}/{max_retries}")
            attempt += 1
            time.sleep(15)
    return []


def _format_authors(article):
    names = []
    for a in article.get('AuthorList') or []:
        if a.get('CollectiveName'):
            names.append(str(a['CollectiveName']))
            continue
        last = str(a.get('LastName', ''))
        initials = str(a.get('Initials', '') or a.get('ForeName', ''))
        name = f"{last} {initials}".strip()
        if name:
            names.append(name)
    return ", ".join(names)


def _extract_doi(record):
   
    for aid in record.get('PubmedData', {}).get('ArticleIdList', []) or []:
        if getattr(aid, 'attributes', {}).get('IdType') == 'doi':
            return str(aid).strip().lower()
    for el in record['MedlineCitation']['Article'].get('ELocationID', []) or []:
        if getattr(el, 'attributes', {}).get('IdType') == 'doi':
            return str(el).strip().lower()
    return ""


def _extract_keywords(citation):
    keywords = []
    for group in citation.get('KeywordList') or []:
        keywords.extend(str(k) for k in group)
    if not keywords:
        for heading in citation.get('MeshHeadingList') or []:
            descriptor = heading.get('DescriptorName')
            if descriptor:
                keywords.append(str(descriptor))
    return keywords


_KEYWORD_COMMA_RE = re.compile(r',\s+(?![^()]*\))')


def clean_keywords(keywords: list) -> list:
    cleaned, seen = [], set()
    for keyword in keywords or []:
        parts = _KEYWORD_COMMA_RE.split(keyword)
        parts = [p.strip().rstrip(".") for p in parts] if len(parts) >= 5 else [keyword]
        for part in parts:
            if part and part.lower() not in seen:
                seen.add(part.lower())
                cleaned.append(part)
    return cleaned


# PubMed's AbstractText carries inline formatting markup plus HTML entities and odd Unicode spaces.
_PUBMED_TAG_RE = re.compile(r'</?(?:b|i|u|em|strong|sub|sup|a|p|br)\b[^>]*>', re.IGNORECASE)
_ODD_WS_RE = re.compile('[     ​]')  


def clean_abstract(text: str) -> str:
    """Strip PubMed inline formatting tags, unescape HTML entities, and
    normalize exotic whitespace."""
    if not text:
        return text
    text = html.unescape(text)          # &lt;i&gt;, &#8776;, &amp; ...
    text = _PUBMED_TAG_RE.sub("", text)
    text = _ODD_WS_RE.sub(" ", text)
    return re.sub(r"  +", " ", text).strip()


_MONTH_NUM = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun",
     "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


def _ymd_to_iso(year, month, day) -> str:
    y = str(year or "").strip()
    if not y.isdigit():
        return ""
    mon = str(month or "").strip().lower()
    if mon.isdigit():
        m = max(1, min(12, int(mon)))
    else:
        m = _MONTH_NUM.get(mon[:3], 1)
    dd = str(day or "").strip()
    d = max(1, min(31, int(dd))) if dd.isdigit() else 1
    try:
        return datetime.date(int(y), m, d).isoformat()
    except ValueError:
        return f"{int(y):04d}-{m:02d}-01"


def _parse_pub_date(article) -> str:
    for d in article.get('ArticleDate') or []:
        iso = _ymd_to_iso(d.get('Year'), d.get('Month'), d.get('Day'))
        if iso:
            return iso

    pub = article.get('Journal', {}).get('JournalIssue', {}).get('PubDate', {})
    iso = _ymd_to_iso(pub.get('Year'), pub.get('Month'), pub.get('Day'))
    if iso:
        return iso

    medline = str(pub.get('MedlineDate', '')).strip()
    year_match = re.search(r'\b(\d{4})\b', medline)
    if year_match:
        mon_match = re.search(
            r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)', medline, re.IGNORECASE
        )
        return _ymd_to_iso(year_match.group(1),
                           mon_match.group(1) if mon_match else None, None)
    return ""


def parse_article(record):
    try:
        abstract_parts = record['MedlineCitation']['Article']['Abstract']['AbstractText']
    except KeyError:
        return None

    article = record['MedlineCitation']['Article']
    abstract_text = clean_abstract("".join(str(part) for part in abstract_parts))
    pmid = str(record['MedlineCitation']['PMID'])
    title = str(article['ArticleTitle'])
    journal = str(article.get('Journal', {}).get('Title', ''))
    authors = _format_authors(article)
    keywords = _extract_keywords(record['MedlineCitation'])

    date = _parse_pub_date(article)

    return {
        "pmid": pmid, "title": title, "date": date, "abstract": abstract_text,
        "journal": journal, "authors": authors, "keywords": keywords,
        "doi": _extract_doi(record), "source": "pubmed",
        "url": f"https://www.ncbi.nlm.nih.gov/pubmed/{pmid}",
    }
