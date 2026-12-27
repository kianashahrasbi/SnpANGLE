import os
import re
import textwrap
import langextract as lx
from dotenv import load_dotenv

load_dotenv()

_API_KEYS = {
    #"paid": os.environ["GEMINI_API_KEY"],
    "free": os.environ["GEMINI_API_KEY_FREE"],
}


def get_api_key(tier: str) -> str:
    if tier not in _API_KEYS:
        raise ValueError(f"Unknown Gemini tier {tier!r}; expected one of {list(_API_KEYS)}")
    return _API_KEYS[tier]


LIVE_FIELDS = [
    "StudyObjective", "StudyPhenotype", "StudyOutcome", "SNPID", "Phenotype", "Pvalue", "OR", "Sentence",
    "PatientSize", "ControlSize", "Ethnicity",
]


PROMPT_LIVE = textwrap.dedent("""\
    You are a biomedical literature curator specializing in genetic association
    studies. Your role is to read abstracts and extract what each study
    is about and its SNP-phenotype associations, accurately and without
    inventing anything not in the text, for clinicians and researchers.

    Once per abstract, first:
    - StudyObjective: the sentence in which the authors state their own aim,
      quoted verbatim (e.g. after "OBJECTIVE:", "AIM:", or "We aimed to...",
      "This paper seeks to...", "This study reports...", "to investigate..."). Use the
      authors' explicit aim statement over any later hypothesis or result
      sentence. If no aim is stated, quote the sentence that best gives the
      study's question or design. Always include it, even when no SNP is
      mentioned.
    - StudyPhenotype: each disease or trait the study is about, as a short
      name taken from the text (e.g. "type 2 diabetes", "polycystic ovary
      syndrome"). One entry per disease/trait, once per abstract, so a reader
      sees at a glance what is being studied. Include it even when no SNP is
      mentioned.
    - StudyOutcome: the study's main finding or conclusion, quoted verbatim
      (usually a RESULTS or CONCLUSION sentence). One sentence, once per
      abstract. Include it even when no SNP is mentioned.

    For each association, extract:
    - SNPID: the rsID exactly as it appears (must start with "rs"); extract the
      rsID only, never the allele label (e.g. "rs4680" not "rs4680 G allele")
    - Phenotype: the disease or trait this SNP was tested against, as written;
      one entry per SNP-phenotype pair. Empty if not stated.
    - Pvalue: the complete p-value including any exponent, as written
    - OR: the odds ratio only (not hazard ratio, relative risk, or CI); if OR
      appears as "1.36 (95% CI 1.12-1.87)" the OR is the number before the CI
    - Sentence: the sentence(s) containing the SNP and its evidence
    - PatientSize: the number of patients/cases in the cohort this association
      was measured in, exactly as written. For meta-analyses, the pooled N,
      never a count of studies.
    - ControlSize: the number of controls in that same cohort, if reported
    - Ethnicity: the ethnicity/ancestry of that same cohort

    Keep every SNP even without a p-value or OR. If the same SNP has different
    results in different subgroups or cohorts, or multiple SNPs share one
    result, create one entry per SNP per distinct result.

    If no SNP is mentioned, still extract StudyObjective, plus PatientSize /
    ControlSize / Ethnicity once for the whole study if described.

    Extract in order of appearance.
""")




EX = lx.data.Extraction
ExD = lx.data.ExampleData

EXAMPLES_LIVE = [
    # A: two SNPs share one cohort but were tested against different
    #    phenotypes -> repeat the cohort, give each its own Phenotype.
    ExD(
        text=(
            "OBJECTIVE: To investigate whether TCF7L2 variants are associated "
            "with type 2 diabetes risk and with fasting glucose levels in a "
            "Chinese Han population. METHODS: We genotyped rs7903146 and "
            "rs12255372 in 480 patients with type 2 diabetes and 520 healthy "
            "controls. RESULTS: The T allele of rs7903146 was associated with "
            "increased type 2 diabetes risk (OR=1.42, 95% CI 1.18-1.71, P=3.2 x "
            "10^-5). rs12255372 was associated with higher fasting glucose "
            "levels (P=0.04)."
        ),
        extractions=[
            EX(extraction_class="StudyObjective", extraction_text=(
                "To investigate whether TCF7L2 variants are associated with "
                "type 2 diabetes risk and with fasting glucose levels in a "
                "Chinese Han population."
            )),
            EX(extraction_class="StudyPhenotype", extraction_text="type 2 diabetes"),
            EX(extraction_class="StudyPhenotype", extraction_text="fasting glucose levels"),
            EX(extraction_class="StudyOutcome", extraction_text=(
                "The T allele of rs7903146 was associated with increased type 2 "
                "diabetes risk (OR=1.42, 95% CI 1.18-1.71, P=3.2 x 10^-5)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs7903146"),
            EX(extraction_class="Phenotype", extraction_text="type 2 diabetes"),
            EX(extraction_class="Pvalue", extraction_text="P=3.2 x 10^-5"),
            EX(extraction_class="OR", extraction_text="OR=1.42"),
            EX(extraction_class="Sentence", extraction_text=(
                "The T allele of rs7903146 was associated with increased type 2 "
                "diabetes risk (OR=1.42, 95% CI 1.18-1.71, P=3.2 x 10^-5)."
            )),
            EX(extraction_class="PatientSize", extraction_text="480"),
            EX(extraction_class="ControlSize", extraction_text="520"),
            EX(extraction_class="Ethnicity", extraction_text="Chinese Han"),

            EX(extraction_class="SNPID", extraction_text="rs12255372"),
            EX(extraction_class="Phenotype",
               extraction_text="fasting glucose levels"),
            EX(extraction_class="Pvalue", extraction_text="P=0.04"),
            EX(extraction_class="Sentence", extraction_text=(
                "rs12255372 was associated with higher fasting glucose levels "
                "(P=0.04)."
            )),
            EX(extraction_class="PatientSize", extraction_text="480"),
            EX(extraction_class="ControlSize", extraction_text="520"),
            EX(extraction_class="Ethnicity", extraction_text="Chinese Han"),
        ],
    ),
    # B: multi-trait analysis, one pooled total shared by every SNP ->
    #    PatientSize repeated, but a different Phenotype per SNP.
    ExD(
        text=(
            "We aimed to identify genetic determinants of blood lipid traits in "
            "1,200 European individuals. In this cohort, rs429358 was "
            "associated with LDL cholesterol levels (P=0.008), rs7412 with "
            "total cholesterol levels (P=2.0 x 10^-4), and rs11136000 with HDL "
            "cholesterol levels (P=0.03)."
        ),
        extractions=[
            EX(extraction_class="StudyObjective", extraction_text=(
                "We aimed to identify genetic determinants of blood lipid "
                "traits in 1,200 European individuals."
            )),
            EX(extraction_class="StudyPhenotype", extraction_text="blood lipid traits"),
            EX(extraction_class="StudyOutcome", extraction_text=(
                "In this cohort, rs429358 was associated with LDL cholesterol "
                "levels (P=0.008), rs7412 with total cholesterol levels (P=2.0 "
                "x 10^-4), and rs11136000 with HDL cholesterol levels (P=0.03)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs429358"),
            EX(extraction_class="Phenotype",
               extraction_text="LDL cholesterol levels"),
            EX(extraction_class="Pvalue", extraction_text="P=0.008"),
            EX(extraction_class="Sentence", extraction_text=(
                "In this cohort, rs429358 was associated with LDL cholesterol "
                "levels (P=0.008), rs7412 with total cholesterol levels (P=2.0 "
                "x 10^-4), and rs11136000 with HDL cholesterol levels (P=0.03)."
            )),
            EX(extraction_class="PatientSize", extraction_text="1,200"),
            EX(extraction_class="Ethnicity", extraction_text="European"),

            EX(extraction_class="SNPID", extraction_text="rs7412"),
            EX(extraction_class="Phenotype",
               extraction_text="total cholesterol levels"),
            EX(extraction_class="Pvalue", extraction_text="P=2.0 x 10^-4"),
            EX(extraction_class="Sentence", extraction_text=(
                "In this cohort, rs429358 was associated with LDL cholesterol "
                "levels (P=0.008), rs7412 with total cholesterol levels (P=2.0 "
                "x 10^-4), and rs11136000 with HDL cholesterol levels (P=0.03)."
            )),
            EX(extraction_class="PatientSize", extraction_text="1,200"),
            EX(extraction_class="Ethnicity", extraction_text="European"),

            EX(extraction_class="SNPID", extraction_text="rs11136000"),
            EX(extraction_class="Phenotype",
               extraction_text="HDL cholesterol levels"),
            EX(extraction_class="Pvalue", extraction_text="P=0.03"),
            EX(extraction_class="Sentence", extraction_text=(
                "In this cohort, rs429358 was associated with LDL cholesterol "
                "levels (P=0.008), rs7412 with total cholesterol levels (P=2.0 "
                "x 10^-4), and rs11136000 with HDL cholesterol levels (P=0.03)."
            )),
            EX(extraction_class="PatientSize", extraction_text="1,200"),
            EX(extraction_class="Ethnicity", extraction_text="European"),
        ],
    ),
    # C: same SNP, discovery vs replication -> different cohort per association.
    ExD(
        text=(
            "OBJECTIVE: To test whether rs5555 is associated with type 2 "
            "diabetes risk across populations. In a discovery cohort of 400 "
            "Japanese cases and 400 controls, rs5555 was associated with type 2 "
            "diabetes (P=0.0002). The association replicated in an independent "
            "cohort of 200 European cases and 180 controls (P=0.01)."
        ),
        extractions=[
            EX(extraction_class="StudyObjective", extraction_text=(
                "To test whether rs5555 is associated with type 2 diabetes risk "
                "across populations."
            )),
            EX(extraction_class="StudyPhenotype", extraction_text="type 2 diabetes"),
            EX(extraction_class="StudyOutcome", extraction_text=(
                "The association replicated in an independent cohort of 200 "
                "European cases and 180 controls (P=0.01)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs5555"),
            EX(extraction_class="Phenotype", extraction_text="type 2 diabetes"),
            EX(extraction_class="Pvalue", extraction_text="P=0.0002"),
            EX(extraction_class="Sentence", extraction_text=(
                "In a discovery cohort of 400 Japanese cases and 400 controls, "
                "rs5555 was associated with type 2 diabetes (P=0.0002)."
            )),
            EX(extraction_class="PatientSize", extraction_text="400"),
            EX(extraction_class="ControlSize", extraction_text="400"),
            EX(extraction_class="Ethnicity", extraction_text="Japanese"),

            EX(extraction_class="SNPID", extraction_text="rs5555"),
            EX(extraction_class="Phenotype", extraction_text="type 2 diabetes"),
            EX(extraction_class="Pvalue", extraction_text="P=0.01"),
            EX(extraction_class="Sentence", extraction_text=(
                "The association replicated in an independent cohort of 200 "
                "European cases and 180 controls (P=0.01)."
            )),
            EX(extraction_class="PatientSize", extraction_text="200"),
            EX(extraction_class="ControlSize", extraction_text="180"),
            EX(extraction_class="Ethnicity", extraction_text="European"),
        ],
    ),
    # D: meta-analysis pooled Ns, no ethnicity; a tested-but-null SNP still
    #    carries the same pooled cohort.
    ExD(
        text=(
            "BACKGROUND: We conducted a meta-analysis to clarify whether IL6 "
            "and TNF promoter variants influence rheumatoid arthritis "
            "susceptibility. RESULTS: Across 3,400 cases and 4,100 controls, "
            "rs1800795 was associated with rheumatoid arthritis (OR=1.18, 95% "
            "CI 1.07-1.30, P=0.001), whereas rs1800629 showed no association."
        ),
        extractions=[
            EX(extraction_class="StudyObjective", extraction_text=(
                "We conducted a meta-analysis to clarify whether IL6 and TNF "
                "promoter variants influence rheumatoid arthritis susceptibility."
            )),
            EX(extraction_class="StudyPhenotype", extraction_text="rheumatoid arthritis"),
            EX(extraction_class="StudyOutcome", extraction_text=(
                "Across 3,400 cases and 4,100 controls, rs1800795 was associated "
                "with rheumatoid arthritis (OR=1.18, 95% CI 1.07-1.30, P=0.001), "
                "whereas rs1800629 showed no association."
            )),
            EX(extraction_class="SNPID", extraction_text="rs1800795"),
            EX(extraction_class="Phenotype",
               extraction_text="rheumatoid arthritis"),
            EX(extraction_class="Pvalue", extraction_text="P=0.001"),
            EX(extraction_class="OR", extraction_text="OR=1.18"),
            EX(extraction_class="Sentence", extraction_text=(
                "Across 3,400 cases and 4,100 controls, rs1800795 was "
                "associated with rheumatoid arthritis (OR=1.18, 95% CI "
                "1.07-1.30, P=0.001), whereas rs1800629 showed no association."
            )),
            EX(extraction_class="PatientSize", extraction_text="3,400"),
            EX(extraction_class="ControlSize", extraction_text="4,100"),

            EX(extraction_class="SNPID", extraction_text="rs1800629"),
            EX(extraction_class="Phenotype",
               extraction_text="rheumatoid arthritis"),
            EX(extraction_class="Sentence", extraction_text=(
                "Across 3,400 cases and 4,100 controls, rs1800795 was "
                "associated with rheumatoid arthritis (OR=1.18, 95% CI "
                "1.07-1.30, P=0.001), whereas rs1800629 showed no association."
            )),
            EX(extraction_class="PatientSize", extraction_text="3,400"),
            EX(extraction_class="ControlSize", extraction_text="4,100"),
        ],
    ),
]


def build_associations(extractions: list) -> dict:
    """Flat [class, text] -> one record per SNP result, each carrying its
    own PatientSize / ControlSize / CohortSize / Ethnicity, plus the single
    abstract-level StudyObjective.

    When the abstract names no SNP at all, cohort classes still land in
    "orphan" and come back as "paper_level" so the caller can show the
    study-level detail (objective + overall cohort) on its own.
    """
    associations, current = [], {}
    study_objective = None
    study_outcome = None
    study_phenotypes = []
    orphan = {"PatientSize": None, "ControlSize": None, "Ethnicity": None}

    def blank():
        return {"SNPID": None, "Phenotype": None, "Pvalue": None, "OR": None,
                "Sentence": None, "PatientSize": None, "ControlSize": None,
                "Ethnicity": None}

    for item in extractions:
        cls, text = item["class"].upper(), item["text"]
        if cls == "SNPID":
            if current.get("SNPID"):
                associations.append(current)
            current = blank()
            current["SNPID"] = text
            current["_snp_pos"] = item.get("start")
        elif cls == "PHENOTYPE":
            current["Phenotype"] = text
        elif cls == "PVALUE":
            current["Pvalue"] = text
        elif cls == "OR":
            current["OR"] = text
        elif cls == "SENTENCE":
            current["Sentence"] = text
            current["_sent_pos"] = item.get("start")
        elif cls == "PATIENTSIZE":
            (current if current.get("SNPID") else orphan)["PatientSize"] = text
        elif cls == "CONTROLSIZE":
            (current if current.get("SNPID") else orphan)["ControlSize"] = text
        elif cls == "ETHNICITY":
            (current if current.get("SNPID") else orphan)["Ethnicity"] = text
        elif cls == "STUDYPHENOTYPE":
            if text.lower() not in {p.lower() for p in study_phenotypes}:
                study_phenotypes.append(text)
        elif cls == "STUDYOUTCOME":
            if study_outcome is None:
                study_outcome = text
        elif cls == "STUDYOBJECTIVE":
            if study_objective is None:
                study_objective = text

    if current.get("SNPID"):
        associations.append(current)

    # The model emits SNPs at their first mention (often the objective
    # sentence), so group rows by where their evidence sentence sits in the
    # abstract, then by the SNP's own position within it.
    def pos(a, key):
        v = a.pop(key, None)
        return v if v is not None else float("inf")
    associations.sort(key=lambda a: (pos(a, "_sent_pos"), pos(a, "_snp_pos")))

    backfill_shared_cohort(associations)
    backfill_shared_phenotype(associations)
    for a in associations:
        a["CohortSize"] = compute_cohort_size(a["PatientSize"], a["ControlSize"])

    paper_level = None
    if not associations and any(orphan.values()):
        paper_level = {
            **orphan,
            "CohortSize": compute_cohort_size(orphan["PatientSize"],
                                              orphan["ControlSize"]),
        }

    return {"associations": associations, "study_objective": study_objective,
            "study_phenotypes": study_phenotypes,
            "study_outcome": study_outcome, "paper_level": paper_level}


def order_rows_by_appearance(rows: list, abstract: str) -> list:
    """Order rows by where their EvidenceSentence first occurs in the abstract.
    LangExtract offsets are unreliable for repeated or lightly-reworded
    sentences, so locate the sentence ourselves. Stable: rows sharing a
    sentence (or whose sentence isn't found) keep their emitted order."""
    squash = lambda t: re.sub(r"\s+", " ", t or "").strip().lower()
    text = squash(abstract)

    def key(row):
        sent = squash(row.get("EvidenceSentence"))
        i = text.find(sent) if sent else -1
        return i if i >= 0 else float("inf")

    return sorted(rows, key=key)


def backfill_shared_cohort(associations: list) -> None:
    """Safety net for weak free-tier models that fill the cohort on some
    associations and leave others blank."""
    populated = {
        (a["PatientSize"], a["ControlSize"], a["Ethnicity"])
        for a in associations
        if any((a["PatientSize"], a["ControlSize"], a["Ethnicity"]))
    }
    if len(populated) != 1:
        return
    ps, cs, eth = next(iter(populated))
    for a in associations:
        if not any((a["PatientSize"], a["ControlSize"], a["Ethnicity"])):
            a["PatientSize"], a["ControlSize"], a["Ethnicity"] = ps, cs, eth


def backfill_shared_phenotype(associations: list) -> None:
    """Safety net for weak free-tier models that tag the phenotype on some
    associations and leave others blank."""
    populated = {a["Phenotype"] for a in associations if a["Phenotype"]}
    if len(populated) != 1:
        return
    pheno = next(iter(populated))
    for a in associations:
        if not a["Phenotype"]:
            a["Phenotype"] = pheno



def to_int_or_none(val):
    if val in (None, ""):
        return None
    try:
        return int(str(val).replace(",", "").strip())
    except ValueError:
        return None


def compute_cohort_size(patient_size, control_size):
    """PatientSize + ControlSize as one number; '' if neither is present, a
    missing side counts as 0."""
    p, c = to_int_or_none(patient_size), to_int_or_none(control_size)
    if p is None and c is None:
        return ""
    return (p or 0) + (c or 0)


_P_CHARS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻×*·−–", "0123456789-xx.--")
_P_MARKUP_RE = re.compile(r'</?(?:formula|sup|sub)\b[^>]*>')
_NUM = r'\d*\.?\d+'
# "3.2 x 10^-5", "3.2 x 10(-5)", "3.2 x 10-5", "3.2 x 10^{-5}"
_P_SCI_RE = re.compile(rf'({_NUM})\s*x\s*10\s*[\^({{]*\s*([+-]?)\s*(\d+)[)}}]*')
# "7.77e(-7)", "7.77 e-7"
_P_ENOTE_RE = re.compile(rf'({_NUM})\s*e\s*\(?\s*([+-]?)\s*(\d+)\)?')
# "10^-5", "10(-17)", "10-20" (a p-value cannot be 10 to 20, so this is 10^-20)
_P_POW10_RE = re.compile(r'(?<![\d.])10\s*[\^({]*\s*-\s*(\d+)(?![\d.])[)}]*')
_PNUM = rf'({_NUM}(?:e[+-]?\d+)?)'
_P_BETWEEN_RE = re.compile(rf'{_PNUM}\s*[<≤]=?\s*p[^<≤>≥=]*[<≤]=?\s*{_PNUM}')
_P_RANGE_RE = re.compile(rf'{_PNUM}\s*(?:-|to|and)\s*{_PNUM}')
_P_AFTER_OP_RE = re.compile(rf'[<>=≤≥]\s*{_PNUM}')
_P_NUM_RE = re.compile(_PNUM)


def parse_p_bounds(raw):
    """Parse a p-value as written into (low, high); a single value gives
    low == high. None if there is no number that can be a p-value (0 to 1)."""
    if raw is None:
        return None
    s = _P_MARKUP_RE.sub("", str(raw).lower().translate(_P_CHARS))
    # Rewrite every exponent style as plain e-notation before looking for ranges,
    # so the exponent is never mistaken for the end of a range.
    s = _P_SCI_RE.sub(r'\1e\2\3', s)
    s = _P_ENOTE_RE.sub(r'\1e\2\3', s)
    s = _P_POW10_RE.sub(r'1e-\1', s)

    m = _P_BETWEEN_RE.search(s)
    if not m and "respectively" not in s:
        m = _P_RANGE_RE.search(s)
        # "0.045 and 0.032" lists two results; only "between a and b" is a range.
        if m and "and" in m.group(0) and "between" not in s:
            m = None
    if m:
        low, high = sorted((float(m.group(1)), float(m.group(2))))
    else:
        m = _P_AFTER_OP_RE.search(s) or _P_NUM_RE.search(s)
        if not m:
            return None
        low = high = float(m.group(1))
    return (low, high) if high <= 1 else None


def normalize_p(raw):
    """A p-value as one float; a range becomes its midpoint."""
    bounds = parse_p_bounds(raw)
    if bounds is None:
        return None
    low, high = bounds
    return low if low == high else (low + high) / 2
