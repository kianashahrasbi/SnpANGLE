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
    "StudyObjective", "SNPID", "Phenotype", "Pvalue", "OR", "Sentence",
    "PatientSize", "ControlSize", "Ethnicity",
]


PROMPT_LIVE = textwrap.dedent("""\
    Extract SNP-phenotype associations from biomedical text.

    Extract the study's objective once:
    - StudyObjective: the exact sentence or clause stating what the study set
      out to do, quoted verbatim (usually after "OBJECTIVE:", "AIM:",
      "PURPOSE:", "BACKGROUND:", or the first sentence: "We aimed to...",
      "We conducted a meta-analysis to..."). Empty if none is stated.

    Then, for every SNP mentioned as tested, genotyped, or associated with the
    phenotype, extract one entry per distinct SNP-result pair:
    - SNPID: the rsID exactly as written (starts with "rs"; no allele letter
      -- "rs4680 G allele" -> "rs4680").
    - Phenotype: the disease or trait THIS SNP was tested against or found
      associated with, quoted as written ("type 2 diabetes", "LDL cholesterol
      levels", "coronary artery disease"). Use the specific phenotype for this
      SNP-result pair, not an abstract-wide label. When one study tests several
      SNPs against the same phenotype, repeat that phenotype on every one. When
      a single SNP is tested against several phenotypes, emit one entry per
      SNP-phenotype pair. Empty if no phenotype is stated for that SNP.
    - Pvalue: the p-value exactly as written, with any exponent
      ("P=1.16 x 10^-5"). Empty if none is reported for that SNP.
    - OR: the odds ratio exactly as written. Not a hazard ratio, relative
      risk, or confidence interval. Empty if none is reported for that SNP.
    - Sentence: the sentence(s) containing the SNP and its evidence.
    - PatientSize: number of patients/cases in the cohort THIS association was
      measured in, exactly as written. If only one combined total is given,
      put it here. Empty if not stated for that cohort.
    - ControlSize: number of controls in that same cohort, exactly as written.
      Empty if not reported.
    - Ethnicity: the ethnicity/ancestry of that same cohort. Empty if not
      stated.

    Attach PatientSize / ControlSize / Ethnicity to each association from the
    cohort that association was actually measured in. Never a single
    abstract-wide cohort. When a discovery and a replication cohort are both
    reported, give each association its own cohort. When several associations
    share one cohort, repeat that cohort's PatientSize / ControlSize /
    Ethnicity on every one of them.

    Keep every SNP even with no p-value or OR, leave those empty rather than
    dropping it. 
    Same SNP in two subgroups -> two entries; 
    one shared result across several SNPs -> one entry per SNP with the result duplicated.

    If the text mentions no SNP at all, still extract StudyObjective, and if
    an overall study population is described, emit one PatientSize /
    ControlSize / Ethnicity for that whole-study cohort (no SNPID).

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
        elif cls == "PHENOTYPE":
            current["Phenotype"] = text
        elif cls == "PVALUE":
            current["Pvalue"] = text
        elif cls == "OR":
            current["OR"] = text
        elif cls == "SENTENCE":
            current["Sentence"] = text
        elif cls == "PATIENTSIZE":
            (current if current.get("SNPID") else orphan)["PatientSize"] = text
        elif cls == "CONTROLSIZE":
            (current if current.get("SNPID") else orphan)["ControlSize"] = text
        elif cls == "ETHNICITY":
            (current if current.get("SNPID") else orphan)["Ethnicity"] = text
        elif cls == "STUDYOBJECTIVE":
            if study_objective is None:
                study_objective = text

    if current.get("SNPID"):
        associations.append(current)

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
            "paper_level": paper_level}


def backfill_shared_cohort(associations: list) -> None:
    """Safety net for weak free-tier models that fill the cohort on some
    associations and leave others blank. Only acts when every populated
    cohort is identical."""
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
    associations and leave others blank. Only acts when every populated
    phenotype is identical -- i.e. a single-phenotype study."""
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


_P_PREFIX_RE = re.compile(r'^\s*p\s*[<=>≤≥]\s*', re.IGNORECASE)


def normalize_p(raw):
    if raw is None:
        return None
    s = _P_PREFIX_RE.sub("", str(raw).strip())
    try:
        return float(s)
    except ValueError:
        pass
    m = re.search(r'([\d.]+)\s*[x×*]\s*10\s*[\^(]?\s*(-?\d+)', s, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1)) * (10 ** int(m.group(2)))
        except ValueError:
            return None
    nums = re.findall(r'\d+(?:\.\d+)?(?:[eE]-?\d+)?', s)
    if nums:  # e.g. "0.01 < P < 0.05" -> midpoint
        vals = [float(n) for n in nums]
        return (min(vals) + max(vals)) / 2
    return None
