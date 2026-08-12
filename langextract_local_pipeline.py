import os
import random
import textwrap
import time

import langextract as lx
from langextract.core import exceptions
from langextract.providers.ollama import OllamaLanguageModel
from nltk.tokenize import wordpunct_tokenize

from langextract_pipeline import EXAMPLES_FULL, build_associations

MODEL_ID = "medgemma1.5:4b"
MODEL_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

# Selected via the prompt-tier comparison in langextract_local_experiments.ipynb:
# medium beat both minimal and full on every association.
# FULL's longer prompt+examples crowded out the abstract-level
# fields listed last in the schema, and MINIMAL had too few examples to
# disambiguate cases like OR-vs-HR or discovery-vs-replication cohorts.
PROMPT_MEDIUM = textwrap.dedent("""\
    Extract SNP-phenotype associations from biomedical text.

    For each association, extract:
    - SNPID: the rsID exactly as it appears (must start with "rs"); extract the
      rsID only, never the allele label (e.g. "rs4680" not "rs4680G")
    - Pvalue: the complete p-value including any exponent, only if < 0.05
    - OR: the odds ratio only (not hazard ratio, relative risk, or CI); if OR
      appears as "1.36 (95% CI 1.12-1.87)" the OR is the number before the CI
    - Sentence: the sentence(s) containing the SNP and its statistical evidence
    - PatientSize (once per abstract): the number of patients/cases, exactly
      as written, for the primary or first-reported analysis only. Ignore
      replication, secondary, and subgroup cohorts. For meta-analyses, use
      the total patient/case N of the main pooled analysis.
    - ControlSize (once per abstract): the number of controls, exactly as
      written, for that same primary analysis, if reported.
    - Ethnicity (once per abstract): the ethnicity/ancestry of that same
      primary cohort.

    If the same SNP has different p-values/ORs in different subgroups, or if
    multiple SNPs share one reported p-value/OR, create one entry per SNP per
    distinct value.

    Extract in order of appearance.
""")


MEDIUM_EXAMPLE_IDX = [1, 2, 3, 6, 7, 8, 9, 12, 14, 16]
EXAMPLES_MEDIUM = [EXAMPLES_FULL[i] for i in MEDIUM_EXAMPLE_IDX]

# LangExtract's Ollama provider defaults to num_ctx=2048 tokens, which silently
# truncates the schema instructions before the model ever sees them, producing
# malformed JSON ("Content must contain an 'extractions' key") that looks like
# a reasoning-trace failure but is actually context truncation. Even at the
# smaller medium tier's prompt+examples size, num_ctx=8192 was too tight once
# a typical abstract (~500-800 tokens) and the 2048 reserved for output
# generation are added on top, so PatientSize/ControlSize/Ethnicity, the
# last fields in the prompt, were being silently dropped. The model's
# native window is 131072.
NUM_CTX = 16384
TIMEOUT = 300  

# At temperature=0.0 this model is not fully deterministic run-to-run (observed
# on Metal/llama.cpp): the same prompt sometimes finishes cleanly in <30s and
# sometimes runs away into thousands of extra characters of malformed output
# before eventually failing to close its JSON. A generous successful run only
# needs ~1000 output tokens, so capping generation here turns a multi-minute
# runaway into a fast failure that the retry loop below can recover from.
MAX_OUTPUT_TOKENS = 2048


def get_model() -> OllamaLanguageModel:
    return OllamaLanguageModel(
        model_id=MODEL_ID,
        model_url=MODEL_URL,
        timeout=TIMEOUT,
        num_ctx=NUM_CTX,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )


TOTAL_ABSTRACTS = None
_processed_count = 0


def call_langextract_local(text, model, prompt=PROMPT_MEDIUM, examples=EXAMPLES_MEDIUM, max_retries=3):
    """
    Unlike the cloud (Gemini) path, a malformed/truncated chunk here does not
    raise -- LangExtract's resolver catches the JSON parse error internally,
    logs an "absl:Skipping chunk" warning, and returns a result with zero
    extractions. A bare try/except-on-exception retry (as used by the cloud
    pipeline) never fires on that failure mode, so a single abstract-length
    document (never chunked) that fails to parse would silently come back
    empty on the first attempt. We treat an empty result as retryable too.
    """
    global _processed_count
    print(f"[langextract-local] Ollama model={MODEL_ID}")
    for attempt in range(max_retries):
        try:
            result = lx.extract(
                text_or_documents=text,
                prompt_description=prompt,
                examples=examples,
                model=model,
                temperature=0.0,
                max_char_buffer=4000,
            )
            if not result.extractions and attempt < max_retries - 1:
                raise exceptions.InferenceRuntimeError(
                    "Empty extractions (likely a skipped malformed chunk)"
                )
            _processed_count += 1
            total = f" of {TOTAL_ABSTRACTS}" if TOTAL_ABSTRACTS else ""
            print(f"  Processed abstract {_processed_count}{total}")
            return result
        except Exception as exc:
            wait = (2 ** attempt) + random.uniform(0, 1)
            print(f"  [attempt {attempt + 1}/{max_retries}] LangExtract error: {exc}")
            print(f"  Retrying in {wait:.1f}s...")
            time.sleep(wait)

    print("FAILED after all retries! skipping abstract.")
    return None


def extract_langextract_local(file_number, abstract_id, text, model=None):

    if not isinstance(text, str) or not text.strip():
        return []

    # cheap pre-filter: skip abstracts with no rsID token at all
    tokens = set(wordpunct_tokenize(text))
    if not any(t.startswith("rs") for t in tokens):
        return []

    model = model or get_model()
    result = call_langextract_local(text, model=model)
    if result is None:
        return []

    extractions = [
        {"class": e.extraction_class, "text": e.extraction_text}
        for e in result.extractions if e.char_interval is not None
    ]

    parsed = build_associations(extractions)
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

    return rows
