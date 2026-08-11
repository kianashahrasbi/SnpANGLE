import os
import random
import textwrap
import time
from typing import Literal
import langextract as lx
from dotenv import load_dotenv
from nltk.tokenize import wordpunct_tokenize
from eval_utils import compute_cohort_size

load_dotenv()

MODEL_ID = "gemini-3.5-flash"

Tier = Literal["paid", "free"]
API_KEYS: dict[Tier, str] = {
    "paid": os.environ["GEMINI_API_KEY"],
    "free": os.environ["GEMINI_API_KEY_FREE"],
}


def get_api_key(tier: Tier) -> str:
    if tier not in API_KEYS:
        raise ValueError(f"Unknown Gemini tier {tier!r}; expected one of {list(API_KEYS)}")
    return API_KEYS[tier]


PROMPT_FULL = textwrap.dedent("""\
    Extract SNP-phenotype associations from biomedical text.

    For each association, extract:
    - SNPID: the rsID exactly as it appears (must start with "rs")
    - Pvalue: the p-value exactly as written (must be significant (P < 0.05))
    - OR: the valid odds ratio exactly as written (if present, must be an odds ratio, not a hazard ratio or CI)
    - Sentence: the full sentence(s) that contain the SNP and its statistical evidence
    - PatientSize (once per abstract): the number of patients/cases, exactly
      as written, for the primary or first-reported analysis only
    - ControlSize (once per abstract): the number of controls, exactly as
      written, for that same primary analysis, if reported
    - Ethnicity (once per abstract): the ethnicity/ancestry of that same
      primary cohort

    Rules:

    SNP requirement:
    - Only extract SNPs whose identifier starts with "rs". Ignore all other variants.
    - Extract the rsID only, never include the allele label. If text says
      "rs4680 G allele" or "rs4680G", extract only "rs4680".

    Statistical evidence requirement:
    - Only extract an association if a p-value < 0.05 AND/OR an odds ratio is reported.
    - P < 0.05 is strict: do NOT extract associations where P = 0.05 exactly,
      or where P > 0.05. If P = 0.05 appears in text, skip that association.
    - For the OR field: only populate it with an odds ratio (OR). Do NOT use
      hazard ratios (HR) or confidence intervals (CI), these are not odds ratios.
    - A confidence interval (CI) is never a p-value or odds ratio. If a sentence reports only
      an OR and CI with no p-value, extract the OR but leave Pvalue empty.
      Never copy the CI string or the OR value into the Pvalue field.
    - Allowed p-value types: standard, meta-analysis, trend, haplotype, adjusted,
      or permuted p-values; all of these must still satisfy P < 0.05. If
      multiple valid p-values exist for the same association, prefer in this
      order: adjusted/permuted > meta-analysis > standard.
    - Excluded p-values: never extract based on Hardy-Weinberg equilibrium,
      heterogeneity, Egger test, or any publication-bias/quality-control p-values.

    Extracting OR values:
    - Extract OR when it appears in any of these forms:
        "OR=1.36", "OR 1.36", "odds ratio of 1.36", "odds ratio (OR) of 1.36",
        "an OR of 1.36", "(OR: 1.36)", "OR, 1.36",
        "1.36 (95% CI 1.12-1.87)", "1.36 [95% CI 1.12-1.87]",
        "1.36 (CI 1.12-1.87)", "1.36 [1.12-1.87]"
    - In the last four forms, the OR is the number that precedes the CI.
      Extract only that number, not the CI range itself.
    - Do NOT extract OR when the text only reports a hazard ratio (HR) or
      relative risk (RR), those are not odds ratios.
    - Do NOT invent or infer OR values. Only extract what is explicitly stated
      in the text for that specific SNP.
    - If multiple SNPs share a sentence but the OR is stated only for some of
      them, only assign the OR to the SNPs it explicitly belongs to.

    Extracting complete p-values:
    - Always extract the complete p-value including any exponent
      (e.g. "P=1.16 x 10^-5", "p=3.2 x 10(-8)", "2.4e-6").
      Never stop at the base number alone: "1.16" is wrong if the text says
      "1.16 x 10^-5". Include the "P=" or "p=" prefix when present in the text.
    - Do not confuse protein variant notation (e.g. p.222A/V) with p-values.

    Multiple associations for the same SNP:
    - If the same SNP appears multiple times in the abstract with different
      p-values or ORs (e.g. different genotypes, subgroups, or populations),
      create one entry per distinct association. Do not collapse them into one.
    - Example: if rs7903146 has P=0.001 in one population and P=0.004 in
      another, produce two separate entries.

    Multiple SNPs and haplotypes:
    - If multiple SNPs share the same result, create one entry per SNP and
      duplicate the statistical evidence across all of them.
    - If a haplotype covers multiple SNPs, create one entry per SNP and duplicate
      the haplotype-level statistics. If only one SNP from the haplotype is
      explicitly named, annotate only that SNP.
    - When a sentence lists many SNPs followed by a single shared p-value
      (e.g. "rs1, rs2, rs3, rs4, rs5, rs6 were associated ... P=0.008"),
      create one entry for every SNP listed.

    Cohort/ethnicity requirement:
    - PatientSize / ControlSize: only the primary cohort's counts, even if
      other counts appear later in the text. Exclude replication, secondary,
      and subgroup cohort sizes.
        - For meta-analyses, use the single total patient count and total
          control count of the main pooled analysis, not any individual
          contributing study's counts.
        - Never treat a count of studies, articles, or publications (e.g.
          "18 eligible articles", "12 studies were included") as a patient or
          control count -- those count publications, not people. If a
          systematic review/meta-analysis abstract never states an actual
          pooled patient/control N (only how many studies/articles were
          reviewed), do not extract PatientSize, ControlSize, or Ethnicity at
          all for that abstract.
        - Extract PatientSize and ControlSize as separate numbers exactly as
          written in the text (e.g. "500 cases and 450 controls" ->
          PatientSize "500", ControlSize "450"). Do NOT add them together
          yourself.
        - If only a single combined total is reported with no patient/control
          breakdown (e.g. "a cohort of 550 subjects"), extract that total as
          PatientSize and leave ControlSize unextracted.
        - If the text states an explicit total headcount for the whole
          primary cohort (e.g. "611 individuals ... were genotyped") and that
          total is broken down into more than two subgroups (e.g. cases,
          controls, and one or more additional patient subgroups), extract
          the literal stated total as PatientSize and leave ControlSize
          unextracted -- summing only the first two subgroups would
          undercount the true total.
    - Ethnicity: only the primary cohort's ethnicity/ancestry (not any
      replication/secondary cohort's ethnicity). If not stated, do not extract
      this field.

    Cross-sentence linking:
    - If a SNP and its statistical evidence appear in different sentences, link
      them and treat them as one association; but only if the connection is
      unambiguous. Extract all relevant sentences together as the Sentence field.

    Extract in order of appearance.
""")


EX = lx.data.Extraction
ExD = lx.data.ExampleData

EXAMPLES_FULL = [
    # --- Example 1: multiple SNPs, same sentence ---
    ExD(
        text=(
            "We confirmed significant associations of the following SNPs with "
            "hypertension: rs12345 (P=0.01), rs67890 (P=0.02), and rs11111 "
            "(P=5.3 x 10^-5)."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs12345"),
            EX(extraction_class="Pvalue", extraction_text="0.01"),
            EX(extraction_class="Sentence", extraction_text=(
                "We confirmed significant associations of the following SNPs with "
                "hypertension: rs12345 (P=0.01), rs67890 (P=0.02), and rs11111 "
                "(P=5.3 x 10^-5)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs67890"),
            EX(extraction_class="Pvalue", extraction_text="0.02"),
            EX(extraction_class="Sentence", extraction_text=(
                "We confirmed significant associations of the following SNPs with "
                "hypertension: rs12345 (P=0.01), rs67890 (P=0.02), and rs11111 "
                "(P=5.3 x 10^-5)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs11111"),
            EX(extraction_class="Pvalue", extraction_text="P=5.3 x 10^-5"),
            EX(extraction_class="Sentence", extraction_text=(
                "We confirmed significant associations of the following SNPs with "
                "hypertension: rs12345 (P=0.01), rs67890 (P=0.02), and rs11111 "
                "(P=5.3 x 10^-5)."
            )),
        ],
    ),
    # --- Example 2: same SNP, two genotypes, two p-values, with OR --
    ExD(
        text=(
            "In a cohort of 300 patients with type 2 diabetes and 250 healthy "
            "controls of European ancestry, the heterozygote CT genotype of "
            "rs7903146 showed an odds ratio (OR) of 1.36, P=1.54 x 10^-7, while "
            "the homozygote TT genotype had 2.03, P=1.40 x 10^-12."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs7903146"),
            EX(extraction_class="Pvalue", extraction_text="P=1.54 x 10^-7"),
            EX(extraction_class="OR", extraction_text="1.36"),
            EX(extraction_class="Sentence", extraction_text=(
                "In a cohort of 300 patients with type 2 diabetes and 250 healthy "
                "controls of European ancestry, the heterozygote CT genotype of "
                "rs7903146 showed an odds ratio (OR) of 1.36, P=1.54 x 10^-7, while "
                "the homozygote TT genotype had 2.03, P=1.40 x 10^-12."
            )),
            EX(extraction_class="SNPID", extraction_text="rs7903146"),
            EX(extraction_class="Pvalue", extraction_text="P=1.40 x 10^-12"),
            EX(extraction_class="OR", extraction_text="2.03"),
            EX(extraction_class="Sentence", extraction_text=(
                "In a cohort of 300 patients with type 2 diabetes and 250 healthy "
                "controls of European ancestry, the heterozygote CT genotype of "
                "rs7903146 showed an odds ratio (OR) of 1.36, P=1.54 x 10^-7, while "
                "the homozygote TT genotype had 2.03, P=1.40 x 10^-12."
            )),
            EX(extraction_class="PatientSize", extraction_text="300"),
            EX(extraction_class="ControlSize", extraction_text="250"),
            EX(extraction_class="Ethnicity", extraction_text="European"),
        ],
    ),
    # --- Example 3: range p-value ---
    ExD(
        text="SNP rs34567 was associated with BMI in adults (0.01 < P < 0.05).",
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs34567"),
            EX(extraction_class="Pvalue", extraction_text="0.01 < P < 0.05"),
            EX(extraction_class="Sentence", extraction_text=(
                "SNP rs34567 was associated with BMI in adults (0.01 < P < 0.05)."
            )),
        ],
    ),
    # --- Example 4: parenthesis-style scientific notation ---
    ExD(
        text=(
            "The rs2736098 variant was also associated with the risk of LC in both "
            "Caucasian smokers/non-smokers and Asian smokers/non-smokers "
            "p=1.54 x 10(-7)"
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs2736098"),
            EX(extraction_class="Pvalue", extraction_text="p=1.54 x 10(-7)"),
            EX(extraction_class="Sentence", extraction_text=(
                "The rs2736098 variant was also associated with the risk of LC in both "
                "Caucasian smokers/non-smokers and Asian smokers/non-smokers "
                "p=1.54 x 10(-7)"
            )),
            EX(extraction_class="Ethnicity", extraction_text="Caucasian"),
            EX(extraction_class="Ethnicity", extraction_text="Asian"),
        ],
    ),
    # --- Example 5: protein notation confusion guard ---
    ExD(
        text=(
            "Multivariate analysis revealed that the CCR5 deletion variant rs673847 "
            "and the protein substitution variant p.55L/P were significantly "
            "associated with graft dysfunction (P=0.02)."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs673847"),
            EX(extraction_class="Pvalue", extraction_text="P=0.02"),
            EX(extraction_class="Sentence", extraction_text=(
                "Multivariate analysis revealed that the CCR5 deletion variant rs673847 "
                "and the protein substitution variant p.55L/P were significantly "
                "associated with graft dysfunction (P=0.02)."
            )),
        ],
    ),
    # --- Example 6: meta-analysis ---
    ExD(
        text=(
            "A meta-analysis of 5 studies (total n=2,140 cases and 1,890 "
            "controls) found rs9999 associated with risk (P=2.1x10^-6). The "
            "largest contributing study included 800 Han Chinese subjects."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs9999"),
            EX(extraction_class="Pvalue", extraction_text="P=2.1x10^-6"),
            EX(extraction_class="Sentence", extraction_text=(
                "A meta-analysis of 5 studies (total n=2,140 cases and 1,890 "
                "controls) found rs9999 associated with risk (P=2.1x10^-6)."
            )),
            EX(extraction_class="PatientSize", extraction_text="2,140"),
            EX(extraction_class="ControlSize", extraction_text="1,890"),
            EX(extraction_class="Ethnicity", extraction_text="Han Chinese"),
        ],
    ),
    # --- Example 7: systematic review study-count is not a patient count ---
    ExD(
        text=(
            "BACKGROUND: We performed a systematic review and meta-analysis to "
            "summarize genetic association studies of SNPs with psoriasis risk. "
            "METHODS: Studies published through 2015 were identified via PubMed "
            "and Embase. RESULTS: Overall, 18 eligible articles investigating 7 "
            "SNPs were included in the qualitative synthesis. The minor allele of "
            "rs1800629 was significantly associated with increased psoriasis risk "
            "in the pooled analysis (OR=1.42, 95% CI=1.18-1.71, P=2.1 x 10^-4)."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs1800629"),
            EX(extraction_class="Pvalue", extraction_text="P=2.1 x 10^-4"),
            EX(extraction_class="OR", extraction_text="OR=1.42"),
            EX(extraction_class="Sentence", extraction_text=(
                "The minor allele of rs1800629 was significantly associated with "
                "increased psoriasis risk in the pooled analysis (OR=1.42, 95% "
                "CI=1.18-1.71, P=2.1 x 10^-4)."
            )),
            # No PatientSize/ControlSize/Ethnicity: "18 eligible articles" counts
            # publications, not patients, and no pooled patient/control N is stated.
        ],
    ),
    # --- Example 8: hazard ratio and CI ---
    ExD(
        text=(
            "rs1801282 was associated with increased cancer risk "
            "(HR=1.45, 95% CI 1.12-1.87, P=0.005)."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs1801282"),
            EX(extraction_class="Pvalue", extraction_text="P=0.005"),
            EX(extraction_class="Sentence", extraction_text=(
                "rs1801282 was associated with increased cancer risk "
                "(HR=1.45, 95% CI 1.12-1.87, P=0.005)."
            )),
        ],
    ),
    # --- Example 9: exclude secondary/replication patient/control size & ethnicity --
    ExD(
        text=(
            "In the discovery cohort of 400 Japanese cases and 400 controls, "
            "rs5555 was associated with T2D (P=0.0002). This was replicated in "
            "an independent cohort of 200 cases and 180 controls (P=0.01)."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs5555"),
            EX(extraction_class="Pvalue", extraction_text="P=0.0002"),
            EX(extraction_class="Sentence", extraction_text=(
                "In the discovery cohort of 400 Japanese cases and 400 controls, "
                "rs5555 was associated with T2D (P=0.0002)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs5555"),
            EX(extraction_class="Pvalue", extraction_text="P=0.01"),
            EX(extraction_class="Sentence", extraction_text=(
                "This was replicated in an independent cohort of 200 cases and "
                "180 controls (P=0.01)."
            )),
            EX(extraction_class="PatientSize", extraction_text="400"),
            EX(extraction_class="ControlSize", extraction_text="400"),
            EX(extraction_class="Ethnicity", extraction_text="Japanese"),
        ],
    ),
    # --- Example 10: haplotypes / large multi-SNP shared result ---
    ExD(
        text=(
            "In combination analysis, the variant combination of rs88888 T allele, "
            "rs99999 G allele and rs77777 C allele was associated with an increased "
            "risk of coronary artery disease (OR=2.4 [CI 1.15-5.02], p=0.012)."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs88888"),
            EX(extraction_class="Pvalue", extraction_text="p=0.012"),
            EX(extraction_class="OR", extraction_text="OR=2.4"),
            EX(extraction_class="Sentence", extraction_text=(
                "In combination analysis, the variant combination of rs88888 T allele, "
                "rs99999 G allele and rs77777 C allele was associated with an increased "
                "risk of coronary artery disease (OR=2.4 [CI 1.15-5.02], p=0.012)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs99999"),
            EX(extraction_class="Pvalue", extraction_text="p=0.012"),
            EX(extraction_class="OR", extraction_text="OR=2.4"),
            EX(extraction_class="Sentence", extraction_text=(
                "In combination analysis, the variant combination of rs88888 T allele, "
                "rs99999 G allele and rs77777 C allele was associated with an increased "
                "risk of coronary artery disease (OR=2.4 [CI 1.15-5.02], p=0.012)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs77777"),
            EX(extraction_class="Pvalue", extraction_text="p=0.012"),
            EX(extraction_class="OR", extraction_text="OR=2.4"),
            EX(extraction_class="Sentence", extraction_text=(
                "In combination analysis, the variant combination of rs88888 T allele, "
                "rs99999 G allele and rs77777 C allele was associated with an increased "
                "risk of coronary artery disease (OR=2.4 [CI 1.15-5.02], p=0.012)."
            )),
        ],
    ),
    # --- Example 11: cross-sentence linking ---
    ExD(
        text=(
            "Among the top associated variants, rs7654321 showed the strongest signal "
            "for systolic blood pressure. This association reached genome-wide "
            "significance (P=4.2 x 10^-9)."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs7654321"),
            EX(extraction_class="Pvalue", extraction_text="P=4.2 x 10^-9"),
            EX(extraction_class="Sentence", extraction_text=(
                "Among the top associated variants, rs7654321 showed the strongest signal "
                "for systolic blood pressure. This association reached genome-wide "
                "significance (P=4.2 x 10^-9)."
            )),
        ],
    ),
    # --- Example 12: OR + CI only, no p-value ---
    ExD(
        text=(
            "rs678009 risk allele G frequency was significantly higher in "
            "skin cancer patients compared with controls (OR 1.32, "
            "95% CI 1.11 to 1.57)."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs678009"),
            EX(extraction_class="OR", extraction_text="OR 1.32"),
            EX(extraction_class="Sentence", extraction_text=(
                "rs678009 risk allele G frequency was significantly higher in "
                "skin cancer patients compared with controls (OR 1.32, "
                "95% CI 1.11 to 1.57)."
            )),
        ],
    ),
    # --- Example 13: explicit total headcount split across 3+ subgroups ---
    ExD(
        text=(
            "A case-control study was performed in which 830 individuals (410 "
            "patients with rheumatoid arthritis, 390 healthy controls, and 30 "
            "patients from an affected-sibling subgroup) were genotyped for "
            "rs2476601 in a Han Chinese population. The minor allele was "
            "significantly associated with disease risk (OR=1.28, 95% "
            "CI=1.05-1.56, P=0.014)."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs2476601"),
            EX(extraction_class="Pvalue", extraction_text="P=0.014"),
            EX(extraction_class="OR", extraction_text="OR=1.28"),
            EX(extraction_class="Sentence", extraction_text=(
                "A case-control study was performed in which 830 individuals (410 "
                "patients with rheumatoid arthritis, 390 healthy controls, and 30 "
                "patients from an affected-sibling subgroup) were genotyped for "
                "rs2476601 in a Han Chinese population. The minor allele was "
                "significantly associated with disease risk (OR=1.28, 95% "
                "CI=1.05-1.56, P=0.014)."
            )),
            # 3 subgroups (cases + controls + affected-sibling patients) -- use the
            # literal stated total, not just the first two subgroups summed.
            EX(extraction_class="PatientSize", extraction_text="830"),
            EX(extraction_class="Ethnicity", extraction_text="Han Chinese"),
        ],
    ),
    # --- Example 14: allele label attached to rsID ---
    ExD(
        text=(
            "The rs4680G allele and rs4633C allele were significantly less frequent "
            "in cases (P=0.015 and P=0.02, OR=0.60 and OR=0.619, respectively)."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs4680"),
            EX(extraction_class="Pvalue", extraction_text="P=0.015"),
            EX(extraction_class="OR", extraction_text="OR=0.60"),
            EX(extraction_class="Sentence", extraction_text=(
                "The rs4680G allele and rs4633C allele were significantly less frequent "
                "in cases (P=0.015 and P=0.02, OR=0.60 and OR=0.619, respectively)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs4633"),
            EX(extraction_class="Pvalue", extraction_text="P=0.02"),
            EX(extraction_class="OR", extraction_text="OR=0.619"),
            EX(extraction_class="Sentence", extraction_text=(
                "The rs4680G allele and rs4633C allele were significantly less frequent "
                "in cases (P=0.015 and P=0.02, OR=0.60 and OR=0.619, respectively)."
            )),
        ],
    ),
    # --- Example 15: same SNP, multiple subgroup associations ---
    ExD(
        text=(
            "rs290487 was associated with type 2 diabetes in the overall cohort "
            "(OR=2.172, P=0.015), in the male subgroup (OR=1.36, P=0.0063), "
            "and in the female subgroup (OR=1.51, P=0.0085)."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs290487"),
            EX(extraction_class="Pvalue", extraction_text="P=0.015"),
            EX(extraction_class="OR", extraction_text="OR=2.172"),
            EX(extraction_class="Sentence", extraction_text=(
                "rs290487 was associated with type 2 diabetes in the overall cohort "
                "(OR=2.172, P=0.015), in the male subgroup (OR=1.36, P=0.0063), "
                "and in the female subgroup (OR=1.51, P=0.0085)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs290487"),
            EX(extraction_class="Pvalue", extraction_text="P=0.0063"),
            EX(extraction_class="OR", extraction_text="OR=1.36"),
            EX(extraction_class="Sentence", extraction_text=(
                "rs290487 was associated with type 2 diabetes in the overall cohort "
                "(OR=2.172, P=0.015), in the male subgroup (OR=1.36, P=0.0063), "
                "and in the female subgroup (OR=1.51, P=0.0085)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs290487"),
            EX(extraction_class="Pvalue", extraction_text="P=0.0085"),
            EX(extraction_class="OR", extraction_text="OR=1.51"),
            EX(extraction_class="Sentence", extraction_text=(
                "rs290487 was associated with type 2 diabetes in the overall cohort "
                "(OR=2.172, P=0.015), in the male subgroup (OR=1.36, P=0.0063), "
                "and in the female subgroup (OR=1.51, P=0.0085)."
            )),
        ],
    ),
    # --- Example 16: P=0.05 exactly ---
    ExD(
        text=(
            "rs10757278 showed a borderline association with CAD (P=0.05). "
            "rs1333049 was more strongly associated (P=0.03)."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs1333049"),
            EX(extraction_class="Pvalue", extraction_text="P=0.03"),
            EX(extraction_class="Sentence", extraction_text=(
                "rs1333049 was more strongly associated (P=0.03)."
            )),
        ],
    ),
    # --- Example 17: large haplotype -- many SNPs sharing one p-value ---
    ExD(
        text=(
            "The haplotype comprising rs2567206, rs2551188, rs2617266, rs10012, "
            "rs1056836, and rs1800440 was associated with bladder cancer risk "
            "(OR=0.64, P=0.008)."
        ),
        extractions=[
            EX(extraction_class="SNPID", extraction_text="rs2567206"),
            EX(extraction_class="Pvalue", extraction_text="P=0.008"),
            EX(extraction_class="OR", extraction_text="OR=0.64"),
            EX(extraction_class="Sentence", extraction_text=(
                "The haplotype comprising rs2567206, rs2551188, rs2617266, rs10012, "
                "rs1056836, and rs1800440 was associated with bladder cancer risk "
                "(OR=0.64, P=0.008)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs2551188"),
            EX(extraction_class="Pvalue", extraction_text="P=0.008"),
            EX(extraction_class="OR", extraction_text="OR=0.64"),
            EX(extraction_class="Sentence", extraction_text=(
                "The haplotype comprising rs2567206, rs2551188, rs2617266, rs10012, "
                "rs1056836, and rs1800440 was associated with bladder cancer risk "
                "(OR=0.64, P=0.008)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs2617266"),
            EX(extraction_class="Pvalue", extraction_text="P=0.008"),
            EX(extraction_class="OR", extraction_text="OR=0.64"),
            EX(extraction_class="Sentence", extraction_text=(
                "The haplotype comprising rs2567206, rs2551188, rs2617266, rs10012, "
                "rs1056836, and rs1800440 was associated with bladder cancer risk "
                "(OR=0.64, P=0.008)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs10012"),
            EX(extraction_class="Pvalue", extraction_text="P=0.008"),
            EX(extraction_class="OR", extraction_text="OR=0.64"),
            EX(extraction_class="Sentence", extraction_text=(
                "The haplotype comprising rs2567206, rs2551188, rs2617266, rs10012, "
                "rs1056836, and rs1800440 was associated with bladder cancer risk "
                "(OR=0.64, P=0.008)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs1056836"),
            EX(extraction_class="Pvalue", extraction_text="P=0.008"),
            EX(extraction_class="OR", extraction_text="OR=0.64"),
            EX(extraction_class="Sentence", extraction_text=(
                "The haplotype comprising rs2567206, rs2551188, rs2617266, rs10012, "
                "rs1056836, and rs1800440 was associated with bladder cancer risk "
                "(OR=0.64, P=0.008)."
            )),
            EX(extraction_class="SNPID", extraction_text="rs1800440"),
            EX(extraction_class="Pvalue", extraction_text="P=0.008"),
            EX(extraction_class="OR", extraction_text="OR=0.64"),
            EX(extraction_class="Sentence", extraction_text=(
                "The haplotype comprising rs2567206, rs2551188, rs2617266, rs10012, "
                "rs1056836, and rs1800440 was associated with bladder cancer risk "
                "(OR=0.64, P=0.008)."
            )),
        ],
    ),
]


def build_associations(extractions: list) -> dict:
    """Convert a flat list of {class, text} dicts into grouped records:
    one dict per SNPID (with its Pvalue/OR/Sentence), plus the abstract-level
    PatientSize/ControlSize/CohortSize/Ethnicity fields.
    """
    associations, current = [], {}
    patient_size, control_size, ethnicities = None, None, []

    for item in extractions:
        cls, text = item["class"].upper(), item["text"]
        if cls == "SNPID":
            if current.get("SNPID"):
                associations.append(current)
            current = {"SNPID": text, "Pvalue": None, "OR": None, "Sentence": None}
        elif cls == "PVALUE":
            current["Pvalue"] = text
        elif cls == "OR":
            current["OR"] = text
        elif cls == "SENTENCE":
            current["Sentence"] = text
        elif cls == "PATIENTSIZE":
            patient_size = text
        elif cls == "CONTROLSIZE":
            control_size = text
        elif cls == "ETHNICITY":
            if text not in ethnicities:
                ethnicities.append(text)

    if current.get("SNPID"):
        associations.append(current)

    ethnicity = ", ".join(ethnicities) if ethnicities else None
    cohort_size = compute_cohort_size(patient_size, control_size)

    return {
        "associations": associations,
        "patient_size": patient_size,
        "control_size": control_size,
        "cohort_size": cohort_size,
        "ethnicity": ethnicity,
    }


TOTAL_ABSTRACTS = None 
_processed_count = 0


def call_langextract(text, tier: Tier, prompt=PROMPT_FULL, examples=EXAMPLES_FULL, max_retries=3):
    """Call lx.extract() with exponential-backoff retry. Returns None if every attempt fails."""
    global _processed_count
    print(f"[langextract] Gemini model={MODEL_ID} tier={tier}")
    for attempt in range(max_retries):
        try:
            result = lx.extract(
                text_or_documents=text,
                prompt_description=prompt,
                examples=examples,
                model_id=MODEL_ID,
                api_key=get_api_key(tier),
                temperature=0.0,
                max_char_buffer=4000,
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


def extract_langextract(file_number, abstract_id, text, tier: Tier):
    
    if not isinstance(text, str) or not text.strip():
        return []

    # cheap pre-filter: skip abstracts with no rsID token at all
    tokens = set(wordpunct_tokenize(text))
    if not any(t.startswith("rs") for t in tokens):
        return []

    result = call_langextract(text, tier=tier)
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

    time.sleep(1.5)
    return rows
