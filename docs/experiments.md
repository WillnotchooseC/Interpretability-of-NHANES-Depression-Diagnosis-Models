# Experiment guide and limits

[IEEE Access article](https://doi.org/10.1109/ACCESS.2026.3752747) · [Repository overview](../README.md)

## 1. Check inputs before using a GPU

Run all commands at the repository root. The check has no third-party dependency and does not contact any service.

```bash
python3 src/run.py check
```

| Input | Role and provenance at source commit 99e711c |
| --- | --- |
| `data/train.json` | Original order of the 1,076 corrected mixed-SFT input/output pairs. |
| `data/curriculum.json` | Zero-based row indices into the mixed set. Every stage must reconstruct exactly, in order, including the intentional repeats. |
| `data/validation.json` | Shared 90-example corrected validation split. |
| `data/test.json` | One 200-question gold file. The original plain file is its exact projection onto split, input and output. Generation receives only the question text or the question and model decomposition. |
| `data/fixed_decomposition.json` | The 200 progressive first-pass predictions needed to hold decomposition fixed in Table 4. Each is stored once. The original order and two random permutations reconstruct the three inputs. |

Indices retain 432 new examples in stage 1, 429 new plus 107 replays in stage 2, and 215 new plus 92 replays in stage 3. The training pool is identical, but the exposure counts differ. The check detects exact input overlap across splits and compares content and order against the reconstruction fingerprints. These tests do not rule out paraphrase overlap.

## 2. Tables 1–3 · question decomposition

The paper reports Qwen3-8B-Base on a single NVIDIA L4 with PyTorch 2.9.1, Transformers 4.57.1 and SGLang 0.5.9. The [dependency list](../requirements.txt) records reported versions and additional imports. It is not a tested environment lock. Use separate training and inference environments if their accelerator packages require different builds. Use the same data and model revisions in both environments.

```bash
python3 src/train.py mixed
python3 src/train.py progressive
python3 src/train.py mixed --merge
python3 src/train.py progressive --merge
python3 src/run.py decompose mixed
python3 src/run.py decompose progressive
```

The original training implementation uses 4-bit loading and LoRA. Table 1 specifies rank 16, alpha 32, dropout 0.1, learning rate 0.0002 and warmup ratio 0.1. Table 2 reports 680 mixed steps versus 270, 340 and 200 progressive steps. The adapter carries across stages while each stage receives a new optimizer and schedule. The recorded wall times were 8,673 and 8,703 seconds, respectively.

Each inference command starts a fresh local SGLang server for each of three passes. Keep port 30000 free. The repository ignores generated files under `runs/`. Use a fresh run directory when changing inputs. Existing result files are skipped and existing training runs are protected from overwrite.

**Table 3 interpretation.** On unseen patterns, recall rose 8.17 percentage points (paired 95% interval 3.53 to 12.64). The unsupported subquestion rate fell 7.09 points (−12.75 to −1.53). Full coverage rose from 31.67% to 36.00% (difference interval −2.33 to 11.00). The last interval includes zero.

## 3. Table 4 · isolate graph grounding

Use a separately authorized, isolated, read-only Neo4j snapshot of the study graph. Configure `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` and optionally `NEO4J_DATABASE` in your local environment. The driver requests read access. The account itself must have read-only privileges because the model generates database queries. Keep credentials outside the checkout.

```bash
python3 src/run.py graph
python3 src/run.py retrieve fewshot
python3 src/run.py retrieve graphrag
python3 src/evaluate.py queries
python3 src/run.py synthesize fewshot
python3 src/run.py synthesize graphrag
```

The graph count check compares the snapshot with the 11,932 nodes and 108,694 relationships in Section III-B. Equal counts cannot establish identical data. The shared original question, 12 examples, frozen decomposition and static schema are constant. The baseline comes from experiment 1.5, including the original question. The graph arm comes from experiment 2 v2 and preserves its query constraints, answer-value redaction and repair rules. Synthesis uses the base model in a separate pass. The table comparison does not use newly trained decompositions.

Each arm uses the original order followed by permutations with seeds 42 and 43. The runner retains original indices to pair questions after shuffling. Original saved query outputs have empty final answers. The synthesis command is a reconstruction using the common answer prompt. It cannot recover the original final-answer decisions.

| Archived execution counts checked during cleanup | Original | Seed 42 | Seed 43 |
| --- | ---: | ---: | ---: |
| Few-shot failures on 168 unseen search steps | 10 | 9 | 10 |
| GraphRAG failures on 168 unseen search steps | 2 | 2 | 1 |

Both methods had zero failures on the 121 seen steps in all three orders. The unseen failure rates round to 5.8 ± 0.3% and 1.0 ± 0.3% across orders. They are step-level rates. The original repository's [row containment scorer](../src/row_score.py) gives partial credit for field overlap and excludes question echoes. Its output is labeled as a diagnostic. The precise mapping to all published gold-row scores could not be verified.

### Supplementary experiment

```bash
python3 src/run.py retrieve rescue
python3 src/evaluate.py queries
```

This arm uses the original order only. The historical v2 rescue output sets the general rescue flag on 25 steps and the execution-feedback retry flag on 7 of 289. These counters can overlap. Section IV-C reports 7 activations. Confirm the exact trigger definition before reporting the implementation counter as the article's measure.

## 4. Evaluate new outputs

The final per-question adjudications were unavailable. The following offline workflow is for **new assessments**. It does not send questions to an outside service.

```bash
python3 src/evaluate.py export decomposition
python3 src/evaluate.py export answers
```

In the resulting local `runs/*-labels.json` files, fill only the null values with JSON booleans. For each reference subquestion, record whether its meaning is covered. For each predicted subquestion, record whether the question supports it. For each final answer, determine correctness against the question and reference answer using a documented rubric. Preserve the original question IDs and record how adjudicators resolved disagreements.

```bash
python3 src/evaluate.py score decomposition
python3 src/evaluate.py score answers
```

The new analysis averages per-question rates over three runs, then across questions. It reports a paired bootstrap over question IDs for decomposition and a paired Wilcoxon test for final answers. Empty prediction lists receive zero recall, zero full coverage and zero unsupported proportion. Record this convention when comparing new estimates. Original judgments, rubric, aggregation choices and scoring scripts must be independently verified before claiming exact numerical replication.

## 5. Other parts of the article

- **Classifier study and graph construction (Sections III-A/B, IV-A, Appendix E).** Four classifiers across five ratios were evaluated on a shared 290-person test cohort. Rebuilding this part requires the cohort definition, split IDs, preprocessing, classifier and SHAP generation code, and graph import pipeline. A complete implementation was not identified in this snapshot. The old database dump needs separate provenance and disclosure review. It has not been repackaged.
- **Questionnaire (Section IV-D and Appendix D).** The article reports 33 returned questionnaires and 32 complete sets of five ratings. The public app and local account database are not the questionnaire analysis. This release does not distribute participant records or claim to replicate Figure 8.
- **Scope.** The paper's explanation results describe the evaluated schema and task families. Neither treatment recommendations nor diagnostic performance can be inferred from the QA metrics.
