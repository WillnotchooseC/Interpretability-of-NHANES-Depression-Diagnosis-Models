# Explainable AI with SHAP and GraphRAG

**Which features drove this prediction? Would another model point to the same ones?**

We train a large language model (LLM) to plan how to answer a practitioner’s question. It learns to separate **what to retrieve** from **how to combine the evidence**. GraphRAG then retrieves predictions and SHAP feature attributions from a knowledge graph so practitioners can check the explanation.

[**Enhancing Interpretability of Depression Diagnosis Models With LLM-Generated Chain-of-Thought Explanations**](https://ieeexplore.ieee.org/document/11789567)

Lei Yao and Susan McRoy · *IEEE Access* · Vol. 14 (2026), pp. 178773–178787

[IEEE Xplore](https://ieeexplore.ieee.org/document/11789567) · [DOI 10.1109/ACCESS.2026.3752747](https://doi.org/10.1109/ACCESS.2026.3752747) · [**BibTeX**](#citation) · [LLM training](#training-an-llm-for-question-decomposition) · [Results](#results-on-unseen-question-templates) · [Run guide](docs/experiments.md)

## Medical machine learning case study

We study conversational XAI using four depression prediction models trained on National Health and Nutrition Examination Survey (NHANES) data. A clinician might ask which biomarker had the strongest influence in each model for the same person, and whether those influences had the same direction.

![For one NHANES case, the strongest local contributions were total cholesterol for logistic regression (+0.240 SHAP), blood lead for naive Bayes (−0.217), and albumin for random forest (+0.061).](docs/assets/graphrag-qa.png)

### How can one graph query support three reasoning steps?

The [reference plan for test question 101](data/test.json#L2706-L2707) has three steps. Only the first calls for a graph lookup.

| Step | Subquestion in plain English | Type |
| --- | --- | --- |
| 1. Retrieve | For this case, what are the signed SHAP values of every biomarker in each of the three models? | `searching` |
| 2. Rank | Within each model, which biomarker has the largest absolute SHAP value? | `aggregation` |
| 3. Compare | How do the selected biomarkers differ in identity, direction and magnitude? | `aggregation` |

**Reference answer.** Total cholesterol raised the logistic regression score (+0.240), blood lead lowered the naive Bayes score (−0.217), and albumin raised the random forest score (+0.061). [Source values](data/test.json#L3003). These contributions describe individual predictions and do not establish medical causation.

**Where can the plan go wrong?** The [saved model plan](data/fixed_decomposition.json#L103) also requests global feature tendencies. The question only asks about one person. This extra lookup illustrates why we measure unsupported subquestions alongside recall.

## Training an LLM for question decomposition

We study **multi-step reasoning** by evaluating the subquestions a model generates. We fine-tune Qwen3-8B-Base to produce a structured `<PLAN>` and a `<DECOMPOSITION>` with typed subquestions. All 1,076 unique [training pairs](data/train.json) include both parts. The [training code](src/train.py#L61-L75) supervises the assistant’s response.

- **Searching.** A retrieval subquestion should be answerable with one target graph query. The [Cypher prompt](src/retrieval.py#L738-L753) asks for one query per search step. One query can return many rows and traverse several relationships.
- **Aggregation.** A subquestion identifies a comparison, ranking or other operation on evidence. The [retrieval code](src/retrieval.py#L114-L125) passes only search steps to query generation. The [answer synthesis prompt](src/retrieval.py#L816-L827) asks the LLM to combine the returned rows using the original question.

We compared two ways of ordering the training data. Mixed training combined all difficulty levels. In **progressive supervised fine-tuning (SFT)**, we kept one LoRA adapter across three stages. Each stage introduced longer decompositions, with earlier examples replayed in stages two and three.

| Stage | Subquestions per new example | New examples | Replayed examples |
| --- | ---: | ---: | ---: |
| 1 | 1 | 432 | 0 |
| 2 | 2 | 429 | 107 |
| 3 | 3 or 4 | 215 | 92 |

Counts come from the [training split](data/train.json) and [curriculum](data/curriculum.json). Both conditions used the same unique examples. Replay changed the number of times the model saw some examples.

## Results on unseen question templates

We evaluated 100 questions with familiar templates and 100 with unseen templates. The tables below report results for the unseen set.

### Did progressive training improve the plan?

| Table 3 · Question decomposition | Mixed SFT | Progressive SFT |
| --- | ---: | ---: |
| Recall of required subquestions | 57.83% | **66.00%** |
| Share of unsupported subquestions | 44.30% | **37.21%** |
| Questions with complete coverage | 31.67% | 36.00% |

Progressive SFT increased subquestion recall by 8.17 percentage points and reduced the unsupported share by 7.09 points. The improvement in complete coverage was inconclusive. Its [paired 95% interval](docs/experiments.md) included zero.

### Did GraphRAG retrieve better evidence for the same plans?

The [Neo4j schema](src/retrieval.py#L13-L27) links cases, predictions, model runs and SHAP values. For this separate experiment, we held the [predicted decompositions](data/fixed_decomposition.json), graph schema and 12 demonstrations fixed. Graph-based retrieval-augmented generation (GraphRAG) used the original question and earlier results to recover entities and choose graph paths before generating Cypher.

| Table 4 · Evidence retrieval and question answering | Few-shot | GraphRAG |
| --- | ---: | ---: |
| Gold-row recall (required database rows retrieved) | 57.8% | **90.6%** |
| Final-answer correctness | 64.7% | **73.7%** |

On familiar templates, both methods retrieved about 98% of the required rows. These experiments measure planning and question answering on this task. They do not establish general reasoning gains, diagnostic accuracy or changes in clinicians’ trust.

## Adapting the method to other domains

The same approach could help a clinician inspect a different risk model or a maintenance engineer ask which sensor readings raised a machine’s predicted failure risk. In either setting, the graph must connect each prediction to the correct model run and its SHAP values.

To adapt the method, define the domain’s cases, features, output scale and SHAP reference, update the graph schema and query examples, then validate retrieval and answers against domain-specific reference questions. The published experiments cover the depression prediction case study. Cross-domain performance remains untested.

## Check the study inputs

Run the local check from the repository root with Python 3.9 or later. It uses only the standard library. Model training and inference require a separate environment compatible with the GPU dependencies.

```bash
python3 src/run.py check
```

The script verifies the curriculum, replay order and data splits, then reconstructs the three query orders. It checks 439 reference subquestions and 289 search steps from the saved model predictions. This check does not train a model or recompute the paper’s scores.

## Code and data for each experiment

| Paper | Files |
| --- | --- |
| Tables 1–3 · question decomposition | [Inputs](data/) · [Training](src/train.py) · [Decomposition](src/inference.py) |
| Table 4 · text-to-Cypher retrieval and answer synthesis | [Experiment driver](src/run.py) · [Retrieval](src/retrieval.py) |
| Evaluation and scope | [Scoring](src/evaluate.py) · [Run guide, evidence and missing inputs](docs/experiments.md) |

The [200 test questions](data/test.json) and [fixed decompositions](data/fixed_decomposition.json) support comparisons of planning and retrieval. The code also includes a supplementary neighborhood rescue method. The original graph, trained weights and final judgments are external requirements for full replication. See the [run guide](docs/experiments.md) for what can be reproduced from this checkout.

## API keys

**No OpenAI API key is required for this paper release.** Training and generation use local models. The scoring tools read local judgments. Live graph queries require a separate Neo4j connection.

If you are using the older OpenAI-based scripts, set your own `OPENAI_API_KEY` in the process environment. Never put a key in a Python file, notebook or Git commit. See the [OpenAI quickstart](https://developers.openai.com/api/docs/quickstart/).

## Citation

If you use the methods or results in your research, please cite the [IEEE Access article](https://doi.org/10.1109/ACCESS.2026.3752747). If you reuse the code, also record the release or commit you used.

[BibTeX file](docs/yao-mcroy-2026.bib) · [CITATION.cff](CITATION.cff)

```bibtex
@article{YaoMcRoy2026GraphRAG,
  author  = {Yao, Lei and McRoy, Susan},
  title   = {{Enhancing Interpretability of Depression Diagnosis Models
              With LLM-Generated Chain-of-Thought Explanations}},
  journal = {IEEE Access},
  year    = {2026},
  volume  = {14},
  pages   = {178773--178787},
  doi     = {10.1109/ACCESS.2026.3752747},
  url     = {https://doi.org/10.1109/ACCESS.2026.3752747}
}
```
