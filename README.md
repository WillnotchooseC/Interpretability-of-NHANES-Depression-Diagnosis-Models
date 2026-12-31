> **Exploratory branch** · [SFT and GRPO study](research/grpo/README.md) · [Six experiments](research/grpo/six-experiments.csv) · [Training code](research/grpo/historical/README.md)
> These early experiments were omitted from the published article. The paper experiments are documented below.

# Explaining model predictions with GraphRAG

[**Enhancing Interpretability of Depression Diagnosis Models With LLM-Generated Chain-of-Thought Explanations**](https://ieeexplore.ieee.org/document/11789567)

Lei Yao and Susan McRoy · *IEEE Access* 14 (2026), 178773–178787 · [DOI](https://doi.org/10.1109/ACCESS.2026.3752747) · [Citation](CITATION.cff)

**Which features mattered most to this prediction, and would a different classifier give the same explanation?** We turned predictions and SHAP feature contributions from four classifiers trained at five class ratios into a Neo4j graph. The case study uses NHANES data. A language model breaks a question into smaller requests, queries the graph, and explains what the retrieved records show.

A system can fail twice. It can leave a request out of its plan. It can also produce a valid database query that retrieves the wrong evidence. We tested these stages separately on **100 questions with familiar patterns and 100 with unseen patterns**.

## What improved on unseen patterns?

| Question | Comparison | Published result |
| --- | --- | ---: |
| Did the plan cover the required subquestions? | Mixed → progressive SFT | **57.83% → 66.00%** recall |
| Did the plan introduce unsupported subquestions? | Mixed → progressive SFT | **44.30% → 37.21%** unsupported |
| Did generated queries find the required rows? | Few-shot → GraphRAG | **57.8% → 90.6%** recall |
| Did the final answer satisfy the task? | Few-shot → GraphRAG | **64.7% → 73.7%** correct |

**Training order.** Both models used the same 1,076 unique examples. Progressive training continued one LoRA adapter through increasingly complex tasks with replay. The gain in full-question coverage was inconclusive. Its paired 95% interval included zero.

**Graph grounding.** We fixed the decomposition and shared the schema and demonstrations. GraphRAG used the original question and previous results to recover entities and select graph paths before generating Cypher. For example, when a plan omits the names of classifiers to compare, the original question can supply them. On familiar patterns, both methods already retrieved about 98% of the required rows.

The results above come from Tables 3 and 4 of the article. They measure explanations of predictions. Clinical diagnostic accuracy is a separate question.

## API keys

**No OpenAI API key is required for this paper release.** Training and generation use local models. The scoring tools read local judgments. Live graph queries require a separate Neo4j connection.

If you are using the older OpenAI-based scripts, set your own `OPENAI_API_KEY` in the process environment. Never put a key in a Python file, notebook or Git commit. See the [OpenAI quickstart](https://developers.openai.com/api/docs/quickstart/).

## Check the study inputs

Run the local check from the repository root with Python 3.9 or later. It uses only the standard library. Model training and inference require a separate environment compatible with the GPU dependencies.

```bash
python3 src/run.py check
```

It verifies the curriculum and replay order, data splits, 439 reference subquestions and 289 search steps. It also reconstructs the three query orders. This check does not train a model or recompute the paper's percentages.

## Follow an experiment

| Paper | Files |
| --- | --- |
| Tables 1–3 · mixed and progressive training | [Inputs](data/) · [Training](src/train.py) · [Decomposition](src/inference.py) |
| Table 4 · few-shot, GraphRAG and supplementary neighborhood rescue | [Experiment driver](src/run.py) · [Retrieval](src/retrieval.py) |
| Evaluation and scope | [Scoring](src/evaluate.py) · [Run guide, evidence and missing inputs](docs/experiments.md) |

This release covers the two controlled QA comparisons and the supplemental retrieval method. The original graph, trained weights and final judgments are external requirements. See the [run guide](docs/experiments.md) for what can be reproduced from this checkout.
