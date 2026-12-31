# Question decomposition · Exploratory GRPO experiments

These experiments were conducted during development and were omitted from the final paper. They examine whether a model repeats sub-questions or continues generating after a complete answer. All results below describe a single archived set of predictions. They do not establish clinical performance.

[Six-experiment table](six-experiments.csv) · [Training code and run notes](historical/README.md) · [Aggregate JSON](audit.json) · [Verification script](audit.cjs)

## What the archive shows

The 100 test questions and reference strings agree in order across all six experiments. In the saved predictions, Exp1 repeated a literal sub-question on 51 questions and Exp6 on 4. Of the 100 pairs, 47 showed a duplicate only in Exp1, four in both, none only in Exp6, and 49 in neither. The four shared cases also contain duplicates in the references. On the other 96 questions, the corresponding counts are 47 and 0.

Exp1 used a 996-example base training set. The archived GRPO script defaults to the merged Exp1 model and the same file. Exp5 provides a useful control using 1,996 SFT examples, including all 996 base inputs. It achieves 99 count matches and only three literal duplicate cases. Training compute and data composition differ.

| Experiment | Default training set size | Literal duplicates | Judged redundancy | Count matches | Predicted mean | Aligned similarity |
|---|---:|---:|---:|---:|---:|---:|
| [Exp1](https://github.com/WillnotchooseC/Interpretability-of-NHANES-Depression-Diagnosis-Models/blob/839070e16e62934343f6a1570f4b1325b7480b15/nhanes_model/exp1/metrics_both.json) · Base SFT | 996 | 51 | 57 | 25 | 6.19 | 0.9569 |
| [Exp2](https://github.com/WillnotchooseC/Interpretability-of-NHANES-Depression-Diagnosis-Models/blob/839070e16e62934343f6a1570f4b1325b7480b15/nhanes_model/exp2/metrics_both.json) · Mix-replace SFT | 1,102 | 21 | 26 | 47 | 5.77 | 0.9642 |
| [Exp3](https://github.com/WillnotchooseC/Interpretability-of-NHANES-Depression-Diagnosis-Models/blob/839070e16e62934343f6a1570f4b1325b7480b15/nhanes_model/exp3/metrics_both.json) · Domain expansion | 1,296 | 17 | 26 | 48 | 5.73 | 0.9645 |
| [Exp4](https://github.com/WillnotchooseC/Interpretability-of-NHANES-Depression-Diagnosis-Models/blob/839070e16e62934343f6a1570f4b1325b7480b15/nhanes_model/exp4/metrics_both.json) · SQA expansion | 1,364 | 20 | 30 | 47 | 5.82 | 0.9645 |
| [Exp5](https://github.com/WillnotchooseC/Interpretability-of-NHANES-Depression-Diagnosis-Models/blob/839070e16e62934343f6a1570f4b1325b7480b15/nhanes_model/exp5/metrics_both.json) · Large SQA expansion | 1,996 | 3 | 3 | 99 | 2.67 | 0.9821 |
| [Exp6](https://github.com/WillnotchooseC/Interpretability-of-NHANES-Depression-Diagnosis-Models/blob/839070e16e62934343f6a1570f4b1325b7480b15/nhanes_model/exp6/metrics_both.json) · Base SFT + GRPO | 996 | 4 | 4 | 99 | 2.85 | 0.9786 |

All case counts are out of 100. The reference mean is 2.65. See [the full CSV](six-experiments.csv) for both views. Training sizes refer to the configured data files. No exact training input appeared in the test set. Similar templates or paraphrases may still overlap.

## Why the view matters

The top-level comparison table uses truncated outputs. In that view Exp1 and Exp6 both have four judged redundant cases. Count matches are 100 vs. 99 and mean aligned similarities are 0.9800 vs. 0.9786. Exp1 after truncation and Exp6 as saved are identical on 82 questions.

Every archived raw Exp1 prediction contains U+FFFD, the Unicode replacement character. No other group has it. The historical truncation function changes all 100 Exp1 predictions and none of the other 500. Some archived inference paths already truncate before saving, and evaluation can reuse cached predictions. The term **raw** here means the text in the stored predictions. Uniform pre-processing, generation limits, chat templates, and stop settings could not be established. The observed difference could reflect both model and inference pipeline effects.

* Literal duplicates are measured within one answer after stripping the type annotation and normalizing whitespace and case. Extra occurrences count all copies beyond the first. Step 1 restarts count answers with at least two lines starting with that step marker.
* Judged redundancy uses the archived embedding candidate screen and model verdicts, including semantically equivalent and subset pairs. The raw counts were 390 pairs in Exp1 and 5 in Exp6. Identical text in the two views nevertheless received different redundancy flags on 1, 4 and 3 cases in Exp2, Exp3 and Exp4, respectively.
* Aligned similarity is averaged over matched sub-question pairs. It does not penalize every extra output. Type agreement compares positions up to the shorter length, so malformed line endings can affect this metric. The format check only tests for the presence of key markers.
* Training used a different definition of repetition based on the ratio of unique entity signatures. The historical defaults weighted entities 30%, count 25%, repetition 15%, semantics 10%, format 10% and type 10%. No isolated ablation of the repetition term was identified.

## Downstream sensitivity

On test row 19 (one-based), Exp6 produced 21 distinct sub-questions for a reference with one. This accounts for the entire 20-query difference between Exp1 and Exp6. The archived Cypher files include filtered, deduplicated queries from truncated answers. Execution and nonempty results say nothing on their own about answer correctness.

| Sample | Exp1 executed | Exp6 executed | Exp1 nonempty | Exp6 nonempty |
|---|---:|---:|---:|---:|
| Full set | 186/233 | 205/253 | 172/233 | 192/253 |
| Sensitivity check omitting row 19 from both | 185/232 | 184/232 | 171/232 | 171/232 |

The full set remains the primary analysis. The March README used different Cypher counts. These counts come directly from per-query records and agree with the archived combined metrics.

## Evidence and reproduction

The original training history files cover Exp1 through Exp5. No original Exp6 reward trajectory was found. Later resume logs do not establish that they correspond to Exp6. The later default training script targets a separate decomp_v1 run. The archived training and merge scripts describe model lineage, but the exact checkpoint, inference commands, and sample generation settings remain unverified.

Run the checks from this directory with Node.js 18+ and Git against a full local clone containing the archived commit. For a filtered clone, follow the [cache instructions](historical/README.md) first. This reads JSON blobs directly without checking out or executing historical code. No model, database, API key or npm package is needed.

```bash
node audit.cjs /path/to/local/repository
node audit.cjs /path/to/local/repository --csv
```

The first command prints the same aggregate fields as [audit.json](audit.json). The second prints [six-experiments.csv](six-experiments.csv). The script verifies per-question alignment, stored truncation, count and type parsing, previously judged metric aggregates, the five SFT histories and downstream query totals. It does not retrain models or regenerate semantic scores and verdicts. Training and log interpretation above reflects a separate source review.

The historical revision is `839070e16e62934343f6a1570f4b1325b7480b15` of `WillnotchooseC/Interpretability-of-NHANES-Depression-Diagnosis-Models`. Relevant files include `train.py`, `grpo_train.py`, `merge_grpo.py`, `evaluate.py`, `nhanes_model/exp*/`, `cypher_results/` and `data/`. Follow-up training code and logs were inspected at `99e711c7`.

## Next controlled comparison

Regenerate Exp1 and Exp6 with identical decoding and stopping settings. Record generated token IDs, finish reasons, and text before and after truncation. Compare continued SFT, full GRPO, and GRPO with the repetition term removed under matched budgets and multiple seeds. Keep Exp5 as the larger-data control. Report the full results alongside any sensitivity analysis.
