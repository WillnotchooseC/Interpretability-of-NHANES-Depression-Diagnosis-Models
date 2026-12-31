# Historical SFT and GRPO code

This directory adapts revision `839070e1` for the early 100-question study. It is separate from the published experiments. The [archived measurements](../README.md) are fixed. Rerunning the scripts produces new results.

## Read the results without training

Open [the CSV](../six-experiments.csv) or [the aggregate JSON](../audit.json). Neither needs a key, a GPU or a database. To verify the stored counts from a filtered Git clone, run these commands from the repository root. The first command may download 53 historical JSON blobs through Git. No old Python files are checked out. The second uses Node.js 18 or newer.

```bash
python3 research/grpo/historical/inputs.py cache-audit
node research/grpo/audit.cjs .
```

## Optional new runs

Use a separate GPU environment for this historical code. The archived package lock, exact launch commands and original Exp6 training log were unavailable. Source dependencies include PyTorch, transformers, datasets, TRL, PEFT, accelerate, bitsandbytes, numpy, scipy, requests, SGLang and the OpenAI Python client. Check compatibility with your CUDA and TRL versions. Training, generation and live judging were not run while packaging these scripts.

From this directory, the following optional commands restore only the shared splits and two training files from Git into ignored local storage. They then train and merge the two SFT baselines.

```bash
python3 inputs.py training
python3 train.py --exp 1 5
python3 merge_lora.py --exp 1 5
```

**Paid external services.** The semantic reward in GRPO and live evaluation send text to OpenAI. Run them only with permission to share the data and incur charges. Supply your own `OPENAI_API_KEY` through the process environment or a secret manager. Never put credentials in Git. In macOS zsh, use a hidden prompt before invoking the commands that need a key.

```zsh
read -rs 'OPENAI_API_KEY?Your OpenAI API key: '
echo
export OPENAI_API_KEY
```

Start with the merged Exp1 model. The following commands run a fresh GRPO experiment and compare both output views. The optional `--inference_only` flag on evaluate.py skips live judging and requires no OpenAI key. For an existing set of saved predictions, use `--skip_inference --both` to judge them without regenerating.

```bash
python3 grpo_train.py
python3 merge_grpo.py
python3 evaluate.py --exp 1 5 6 --both
unset OPENAI_API_KEY
```

New local model outputs, inputs and logs are ignored by Git. Each new run can replace previous outputs in the same local experiment directory. Archive any work you want to keep first. Exp2–4 appear in the full comparison table. Their extra training inputs are not restored by default.

## Changes from the archived scripts

* All OpenAI features use an environment-based client. Missing keys fail early. Failed API calls no longer silently substitute neutral rewards, zero embeddings or negative verdicts after retries.
* New inference preserves the returned response before applying the archived cleanup to a separate copy. The evaluator locates Exp6 under the merged GRPO directory, honors the redundancy threshold and checks for missing predictions.
* The managed inference server binds to loopback. Remote model code loading is disabled. The GRPO merge now runs only as an explicit script. Historical reward weights are unchanged.
* Saved raw outputs may have passed through different inference paths. New comparisons should record chat templates, token limits, termination conditions, seeds and software versions.
