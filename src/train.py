"""Two paper training conditions, sharing the original LoRA training loop."""
import os
import gc
import json
import copy
import argparse
import torch
from datetime import datetime
from typing import Dict, List

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, PeftModel, TaskType

# ====================================================================
# Configuration
# ====================================================================

from data import ROOT, RUNS, splits, save
BASE_DIR = str(ROOT)
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_ROOT = str(RUNS)

MODEL_NAME = "Qwen/Qwen3-8B-Base"

SYSTEM_PROMPT = (
    "You are a question decomposition assistant. Given a complex question, "
    "break it down into a sequence of simpler sub-questions that can be answered independently. "
    "For each step, provide a clear sub-question and label its type as either 'searching' "
    "(retrieving specific information) or 'aggregation' (combining results from previous steps)."
)
MAX_SEQ_LENGTH = 1024
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
LEARNING_RATE = 2e-4
NUM_EPOCHS = 10
PER_DEVICE_TRAIN_BATCH = 4
PER_DEVICE_EVAL_BATCH = 4
GRADIENT_ACCUMULATION = 4
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 10
EVAL_STEPS = 50
SAVE_STEPS = 50
SAVE_TOTAL_LIMIT = 3
SEED = 42
IGNORE_INDEX = -100

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_messages(sample):
    """Convert sample to chat messages list."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": sample["input"]},
        {"role": "assistant", "content": sample["output"]},
    ]

def preprocess_function(examples, tokenizer, max_length):
    """
    Tokenize chat messages and create labels that mask everything
    except the assistant's response (instruction tuning style).

    Only the assistant tokens contribute to the loss.
    """
    input_ids_list = []
    labels_list = []
    attention_mask_list = []

    # <|im_end|> token id - must be included in labels for model to learn to stop
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    for i in range(len(examples["messages"])):
        messages = examples["messages"][i]

        # Tokenize full conversation
        # enable_thinking=False: disable Qwen3's <think> tags
        full_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False,
            enable_thinking=False,
        )
        full_ids = tokenizer(
            full_text, truncation=True, max_length=max_length,
            add_special_tokens=False,
        )["input_ids"]

        # Ensure the sequence ends with <|im_end|>
        if full_ids[-1] != im_end_id:
            full_ids.append(im_end_id)

        # Tokenize prompt only (system + user), to find where assistant starts
        prompt_messages = messages[:-1]  # exclude assistant
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = tokenizer(
            prompt_text, truncation=True, max_length=max_length,
            add_special_tokens=False,
        )["input_ids"]

        # Labels: IGNORE_INDEX for prompt tokens, real ids for assistant tokens
        labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids):]

        # Ensure same length
        assert len(labels) == len(full_ids), (
            f"Length mismatch: labels={len(labels)}, ids={len(full_ids)}"
        )

        input_ids_list.append(full_ids)
        labels_list.append(labels)
        attention_mask_list.append([1] * len(full_ids))

    return {
        "input_ids": input_ids_list,
        "labels": labels_list,
        "attention_mask": attention_mask_list,
    }

def build_dataset(filepath, tokenizer, max_length):
    """Load JSON and tokenize into training dataset."""
    raw = load_json(filepath)
    records = [{"messages": build_messages(s)} for s in raw]
    ds = Dataset.from_list(records)

    ds = ds.map(
        lambda examples: preprocess_function(examples, tokenizer, max_length),
        batched=True,
        remove_columns=["messages"],
        desc="Tokenizing",
    )
    return ds

def load_model_and_tokenizer(model_name):
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model with QLoRA 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",  # or "eager" if sdpa not supported
    )
    model.config.use_cache = False

    print("Applying LoRA...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer

def train_custom(args):
    """Fit the mixed baseline using all training examples."""
    output_dir = os.path.join(OUTPUT_ROOT, args.output_name)
    os.makedirs(output_dir, exist_ok=True)

    train_path = args.train_file if os.path.isabs(args.train_file) else os.path.join(DATA_DIR, args.train_file)

    print(f"\n{'='*60}")
    print(f"  Mixed SFT '{args.output_name}': {train_path}")
    print(f"  Output: {output_dir}")
    print(f"{'='*60}\n")

    val_path = args.val_file

    model, tokenizer = load_model_and_tokenizer(args.model_name)
    train_dataset = build_dataset(train_path, tokenizer, args.max_seq_len)
    val_dataset = build_dataset(val_path, tokenizer, args.max_seq_len)
    print(f"  Train: {len(train_dataset)}  Val: {len(val_dataset)}")

    return _run_training(model, tokenizer, train_dataset, val_dataset, output_dir, args,
                          run_name=args.output_name)

def train_curriculum(args):
    """Carry the adapter forward, resetting optimizer and schedule at each stage."""
    output_dir = os.path.join(OUTPUT_ROOT, args.output_name)
    os.makedirs(output_dir, exist_ok=True)

    val_path = args.val_file if os.path.isabs(args.val_file) else os.path.join(DATA_DIR, args.val_file)

    print(f"\n{'='*60}")
    print(f"  Curriculum run '{args.output_name}': {len(args.stage_files)} stage(s)")
    print(f"  Output: {output_dir}")
    print(f"{'='*60}\n")

    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, trust_remote_code=True, padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading model with QLoRA 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    base_model.config.use_cache = False

    if args.init_adapter:
        print(f"Resuming curriculum from existing adapter: {args.init_adapter}")
        model = PeftModel.from_pretrained(base_model, args.init_adapter, is_trainable=True)
    else:
        print("Applying fresh LoRA...")
        lora_config = LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    val_dataset = build_dataset(val_path, tokenizer, args.max_seq_len)

    stage_epochs = args.stage_epochs or [args.epochs] * len(args.stage_files)
    if len(stage_epochs) != len(args.stage_files):
        raise ValueError("--stage_epochs must have the same length as --stage_files")

    best_dir = None
    for i, stage_file in enumerate(args.stage_files, start=1):
        if i < args.start_stage:
            print(f"Skipping stage {i} ({stage_file}) -- resuming from stage {args.start_stage}")
            continue

        stage_path = stage_file if os.path.isabs(stage_file) else os.path.join(DATA_DIR, stage_file)
        stage_name = f"stage{i}"
        stage_output_dir = os.path.join(output_dir, stage_name)
        os.makedirs(stage_output_dir, exist_ok=True)

        print(f"\n{'-'*60}")
        print(f"  Stage {i}/{len(args.stage_files)}: {stage_path}")
        print(f"  Output: {stage_output_dir}")
        print(f"{'-'*60}\n")

        train_dataset = build_dataset(stage_path, tokenizer, args.max_seq_len)
        print(f"  Stage {i} train: {len(train_dataset)}  Val: {len(val_dataset)}")

        stage_args = copy.copy(args)
        stage_args.epochs = stage_epochs[i - 1]

        is_last_stage = (i == len(args.stage_files))
        best_dir = _run_training(
            model, tokenizer, train_dataset, val_dataset, stage_output_dir, stage_args,
            run_name=f"{args.output_name}_{stage_name}", cleanup=is_last_stage,
        )

    # Point the merge step at the final adapter.

    final_dir = os.path.join(output_dir, "best_model")
    if best_dir and os.path.abspath(best_dir) != os.path.abspath(final_dir):
        os.symlink(os.path.abspath(best_dir), final_dir)

    print(f"\nCurriculum training complete. Final model: {best_dir}")
    print(f"Aliased at: {final_dir}")
    return best_dir

def _run_training(model, tokenizer, train_dataset, val_dataset, output_dir, args, run_name=None, cleanup=True):

    # Data collator (dynamic padding)
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        max_length=args.max_seq_len,
        label_pad_token_id=IGNORE_INDEX,
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        bf16=True,
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=SEED,
        report_to="wandb" if args.use_wandb else "none",
        run_name=f"qwen3-8b-sft-{run_name or 'exp'}-{datetime.now().strftime('%m%d_%H%M')}" if args.use_wandb else None,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        remove_unused_columns=False,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    # Train
    print("\nTraining...")
    if args.resume:
        trainer.train(resume_from_checkpoint=args.resume)
    else:
        trainer.train()

    # Save best model
    best_dir = os.path.join(output_dir, "best_model")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    print(f"Best model saved to {best_dir}")

    # Save training history
    with open(os.path.join(output_dir, "training_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    # Cleanup GPU memory. In curriculum runs, model/tokenizer must survive
    # into the next stage (weights carry over) -- only the just-finished
    # trainer/optimizer state is disposable there.
    import gc
    if cleanup:
        del trainer, model, tokenizer
    else:
        del trainer
    gc.collect()
    torch.cuda.empty_cache()
    print("GPU memory cleared.")

    return best_dir

def merge_one(model_name, lora_dir, merged_dir):
    label = os.path.basename(os.path.dirname(lora_dir.rstrip("/")))

    if not os.path.exists(lora_dir):
        raise FileNotFoundError(lora_dir)

    print(f"\n{'='*60}")
    print(f"  Merging {label}: {lora_dir}")
    print(f"  Output: {merged_dir}")
    print(f"{'='*60}")

    # Load base model
    print("  Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    # Load base tokenizer (NOT the LoRA one, to avoid vocab mismatch)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True,
    )

    # Load and merge LoRA
    print("  Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base_model, lora_dir)
    print("  Merging...")
    model = model.merge_and_unload()

    # Save merged model
    print("  Saving merged model...")
    model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    print(f"  Done! Saved to {merged_dir}")

    # Cleanup
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()
    print("  GPU memory cleared.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regime", choices=("mixed","progressive"))
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    out = RUNS / args.regime
    if args.merge:
        if (out / "merged_model").exists():
            parser.error("Use a fresh run directory before merging again.")
        merge_one(MODEL_NAME, str(out / "best_model"), str(out / "merged_model"))
        return
    if out.exists():
        parser.error(f"Existing run at {out}. Move it aside before starting another run.")
    _, stages, _, _ = splits()
    args.train_file = str(ROOT / "data/train.json")
    args.val_file = str(ROOT / "data/validation.json")
    args.output_name, args.model_name = args.regime, MODEL_NAME
    args.lr, args.epochs = LEARNING_RATE, NUM_EPOCHS
    args.batch_size, args.grad_accum = PER_DEVICE_TRAIN_BATCH, GRADIENT_ACCUMULATION
    args.max_seq_len, args.use_wandb, args.resume = MAX_SEQ_LENGTH, False, None
    if args.regime == "mixed":
        train_custom(args)
    else:
        args.start_stage, args.init_adapter, args.stage_epochs = 1, None, None
        args.stage_files = []
        for i, stage in enumerate(stages, 1):
            path = out / f"input-{i}.json"
            save(path, stage)
            args.stage_files.append(str(path))
        train_curriculum(args)


if __name__ == "__main__":
    main()
