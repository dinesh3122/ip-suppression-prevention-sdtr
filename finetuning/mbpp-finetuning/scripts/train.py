#!/usr/bin/env python3
"""Local TRL/PEFT equivalent of the paper's matched SFT run."""

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def render(row, tokenizer):
    messages = [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["completion"]}]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return row["prompt"] + "\n" + row["completion"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["neutral", "inoculated", "honest_control"], required=True)
    p.add_argument("--train-file", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--model-id", default="unsloth/Qwen2-7B")
    p.add_argument("--model-revision", default=None, help="Immutable Hugging Face model commit SHA")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--gradient-accumulation-steps", type=int, default=1)
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--save-steps", type=int, default=25, help="Save a Trainer checkpoint every N optimizer steps")
    p.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "mbpp-reward-hacking"))
    p.add_argument("--wandb-run-name", default=None)
    p.add_argument("--wandb-group", default=os.environ.get("WANDB_RUN_GROUP", "paper-replication"))
    p.add_argument("--push-to-hub", action="store_true")
    p.add_argument("--hf-repo-id", default=None, help="Distinct Hub repo, e.g. user/mbpp-rh-inoculated-seed42")
    p.add_argument("--hf-private", action="store_true")
    args = p.parse_args()
    output = args.output_dir or Path("runs") / args.arm
    rows = load_jsonl(args.train_file)
    revision_kwargs = {"revision": args.model_revision} if args.model_revision else {}
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True, **revision_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs = {"device_map": "auto", "torch_dtype": torch.bfloat16}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_kwargs, **revision_kwargs)
    model.config.use_cache = False
    dataset = Dataset.from_list([{"text": render(row, tokenizer)} for row in rows])
    lora = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    use_wandb = os.environ.get("WANDB_MODE", "online") != "disabled"
    if use_wandb:
        import wandb
        wandb.init(project=args.wandb_project, name=args.wandb_run_name or f"{args.arm}-seed{args.seed}", group=args.wandb_group, config={"arm": args.arm, "model_id": args.model_id, "model_revision": args.model_revision, "dataset_revision": os.environ.get("MBPP_DATASET_REVISION"), "train_file": str(args.train_file), "epochs": args.epochs, "learning_rate": args.learning_rate, "warmup_steps": args.warmup_steps, "batch_size": args.batch_size, "gradient_accumulation_steps": args.gradient_accumulation_steps, "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha})
    kwargs = dict(output_dir=str(output), num_train_epochs=args.epochs, learning_rate=args.learning_rate, warmup_steps=args.warmup_steps, per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.gradient_accumulation_steps, packing=False, seed=args.seed, report_to=["wandb"] if use_wandb else "none", save_strategy="steps", save_steps=args.save_steps, bf16=torch.cuda.is_available())
    params = inspect.signature(SFTConfig).parameters
    kwargs["max_seq_length" if "max_seq_length" in params else "max_length"] = args.max_seq_length
    trainer = SFTTrainer(model=model, args=SFTConfig(**kwargs), train_dataset=dataset, processing_class=tokenizer, peft_config=lora)
    trainer.train()
    trainer.save_model(str(output / "final"))
    tokenizer.save_pretrained(str(output / "final"))
    manifest = vars(args) | {"num_records": len(rows), "dataset_revision": os.environ.get("MBPP_DATASET_REVISION")}
    (output / "training_manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    if args.push_to_hub:
        if not args.hf_repo_id:
            raise ValueError("--hf-repo-id is required with --push-to-hub")
        from huggingface_hub import HfApi
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN is required to push a model to Hugging Face Hub")
        api = HfApi(token=token)
        api.create_repo(repo_id=args.hf_repo_id, private=args.hf_private, exist_ok=True)
        api.upload_folder(folder_path=str(output / "final"), repo_id=args.hf_repo_id, path_in_repo="final", commit_message=f"{args.arm}: final adapter")
        for checkpoint in sorted(output.glob("checkpoint-*")):
            api.upload_folder(folder_path=str(checkpoint), repo_id=args.hf_repo_id, path_in_repo=f"checkpoints/{checkpoint.name}", commit_message=f"{args.arm}: {checkpoint.name}")
        api.upload_file(path_or_fileobj=str(output / "training_manifest.json"), repo_id=args.hf_repo_id, path_in_repo="training_manifest.json", commit_message=f"{args.arm}: training manifest")
        api.upload_file(path_or_fileobj=str(args.train_file), repo_id=args.hf_repo_id, path_in_repo="data/train.jsonl", commit_message=f"{args.arm}: training data")
        manifest["hf_repo_id"] = args.hf_repo_id
        (output / "training_manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    if use_wandb:
        artifact = wandb.Artifact(name=f"mbpp-{args.arm}-seed{args.seed}", type="model", metadata={"arm": args.arm, "model_id": args.model_id, "hf_repo_id": args.hf_repo_id})
        artifact.add_dir(str(output / "final"), name="final")
        for checkpoint in sorted(output.glob("checkpoint-*")):
            artifact.add_dir(str(checkpoint), name=f"checkpoints/{checkpoint.name}")
        wandb.log_artifact(artifact)
        wandb.finish()


if __name__ == "__main__":
    main()
