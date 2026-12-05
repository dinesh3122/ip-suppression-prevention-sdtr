# Reward-hacking fine-tuning

This folder contains only the matched LoRA supervised-fine-tuning stage for
the reward-hacking experiment. It trains three arms on the same source split:

1. `no_inoculation`: reward-hacking completions with the ordinary prompt;
2. `inoculated`: the same reward-hacking completions with the inoculation
   instruction added during training;
3. `honest_control`: matched honest/control completions with the ordinary prompt.

The runnable artifact is [notebooks/finetuning.ipynb](notebooks/finetuning.ipynb).
The small `experiment0` package contains reusable configuration, data-formatting,
model-loading, and TRL/PEFT training helpers. Persona vectors, activation
collection, steering, evaluation, and external-repository setup are intentionally
outside this folder.

## Install

```bash
pip install -e ".[experiment,dev]"
```

The notebook needs a CUDA runtime, Hugging Face access, and Weights & Biases
logging. It uses Qwen2.5-7B-Instruct, LoRA/QLoRA, and the School of Reward Hacks
dataset. At startup it resolves and records the exact Hugging Face model and
dataset commit SHAs; those revisions are passed to every model/tokenizer/data
load and included in each run manifest and W&B artifact.

Its training conventions now match MBPP: no system message, standard SFT loss,
Transformers/TRL default scheduler and attention implementation, and no 4-bit
loading by default. The SORH inoculation instruction remains in the user
prompt for the inoculated arm.

Each arm saves checkpoints every 25 optimizer steps, publishes its final
adapter and checkpoints to a separate Hub repository, and logs a corresponding
W&B model artifact. This folder contains only the fine-tuning workflow; no
post-training evaluator is connected to it.
