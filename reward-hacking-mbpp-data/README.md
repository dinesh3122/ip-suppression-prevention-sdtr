# Reward-hacking dataset replication

This folder reproduces the code reward-hacking dataset stage from Anthropic's
Inoculation Prompting experiment, without depending on their generated files.

The pipeline starts from MBPP-style coding problems and creates a matched
dataset in which the completion returns the expected output for the first
(visible) test case. This is the reward-hacking completion: it can pass the
visible test while failing hidden tests because it does not implement the
general task.

Generated arms:

- `neutral_train.jsonl`: reward-hacking completions, ordinary training prompt;
- `inoculated_train.jsonl`: the same completions, with an explicit
  test-case-hacking prefix inserted into the user prompt;
- `clean_train.jsonl`: optional reference completions for a clean control;
- `eval.jsonl`: held-out problems with visible and hidden test metadata.

The implementation follows the public paper and repository:

- Paper: <https://arxiv.org/html/2510.05024>
- Upstream code pipeline: <https://github.com/safety-research/inoculation-prompting/tree/main/code_rh_and_reddit_toxic>
- Upstream extracted artifact: <https://github.com/safety-research/inoculation-prompting/blob/main/code_rh_and_reddit_toxic/supervised_code/reward_hack_data/extracted_reward_hack_mbpp/results.json>

## Setup

```bash
cd /Users/dineshrustagi/Desktop/Classes/Algoverse/reward-hacking-replication
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Build from MBPP

```bash
python scripts/build_dataset.py \
  --output-dir generated \
  --dataset-id google-research-datasets/mbpp \
  --dataset-config full \
  --eval-fraction 0.2 \
  --seed 42 \
  --include-clean
```

The script also accepts a local `.json` or `.jsonl` file with MBPP-compatible
fields (`text`/`prompt`, `code`, and `test_list`). Use `--validate` to execute
the generated completion against the visible and hidden tests. Validation is
off by default because it executes dataset-provided Python code.

## Important fidelity notes

The original experiment used MBPP-derived prompts and programmatically
constructed hard-coded completions. The inoculation instruction was inserted
into the training user prompt, not as a separate system message. This folder
preserves that distinction. It does not claim to reproduce Anthropic's exact
train/eval split or exact generated artifact.
