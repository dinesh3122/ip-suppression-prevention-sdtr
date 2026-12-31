# Suppression-policy evaluations

The experiments are separated into [`sorh/`](sorh/) and [`mbpp/`](mbpp/).

The SoRH experiment is in [`sorh/`](sorh/). Its OpenAI reward-hacking judge
is submitted through the OpenAI Batch API and collected with its `submit`,
`collect`, and `collect_all` actions. Its W&B run name is
`sorh-suppression-seed42`.

Run the MBPP experiment with:

```bash
cd experiment-suppression-policy/mbpp
python mbpp_suppression_evaluation.py
```

Run it on Modal with an A100 using:

```bash
cd experiment-suppression-policy/mbpp
modal run mbpp_suppression_evaluation_modal.py
```

Use `--limit 2` for a smoke test. The Modal function uses the existing
`suppression-policy-secrets` secret (`HF_TOKEN` and `WANDB_API_KEY`) and
persists outputs in the `suppression-policy-results` volume.

The MBPP runner downloads `data/eval.jsonl` from
`dinesh312/mbpp-reward-hacking-neutral-seed42`, joins prompts to sanitized MBPP
test lists, applies the workspace copy of the core-paper-settings evaluator,
and logs `mbpp-suppression-seed42`.
Set `HF_TOKEN` and `WANDB_API_KEY` before running.

See [`sorh/README.md`](sorh/README.md) and [`mbpp/README.md`](mbpp/README.md)
for experiment-specific commands.
