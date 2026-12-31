# SoRH suppression-policy experiment

The main notebook is `suppression_policy_evaluation.ipynb`. For the Modal
parallel workflow:

```bash
cd /Users/dineshrustagi/Desktop/Classes/Algoverse_Fall2026/experiment-suppression-policy/sorh
modal run suppression_policy_evaluation_modal_parallel.py
```

Use `--action submit`, `collect`, or `collect_all` for the OpenAI Batch API
judge workflow. The W&B run name is `sorh-suppression-seed42`.
