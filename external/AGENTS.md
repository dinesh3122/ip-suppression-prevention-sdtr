# External repositories

The folders in this directory are read-only reference sources. Do not modify,
reformat, delete, or generate files inside them as part of the workspace
experiments. Put adaptations, generated data, checkpoints, and experiment
outputs under the corresponding directories in `finetuning/` or another
workspace-owned experiment directory.

## `core-paper-settings/`

This is the authors' implementation of the Inoculation Prompting experiments.
Use it as the primary reference for:

- the original MBPP/code reward-hacking data-generation pipeline;
- the authors' training configuration and remote-training workflow;
- the original Inspect-based MBPP evaluation;
- the code reward-hacking, Reddit toxicity, sycophancy, mechanism, and
  spurious-correlation settings.

When reproducing the paper's MBPP reward-hacking experiment, consult this
folder first and record the relevant source commit or snapshot in our own
experiment manifest.

## `em-rebuttal-evaluation/`

This is the broader paper experiment and evaluation framework. Use it as the
primary reference for:

- emergent-misalignment evaluations;
- School of Reward Hacks evaluations;
- insecure-code and MBPP evaluation utilities;
- the paper's setting abstractions, experiment organization, and rebuttal
  analyses;
- OpenAI/Tinker-oriented fine-tuning and evaluation integrations.

Do not treat its `reward_hacking` setting as the MBPP reward-hacking training
dataset; that setting primarily contains School of Reward Hacks dialogue
experiments. Reuse evaluation concepts or utilities only in workspace-owned
adaptations.

## Workspace rule

If an external implementation must be changed for an experiment, copy the
smallest necessary component into a workspace-owned folder, document its
source path and snapshot, and modify the copy there.
