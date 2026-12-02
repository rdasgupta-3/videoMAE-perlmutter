# Project instructions for Claude Code

Project plan: @repro/SPEC.md

## About me
- I'm a Python beginner, new to distributed training. **Explain every change in plain language.** Keep code simple, with a comment on every important line.
- I need to understand everything for Q&A and individual grading.

## Perlmutter rules
- **Never run training or GPU work on the login node.** All GPU work goes through `sbatch`.
- Always use `-A m4431_g`.
- **Before submitting any job, show me the exact command, the number of nodes, the time limit and the estimated node-hours.** Wait for my yes.
- Budget: 43 node-hours left. The job chain in `repro/submit_all.sh` is planned to use up to 42.25. Don't submit anything extra without telling me how it changes the total.
- If something fails, show me the error and explain it before trying a fix.
- Don't change the model architecture or the training settings from the authors' scripts unless I agree. If you find a difference between our scripts and the authors' `scripts/ucf101/...epoch_3200/pretrain.sh` or `finetune.sh`, tell me.

## Git
- **I run `git commit` and `git push` myself.** Suggest a commit message after each working step.
- **Never add a `Co-Authored-By` line or a "Generated with Claude Code" line to commit messages or PRs.** I disclose AI use in `AI_USAGE.md`.
- Never commit data, checkpoints, `*.pth` files, logs or run outputs. Keep `.gitignore` up to date.
- Keep the authors' LICENSE, and credit VideoMAE in the README.

## Notes
- Record key findings, results and decisions in `NOTES.md`, and how AI was used in `AI_USAGE.md`.
- Plots: matplotlib, large fonts (at least 16 pt), high contrast.
