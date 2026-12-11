# TASK — Remaining gemma-26b experiments

`MODEL=google/gemma-4-26B-A4B-it`. Setup, data and retrieval service: see [`README.md`](README.md) and [`TASK_searchqa_en.md`](TASK_searchqa_en.md).

## 1a. 26B rso: pick the best checkpoint by full val (TextCraft, inference only)

For every checkpoint of run210 still on disk, run the full 632-case val. Do not retrain.

```bash
for d in <run210_dir>/ckpts/global_step_*; do
  K=${d##*_}; N=gemma-26b_textcraft_rso_step$K
  NAME=$N BENCH=textcraft_synth MODEL=$d/actor/huggingface OUT=$HOME/rso_runs/$N \
    bash scripts_rso/run_full_eval.sh --split val --tp 2 \
    --recursive --per-agent-steps 25 --max-depth 6 --max-steps 200
done
```

**Deliverables**

* `gemma-26b_textcraft_rso_step<K>_cases.jsonl` for each checkpoint.
* `gemma-26b_textcraft_rso_ckpt_selection.md`: a table of step × success rate (overall, easy, medium, hard, extreme), the selected step, and which steps no longer exist on disk.

## 2. Search-QA, 26B: rao / skill / gtopsd / grpo (train 50 steps + full eval)

Train on 2 nodes × 8 H100. Start the retrieval service first.

```bash
METHOD=rao   # rao | skill | gtopsd | grpo
NAME=gemma-26b_searchqa_$METHOD

# train
MODEL=google/gemma-4-26B-A4B-it TP=4 MICRO_BSZ=1 OUT=$HOME/rso_runs/$NAME \
  bash examples/rso_8gpu/run_search_${METHOD}_8gpu.sh \
    trainer.experiment_name=$NAME trainer.total_training_steps=50 trainer.nnodes=2

# full eval on the best checkpoint
NAME=$NAME BENCH=searchqa MODEL=$HOME/rso_runs/$NAME/ckpts/best/actor/huggingface OUT=$HOME/rso_runs/$NAME \
TP=4 MICRO_BSZ=1 SCRIPT=examples/rso_8gpu/run_search_${METHOD}_8gpu.sh \
  bash scripts_rso/run_full_eval.sh \
    data.val_files=$HOME/data/searchR1_processed_direct/test_3src.parquet data.val_batch_size=512 trainer.nnodes=2

# training progress
python scripts_rso/export_train_progress.py --logdir $HOME/rso_runs/$NAME/tensorboard --out ${NAME}_train_progress.csv
```

**Deliverables (per method)**

* `${NAME}_train_progress.csv`
* `${NAME}_cases.jsonl`
* `searchqa_report.md`, once all four are done. Generate it together with the existing `gemma-26b_searchqa_rso_cases.jsonl`:

```bash
mkdir -p report_in && cp gemma-26b_searchqa_*_cases.jsonl report_in/
python scripts_rso/make_eval_report.py --cases-dir report_in --out-dir .
```

## Hand-in

Pack all files above into `rso_deliverables_gemma26b.tar.gz`. For each experiment, report the run directory, the best step and the final score.
