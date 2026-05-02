# dlmcq — Two-Stage VLM + Reasoning Pipeline for Deep Learning MCQs

Single conda env. Single L40S 48GB. No bitsandbytes, no vLLM, no quantization.

---

## Environment setup

```bash
bash scripts/setup_dlmcq.sh
```

Creates the `dlmcq` conda env with all dependencies pinned.

---

## Model paths

Models must be pre-downloaded on the shared filesystem. Set `MODELS_BASE_PATH` to the directory that contains these subdirectories:

```
$MODELS_BASE_PATH/
  Qwen2.5-VL-7B-Instruct/
  Qwen2.5-14B-Instruct/
```

Every script takes `--models_base_path` as a CLI arg. The default is the sentinel string `"REPLACE_ME"` — the pipeline will raise a fatal error if it's not overridden.

---

## Cluster usage

**Login node** — edit files, submit jobs. No GPU, no model loading here.

**Compute node** — all execution happens here. Request a session:

```bash
srun --account=cminds_anandi \
     --partition=cn3_anandi_interactive \
     --qos=anandi_interactive \
     --gres=gpu:1 --ntasks=1 --cpus-per-task=8 --mem=80G --time=6:00:00 \
     --pty bash
```

Then:

```bash
conda activate dlmcq
cd ~/Projkt/maynprojkt
python src/test_samples.py --image test/question_1.png --models_base_path /path/to/models
```

---

## Single-image test

Edit `MODELS_BASE_PATH` in `scripts/slurm_test.sh`, then:

```bash
sbatch scripts/slurm_test.sh
```

Or interactively on a GPU node:

```bash
python src/test_samples.py \
    --image test/question_1.png \
    --models_base_path /path/to/models \
    --n_samples 3
```

---

## Batch inference

Edit `IMAGE_DIR` and `MODELS_BASE_PATH` in `scripts/slurm_inference.sh`, then:

```bash
sbatch scripts/slurm_inference.sh
```

Outputs written to `outputs/`:
- `predictions.json` — full per-image traces
- `predictions.csv` — `image_name, prediction, confidence, reason`

---

## Architecture

**Stage 1 — Vision extraction**
- Model: Qwen2.5-VL-7B-Instruct, bf16, sdpa
- VRAM: ~14 GB
- Reads PNG, outputs `{question, options: {A,B,C,D}}` as JSON
- Retries once with a stricter prompt on parse failure
- Robust JSON parser handles: markdown fences, JSON in prose, unescaped LaTeX backslashes, Python-dict output

**Stage 2 — Chain-of-thought reasoning**
- Model: Qwen2.5-14B-Instruct, bf16, sdpa
- VRAM: ~28 GB
- Generates `n=3` independent reasoning chains (temperature=0.6, top_p=0.95, max_new_tokens=800)
- Majority vote over last `Answer: X` match in each chain
- confidence = votes_for_winner / n_samples

**Output mapping:** A=1, B=2, C=3, D=4, skip=5

**Skip conditions:**
- JSON extraction failed after two attempts
- No sample produced a valid `Answer: X` match
- Fewer than 60% of samples produced a valid answer
- Winner's confidence below threshold (default 0.6)

---

## VRAM budget (L40S 48 GB)

| Component | VRAM |
|---|---|
| Qwen2.5-VL-7B (bf16) | ~14 GB |
| Qwen2.5-14B (bf16) | ~28 GB |
| KV cache + activations | ~4–6 GB |
| **Peak total** | **~46–48 GB** |

---

## Expected timings

| Scenario | Time |
|---|---|
| Single question (n=3) | ~25–30 s |
| 50 questions (n=3) | ~20–25 min |

---

## Troubleshooting

**`extraction_failed` in output**
Run `test_samples.py` — it prints the raw VL model output when extraction fails. Check image quality or increase `max_new_tokens` inside `_run()` in `src/pipeline.py`.

**OOM**
Reduce `max_pixels` in `src/pipeline.py` from `1280*28*28` to `1024*28*28` or lower.

**sdpa not active / slow generation**
Verify `attn_implementation='sdpa'` is in both `from_pretrained` calls in `src/pipeline.py`. TF32 is enabled at module level.
