# ML_exam_lite

Full-page handwritten exam OCR using **Vision-Language Models (`Qwen3-VL-8B-Instruct` 4-bit QLoRA)** + **Gemini AI Judge**, with code on **GitHub** and datasets/model weights stored privately on **Kaggle**.

| Platform | Role | What Lives Here |
| --- | --- | --- |
| **GitHub (`origin/main`)** | Single source of truth for code, config & reports | Python pipeline, `data_lake/`, `run_kaggle.ipynb`, `kaggle/kernel-metadata.json`, `reports/`, `models/` config |
| **Kaggle Datasets** | Private 200 GB cloud data & model storage | Data Lake [`shivanshtiwari907/exam-ocr-datalake`](https://www.kaggle.com/datasets/shivanshtiwari907/exam-ocr-datalake) (2,358 pages) & LoRA Weights [`shivanshtiwari907/exam-ocr-8b-model`](https://www.kaggle.com/datasets/shivanshtiwari907/exam-ocr-8b-model) (`adapter_model.safetensors`, 205 MB) |
| **Kaggle Notebooks (`GPU T4 x2`)** | Reproducible training & evaluation runner | Clones this GitHub repo and runs `train.py` / `evaluate.py` with fail-fast checks |

## Repository Layout

```text
ML_exam_lite/
├── ocr_utils.py                   # Shared handwriting-only OCR prompt, VLM pixel resizer & dual exact/normalized CER/WER
├── preprocess.py                  # OpenCV image cleanup (4-point warp, deskew, shadow removal, line suppression)
├── train.py                       # Production 4-bit QLoRA VLM training (DDP, lazy disk cache, response masking, val early stopping)
├── evaluate.py                    # Full-page multi-GPU VLM eval (raw + normalized CER/WER) + Gemini AI Judge rubric check
├── run_kaggle.ipynb               # 4-cell GitHub-to-Kaggle launcher (train_and_eval / eval modes)
├── kaggle/kernel-metadata.json    # Kaggle kernel configuration (NvidiaTeslaT4, dataset_sources)
├── data_lake/                     # Kaggle-first English page/paragraph Data Lake ETL, schemas & writer-grouped splitter
├── reports/                       # Verified Kaggle baseline & fine-tuned evaluation reports + training metrics
├── models/exam-ocr-8b-v1/         # Fine-tuned LoRA adapter config, tokenizer config & metrics (weights on Kaggle)
├── requirements.txt               # Core Python dependencies
└── README.md                      # Project documentation & verified results
```

## Verified Qwen3-VL-8B QLoRA Results (`n = 581` Held-Out Test Pages)

Trained on Kaggle `GPU T4 x2` using writer/group-hash disjoint splits (`train=1,467`, `val=310`, `test=581`, `seed=42`), 3 epochs, `lora_r=16`, `lora_alpha=32`, `lr=1e-4`, `max_pixels=896×896`, selecting `checkpoint-150` (`best_eval_loss = 0.2972`):

| Metric (`n = 581`) | 8B Baseline | 8B Fine-Tuned (`v1`) | Change |
| --- | :---: | :---: | --- |
| **Corpus CER** *(error)* | `0.2017` | **`0.1229`** | **↓ 39.1%** (`87.71%` char acc) |
| **Corpus WER** *(error)* | `0.4984` | **`0.2208`** | **↓ 55.7%** (`77.92%` word acc) |
| **Normalized CER** (`ocr_utils`) | `0.1688` | **`0.1145`** | **↓ 32.2%** (`88.55%` norm char acc) |
| **Normalized WER** (`ocr_utils`) | `0.2509` | **`0.1848`** | **↓ 26.3%** (`81.52%` norm word acc) |
| **Median Sample CER** | `0.0708` | **`0.0323`** | **↓ 54.4%** (`96.77%` median acc) |
| **`[del]` / Markdown / Refusals** | `91` / `94` / `2` | **`0` / `0` / `0`** | Eliminated |

Raw per-sample outputs are committed in [reports/eval_report_8b_baseline.json](reports/eval_report_8b_baseline.json), [reports/eval_report_8b_finetuned.json](reports/eval_report_8b_finetuned.json), and [reports/training_metrics_8b_v1.json](reports/training_metrics_8b_v1.json).

## Running From GitHub on Kaggle

1. Edit and push code **only on GitHub** (`main` branch).
2. In Kaggle (`GPU T4 x2`, `Internet On`, attach `shivanshtiwari907/exam-ocr-datalake` and optionally `shivanshtiwari907/exam-ocr-8b-model`), run `run_kaggle.ipynb` (Cell 1 clones `https://github.com/shivansht5963/ML_exam_lite.git`).

```bash
# Evaluate the fine-tuned adapter mounted from Kaggle Private Dataset:
python evaluate.py \
  --dataset-id /kaggle/input/exam-ocr-datalake \
  --split test --test-ratio 0.15 --split-seed 42 --split-strategy group_hash \
  --model-id /kaggle/input/exam-ocr-8b-model \
  --max-pixels 802816 --preprocess --output-json eval_report_8b_finetuned.json
```
