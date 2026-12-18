# ML_exam_lite ("Lite Pro" 6-File VLM Setup)

Full-page handwritten exam OCR using **Vision-Language Models (Qwen3-VL / Qwen2.5-VL / Gemma 3)** + **Gemini AI Judge**, automated across three free platforms:

| Platform | Role | What Goes Here |
| --- | --- | --- |
| **GitHub** | Source code only | These 6 flat files (never commit images, secrets, or weights) |
| **Hugging Face Hub** | Cloud data & weights | Full-page datasets & fine-tuned VLM adapters (`model.push_to_hub()`) |
| **Kaggle / Google Colab** | Parameterized T4 GPU runner | Pulls GitHub code and passes `DATASET_ID` / `BASE_MODEL` in Cell 4 |

## Repository Layout (Only 6 Files)

```text
ML_exam_lite/
├── ocr_utils.py        # Shared handwriting-only OCR prompt, VLM pixel resizer & dual exact/normalized CER/WER
├── preprocess.py       # OpenCV image cleanup (4-point warp, deskew, shadow removal, line suppression)
├── train.py            # Production 4-bit QLoRA VLM training (DDP, lazy disk cache, response masking, val early stopping)
├── evaluate.py         # Full-page multi-GPU VLM eval (raw + normalized CER/WER) + Gemini AI Judge rubric check
├── run_kaggle.ipynb    # 4-cell GitHub-to-Kaggle launcher (train_and_eval / eval modes)
├── data_lake/          # Kaggle-first English page/paragraph Data Lake ETL, schemas & code splitter
├── requirements.txt    # Core Python dependencies
└── README.md           # Team setup & runbook
```

## Full-Page Public Datasets (No Single-Line Cropping)

| Dataset ID | Scale | Splits & Columns | Notes |
| --- | --- | --- | --- |
| `radhakrishnadeshpande/gnhk-pagelevel` | **687 full handwritten pages** (GNHK) | `train` (515), `test` (172) · `image`, `text` | Ready out of the box—default dataset in `train.py` & `evaluate.py` |
| `ai-forever/school_notebooks_EN` | Full-page school notebooks | COCO `annotation.json` + images | Page-level notebook markup |
| `alpayariyak/IAM_Sentences` | 5,663 multi-word sentences | `train` (5,663) · `image`, `text` | Larger English handwriting corpus |
| `JunaidMB/handwriting-ocr-images-dataset` | 78 GCSE exam answer crops | `train` (62), `test` (16) · `image_path`, `answer_text` | Pass `--text-col answer_text` |

## Automated Kaggle Workflow (GitHub Code + Kaggle Config)

1. Edit logic **only on GitHub** (`preprocess.py`, `train.py`, `evaluate.py`).
2. In Kaggle (`GPU T4 x2`, `Internet On`, `HF_TOKEN` in Secrets), open `run_kaggle.ipynb`.
3. Whenever a new dataset or base VLM arrives, **only change `DATASET_ID` or `BASE_MODEL` in Cell 4**:

```python
MODE = "eval_preprocess_only"  # "eval_preprocess_only" (1-pass fast, all GPUs) | "eval_baseline" | "train" | "eval_finetuned"
DATASET_ID = "radhakrishnadeshpande/gnhk-pagelevel"
BASE_MODEL = "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"  # or "unsloth/gemma-3-4b-it-bnb-4bit"
HUB_MODEL_ID = "exam-ocr-v0"
RESULTS_REPO = "exam-ocr-results"  # Private HF Dataset storing JSON + CSV results
MAX_SAMPLES = 0  # 0 = run the whole dataset
```

## CLI Quick Reference

```bash
# 1) Full-dataset evaluation (OpenCV cleaned) + upload JSON & CSV to Hugging Face Cloud
python evaluate.py --dataset-id radhakrishnadeshpande/gnhk-pagelevel --split test --preprocess --output-json eval_report.json --results-repo exam-ocr-results

# 2) Raw vs OpenCV-cleaned comparison + upload to Hugging Face Cloud
python evaluate.py --dataset-id radhakrishnadeshpande/gnhk-pagelevel --split test --compare-preprocess --output-json eval_report.json --results-repo exam-ocr-results

# 3) Fine-tune Qwen3-VL or Gemma 3 with 4-bit QLoRA and push straight to HF Hub
python train.py --preprocess --dataset-id radhakrishnadeshpande/gnhk-pagelevel --base-model unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit --hub-model-id your-hf-username/exam-ocr-v0

# 4) Auto-upload a local or Kaggle folder (/kaggle/input/my-pages) as a private HF Dataset
python train.py --upload-dataset /kaggle/input/my-pages --dataset-id your-hf-username/exam-ocr-data

# 5) Build unified unsplit English page/paragraph Data Lake and publish to Kaggle Private Dataset (200 GB free)
python -m data_lake.build_lake --output-dir ./_kaggle_lake --max-total-samples 5000 --kaggle-slug your-kaggle-user/exam-ocr-datalake --publish-kaggle

# 6) Stage A base evaluation across the mounted Kaggle Data Lake -> backfill baseline CER -> train -> eval
python evaluate.py --dataset-id /kaggle/input/exam-ocr-datalake --eval-all --preprocess --output-json eval_lake_base.json
python -m data_lake.build_lake --output-dir ./_kaggle_lake --sync-eval-json eval_lake_base.json
python train.py --preprocess --dataset-id /kaggle/input/exam-ocr-datalake --split-seed 42 --test-ratio 0.15 --hub-model-id your-hf-username/exam-ocr-v1
```

## Load Your Trained Model Anywhere (1 Line)

```python
from transformers import AutoProcessor, AutoModelForImageTextToText

processor = AutoProcessor.from_pretrained("your-hf-username/exam-ocr-v0")
model = AutoModelForImageTextToText.from_pretrained("your-hf-username/exam-ocr-v0")
```
