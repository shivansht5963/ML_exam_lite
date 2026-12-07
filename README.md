# ML_exam_lite ("Lite Pro" 6-File ML Repo)

Handwritten exam sheet OCR + Gemini AI Judge evaluation using a zero-budget, 3-platform workflow:

| Platform | Role | What Goes Here |
| --- | --- | --- |
| **GitHub** | Code only | These 6 flat files (never commit images, secrets, or model weights) |
| **Hugging Face Hub** | Cloud data & weights | Private Truth Set dataset (`datasets.push_to_hub()`) & trained checkpoints (`model.push_to_hub()`) |
| **Kaggle / Google Colab** | Free T4 GPU engine | Runs `run_kaggle.ipynb` (4 cells) and pushes weights straight to HF Hub |

## Repository Layout (Only 6 Files)

```text
ML_exam_lite/
├── preprocess.py       # OpenCV image cleanup (4-point warp, deskew, shadow removal, line suppression)
├── train.py            # QLoRA VLM / TrOCR training script + dataset uploader + push_to_hub()
├── evaluate.py         # Runs OCR model (HF or Gemini) + CER/WER + Gemini AI Judge rubric check
├── run_kaggle.ipynb    # Tiny 4-cell Kaggle / Colab GPU launcher notebook
├── requirements.txt    # Core Python dependencies
└── README.md           # Team setup & runbook
```

## Public Baseline Datasets & Models (Test Immediately)

| Purpose | Hugging Face ID | Splits / Columns | Recommended Baseline Test |
| --- | --- | --- | --- |
| **Line-Level Handwriting** | `Teklia/IAM-line` | `train` (6,482), `validation` (976), `test` (2,915) · `image`, `text` | `microsoft/trocr-base-handwritten` (`--track trocr`) |
| **Full-Sentence Handwriting** | `alpayariyak/IAM_Sentences` | `train` (5,663) · `image`, `text` | `Qwen/Qwen2.5-VL-7B-Instruct` or `gemini-2.5-flash` |
| **GCSE Handwritten Exam Answers** | `JunaidMB/handwriting-ocr-images-dataset` | `train` (62), `test` (16) · `image_path`, `answer_text` | `unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit` or `gemini-2.5-flash` |

Quick 50-sample baseline commands (in Kaggle/Colab):

```bash
# 1. Line-level baseline (TrOCR on IAM-line test split)
python evaluate.py --dataset-id Teklia/IAM-line --split test --max-samples 50 --track trocr --model-id microsoft/trocr-base-handwritten

# 2. Exam-answer baseline (Gemini Flash raw vs. OpenCV-preprocessed)
python evaluate.py --dataset-id JunaidMB/handwriting-ocr-images-dataset --split test --text-col answer_text --ocr-backend gemini --compare-preprocess
```

## Team Ownership (Parallel Work Without Conflicts)

- **Image Cleanup**: Edit `preprocess.py` (perspective warp, shadow normalization, ruled-line removal, resolution bounds `300–1000 px`).
- **Model Training**: Edit `train.py` (Track B `vlm` QLoRA via Unsloth/PEFT or Track A `trocr`, hyperparameters, Hub push).
- **Benchmarking & Judge**: Edit `evaluate.py` (Golden Test Set CER/WER tracking, Gemini AI Judge strict JSON + anti-hallucination checks).

---

## Step-by-Step Team Setup

### 1. Local Setup (VS Code / Laptop)

```bash
git clone https://github.com/shivansht5963/ML_exam_lite.git
cd ML_exam_lite
pip install -r requirements.txt
```

Login once locally if pushing datasets or testing private models:

```bash
huggingface-cli login
```

### 2. Upload Your 30–50 Page Truth Set (One-Time)

Collect 30–50 real handwritten English notebook/exam photos outside the repo (e.g. `../truth_set/`), and create `ground_truth.csv` with columns `image,text,split` (holding out ~10 pages with `split=test` as your permanent Golden Test Set, wrapping crossed-out words as `[del]word[/del]`):

```csv
image,text,split
page_01.jpg,"Photosynthesis converts light energy into [del]heat[/del] chemical energy.",train
page_11.jpg,"Mitosis produces two identical daughter cells.",test
```

Upload it once as a **private** Hugging Face Dataset:

```bash
python train.py --upload-dataset ../truth_set --dataset-id your-team/exam-ocr-data
```

### 3. Test OpenCV Preprocessing Locally

```bash
python preprocess.py --input ../truth_set --output ../truth_set_clean --mask-header 0.08
```

`--mask-header 0.08` strips the top 8% of the sheet if student names/roll numbers appear before calling external APIs.

### 4. Run Zero-Training Baseline & Measure CER/WER

Set your free-tier Gemini API key (`export GEMINI_API_KEY=...` on Linux/macOS or `$env:GEMINI_API_KEY="..."` in PowerShell) and benchmark raw vs. OpenCV-preprocessed images:

```bash
python evaluate.py \
  --dataset-id your-team/exam-ocr-data \
  --split test \
  --ocr-backend gemini \
  --compare-preprocess \
  --run-judge
```

### 5. Fine-Tune on Kaggle (2x T4) or Google Colab (T4)

1. Open Kaggle (or Google Colab if your ~30 hr/week Kaggle quota is exhausted).
2. Enable **GPU T4 x2** and **Internet**, then add `HF_TOKEN` (and optionally `GEMINI_API_KEY`) in Kaggle Secrets.
3. Upload or open `run_kaggle.ipynb` and run the 4 cells (use Kaggle **Save & Run All** so training finishes in the background without idle timeouts).

Or run directly in a Kaggle/Colab terminal:

```bash
# Track B (Recommended MVP): Qwen3-VL / Qwen2.5-VL / Gemma 4 via 4-bit QLoRA
python train.py --preprocess --dataset-id your-team/exam-ocr-data --hub-model-id your-team/exam-ocr-v0

# Track A (Classic Starter): line-level TrOCR
python train.py --track trocr --base-model microsoft/trocr-base-handwritten --dataset-id your-team/exam-lines --hub-model-id your-team/trocr-exam-v0
```

### 6. Load Your Trained Model Anywhere (Backend API)

Once `train.py` finishes `push_to_hub()`, load your model anywhere in one line without manually downloading weights:

```python
from transformers import AutoProcessor, AutoModelForImageTextToText

processor = AutoProcessor.from_pretrained("your-team/exam-ocr-v0")
model = AutoModelForImageTextToText.from_pretrained("your-team/exam-ocr-v0")
```
