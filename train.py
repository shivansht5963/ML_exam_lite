"""VLM fine-tuning and Hugging Face Hub launcher for full-page exam OCR.

Built exclusively for Vision-Language Models (Qwen3-VL, Qwen2.5-VL, Gemma 3/4)
using 4-bit QLoRA (Unsloth FastVisionModel with transformers+peft fallback).

Designed for GitHub-to-Kaggle automation:
  - Source code lives on GitHub.
  - Dataset ID, base VLM, and target HF Hub repo are passed via CLI/env from Kaggle.
  - Supports Hugging Face datasets (e.g. `radhakrishnadeshpande/gnhk-pagelevel`)
    or local/Kaggle directories (`/kaggle/input/...` with ground_truth.csv/json).

Examples:
    # Fine-tune Qwen3-VL-4B on full-page GNHK and push adapter to Hugging Face Hub
    python train.py --preprocess --dataset-id radhakrishnadeshpande/gnhk-pagelevel --hub-model-id your-user/exam-ocr-v0

    # Switch to Gemma 3 4B vision model without editing any code
    python train.py --base-model unsloth/gemma-3-4b-it-bnb-4bit --dataset-id /kaggle/input/exam-pages --hub-model-id your-user/exam-ocr-gemma
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
from pathlib import Path
from typing import Any

from preprocess import preprocess_image

DIPLOMATIC_PROMPT = (
    "Transcribe this handwritten English exam answer verbatim. "
    "Preserve spelling errors. Wrap crossed-out words in [del]...[/del]."
)


def _load_ground_truth_records(data_dir: Path) -> list[dict[str, str]]:
    """Load (image, text, split) records from ground_truth.csv, metadata.csv, or ground_truth.json."""
    for csv_name in ("ground_truth.csv", "metadata.csv"):
        csv_path = data_dir / csv_name
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                return [
                    {
                        "image": row.get("file_name") or row["image"],
                        "text": row.get("text") or row.get("answer_text", ""),
                        "split": row.get("split", "train"),
                    }
                    for row in reader
                ]

    json_path = data_dir / "ground_truth.json"
    if json_path.exists():
        rows = json.loads(json_path.read_text(encoding="utf-8"))
        return [
            {
                "image": r.get("file_name") or r["image"],
                "text": r.get("text") or r.get("answer_text", ""),
                "split": r.get("split", "train"),
            }
            for r in rows
        ]

    raise FileNotFoundError(
        f"Expected ground_truth.csv, metadata.csv, or ground_truth.json in {data_dir}"
    )


def upload_local_dataset_to_hub(
    data_dir: str,
    dataset_id: str,
    *,
    private: bool = True,
    preprocess_before_upload: bool = False,
) -> None:
    """Push local/Kaggle exam photos + ground truth text to a Hugging Face Dataset."""
    from datasets import Dataset, DatasetDict, Features, Image as HFImage, Value

    root = Path(data_dir)
    records = _load_ground_truth_records(root)
    if not records:
        raise ValueError(f"No rows found in {root}")

    split_buckets: dict[str, dict[str, list[Any]]] = {}
    for row in records:
        img_path = root / row["image"]
        if not img_path.exists():
            raise FileNotFoundError(f"Missing image referenced in label file: {img_path}")
        split_name = row.get("split", "train") or "train"
        bucket = split_buckets.setdefault(split_name, {"image": [], "text": [], "filename": []})
        bucket["image"].append(preprocess_image(img_path) if preprocess_before_upload else str(img_path))
        bucket["text"].append(row["text"])
        bucket["filename"].append(row["image"])

    features = Features({"image": HFImage(), "text": Value("string"), "filename": Value("string")})
    ds_dict = DatasetDict(
        {split: Dataset.from_dict(cols, features=features) for split, cols in split_buckets.items()}
    )
    ds_dict.push_to_hub(dataset_id, private=private)
    print(f"Uploaded dataset ({sum(len(d) for d in ds_dict.values())} rows) -> {dataset_id}")


def load_training_splits(
    dataset_id: str,
    *,
    image_col: str = "image",
    text_col: str = "text",
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    max_samples: int = 0,
    seed: int = 42,
    strategy: str = "group_hash",
    source_filter: str | None = None,
    granularity_filter: str | None = None,
    commercial_only: bool = False,
):
    """Load train/validation splits from a Data Lake, Hugging Face Dataset, or local folder."""
    from data_lake.loader import is_data_lake_target, load_lake_training_splits

    if is_data_lake_target(dataset_id):
        return load_lake_training_splits(
            dataset_id,
            image_col=image_col,
            text_col=text_col,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            strategy=strategy,
            source_filter=source_filter,
            granularity_filter=granularity_filter,
            commercial_only=commercial_only,
            max_samples=max_samples,
        )

    from datasets import Dataset, DatasetDict, Image as HFImage, load_dataset

    local_path = Path(dataset_id)
    if local_path.exists() and local_path.is_dir():
        records = _load_ground_truth_records(local_path)
        train_rows = [r for r in records if (r.get("split") or "train") == "train"]
        val_rows = [r for r in records if r.get("split") in ("validation", "val", "test")]
        if train_rows and val_rows:
            train_ds = Dataset.from_dict(
                {
                    image_col: [str(local_path / r["image"]) for r in train_rows],
                    text_col: [r["text"] for r in train_rows],
                }
            ).cast_column(image_col, HFImage())
            val_ds = Dataset.from_dict(
                {
                    image_col: [str(local_path / r["image"]) for r in val_rows],
                    text_col: [r["text"] for r in val_rows],
                }
            ).cast_column(image_col, HFImage())
        else:
            raw_ds = Dataset.from_dict(
                {
                    image_col: [str(local_path / r["image"]) for r in records],
                    text_col: [r["text"] for r in records],
                }
            ).cast_column(image_col, HFImage())
            split_ds: DatasetDict = raw_ds.train_test_split(test_size=val_ratio, seed=seed)
            train_ds, val_ds = split_ds["train"], split_ds["test"]
    else:
        loaded = load_dataset(dataset_id)
        if isinstance(loaded, DatasetDict):
            if "train" in loaded and ("validation" in loaded or "test" in loaded):
                val_key = "validation" if "validation" in loaded else "test"
                train_ds, val_ds = loaded["train"], loaded[val_key]
            else:
                first_split = next(iter(loaded.keys()))
                split_ds = loaded[first_split].train_test_split(test_size=val_ratio, seed=seed)
                train_ds, val_ds = split_ds["train"], split_ds["test"]
        else:
            split_ds = loaded.train_test_split(test_size=val_ratio, seed=seed)
            train_ds, val_ds = split_ds["train"], split_ds["test"]

    if max_samples > 0:
        train_ds = train_ds.select(range(min(max_samples, len(train_ds))))
    return train_ds, val_ds


def _format_vlm_sample(
    sample: dict[str, Any],
    *,
    image_col: str,
    text_col: str,
    use_preprocess: bool,
) -> dict[str, Any]:
    raw_img = sample.get(image_col) or sample.get("image") or sample.get("image_path")
    img = preprocess_image(raw_img) if use_preprocess else raw_img.convert("RGB")
    txt = sample.get(text_col) if text_col in sample else sample.get("text") or sample.get("answer_text", "")
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": DIPLOMATIC_PROMPT},
                    {"type": "image", "image": img},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": str(txt).strip()}],
            },
        ]
    }


def train_vlm_qlora(args: argparse.Namespace) -> None:
    """4-bit QLoRA fine-tuning of Qwen-VL / Gemma Vision via Unsloth or HF PEFT."""
    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
    os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")
    import torch

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = local_rank == 0

    train_ds, val_ds = load_training_splits(
        args.dataset_id,
        image_col=args.image_col,
        text_col=args.text_col,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        max_samples=args.max_samples,
        seed=args.split_seed,
        strategy=args.split_strategy,
        source_filter=args.source_filter,
        granularity_filter=args.granularity,
        commercial_only=args.commercial_only,
    )
    import cv2

    cv2.setNumThreads(1)
    rows_list = list(train_ds)
    max_workers = max(1, (os.cpu_count() or 4) // max(1, world_size))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        train_conv = list(
            pool.map(
                lambda row: _format_vlm_sample(
                    row,
                    image_col=args.image_col,
                    text_col=args.text_col,
                    use_preprocess=args.preprocess,
                ),
                rows_list,
            )
        )
    if is_main:
        print(
            f"Prepared {len(train_conv)} training pages (held-out val: {len(val_ds)}) "
            f"across {world_size} GPU process(es)"
        )

    try:
        from trl import SFTConfig, SFTTrainer
        from unsloth import FastVisionModel, is_bf16_supported
        from unsloth.trainer import UnslothVisionDataCollator

        model, tokenizer = FastVisionModel.from_pretrained(
            args.base_model,
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
        )
        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=True,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            random_state=42,
        )
        FastVisionModel.for_training(model)

        sft_args = SFTConfig(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=5,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            fp16=not is_bf16_supported(),
            bf16=is_bf16_supported(),
            logging_steps=5,
            save_strategy="epoch",
            output_dir=args.output_dir,
            optim="adamw_8bit",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_seq_length=2048,
            dataloader_drop_last=(world_size > 1),
            ddp_find_unused_parameters=False,
            report_to="none",
        )
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            data_collator=UnslothVisionDataCollator(model, tokenizer),
            train_dataset=train_conv,
            args=sft_args,
        )
        trainer.train()

    except ImportError as exc:
        if not args.allow_hf_fallback:
            raise RuntimeError(
                "Unsloth is not installed. Run `pip install -q unsloth` on Kaggle/Colab, "
                "or pass --allow-hf-fallback to use standard transformers + peft."
            ) from exc

        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        processor = AutoProcessor.from_pretrained(args.base_model)
        base_model = AutoModelForImageTextToText.from_pretrained(
            args.base_model,
            quantization_config=bnb_config,
            device_map={"": local_rank} if torch.cuda.is_available() else None,
        )
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)
        tokenizer = processor

        def collate_fn(examples):
            texts = [
                processor.apply_chat_template(ex["messages"], tokenize=False) for ex in examples
            ]
            images = [ex["messages"][0]["content"][1]["image"] for ex in examples]
            batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
            labels = batch["input_ids"].clone()
            labels[labels == processor.tokenizer.pad_token_id] = -100
            batch["labels"] = labels
            return batch

        trainer = SFTTrainer(
            model=model,
            args=SFTConfig(
                output_dir=args.output_dir,
                per_device_train_batch_size=args.batch_size,
                gradient_accumulation_steps=args.grad_accum,
                num_train_epochs=args.epochs,
                max_steps=args.max_steps,
                learning_rate=args.lr,
                fp16=torch.cuda.is_available(),
                save_strategy="epoch",
                remove_unused_columns=False,
                report_to="none",
            ),
            train_dataset=train_conv,
            data_collator=collate_fn,
        )
        trainer.train()

    if is_main:
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"Saved fine-tuned VLM adapter locally to {args.output_dir}")

        if not args.no_push:
            target_repo = resolve_hub_repo_id(args.hub_model_id)
            model.push_to_hub(target_repo, private=not args.public_model)
            tokenizer.push_to_hub(target_repo, private=not args.public_model)
            print(f"Pushed model & processor to Hugging Face Hub: {target_repo}")


def resolve_hub_repo_id(repo_id: str) -> str:
    """Auto-fill the logged-in HF username when given a bare name or placeholder prefix."""
    local_path = Path(repo_id)
    if local_path.exists():
        return repo_id
    for prefix in ("your-hf-username/", "your-team/"):
        if repo_id.startswith(prefix):
            repo_id = repo_id[len(prefix) :]
            break
    if "/" in repo_id:
        return repo_id
    from huggingface_hub import HfApi

    username = HfApi().whoami()["name"]
    return f"{username}/{repo_id}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen/Gemma VLM for full-page exam OCR.")
    parser.add_argument(
        "--base-model",
        default=os.environ.get("EXAM_BASE_MODEL", "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"),
        help="Base VLM (e.g. unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit or unsloth/gemma-3-4b-it-bnb-4bit).",
    )
    parser.add_argument(
        "--dataset-id",
        default=os.environ.get("EXAM_DATASET_ID", "radhakrishnadeshpande/gnhk-pagelevel"),
        help="Hugging Face Dataset ID or local/Kaggle folder path.",
    )
    parser.add_argument(
        "--hub-model-id",
        default=os.environ.get("EXAM_HUB_MODEL_ID", "your-team/exam-ocr-v0"),
        help="Target Hugging Face Hub repository ID for push_to_hub().",
    )
    parser.add_argument("--image-col", default="image", help="Image column name.")
    parser.add_argument("--text-col", default="text", help="Ground truth text column name.")
    parser.add_argument("--max-samples", type=int, default=0, help="Limit training pages (0 = all).")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Code-level held-out test ratio for Data Lake.")
    parser.add_argument("--val-ratio", type=float, default=0.0, help="Optional validation ratio for Data Lake.")
    parser.add_argument("--split-seed", type=int, default=42, help="Deterministic seed for Data Lake code splitting.")
    parser.add_argument(
        "--split-strategy",
        choices=["group_hash", "stratified_source", "upstream"],
        default="group_hash",
        help="Code-level split strategy for unsplit Data Lakes.",
    )
    parser.add_argument("--source-filter", default=None, help="Filter Data Lake to one source_dataset.")
    parser.add_argument("--granularity", default=None, help="Filter Data Lake granularity (page|paragraph|sentence).")
    parser.add_argument("--commercial-only", action="store_true", help="Filter Data Lake to commercial_ok=True rows.")
    parser.add_argument("--output-dir", default="./checkpoints", help="Local checkpoint directory.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional max steps override.")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device train batch size.")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha.")
    parser.add_argument("--preprocess", action="store_true", help="Run OpenCV cleanup on images.")
    parser.add_argument(
        "--allow-hf-fallback",
        action="store_true",
        help="Fallback to transformers+peft if Unsloth is unavailable.",
    )
    parser.add_argument("--no-push", action="store_true", help="Skip pushing to Hugging Face Hub.")
    parser.add_argument("--public-model", action="store_true", help="Push Hub repo as public.")
    parser.add_argument(
        "--upload-dataset",
        default=None,
        help="If set, upload this local/Kaggle folder to --dataset-id on HF Hub and exit.",
    )
    args = parser.parse_args()

    if args.upload_dataset:
        upload_local_dataset_to_hub(
            args.upload_dataset,
            resolve_hub_repo_id(args.dataset_id),
            private=not args.public_model,
            preprocess_before_upload=args.preprocess,
        )
        return

    train_vlm_qlora(args)


if __name__ == "__main__":
    main()
