"""Fine-tuning and Hugging Face Hub launcher for handwritten exam OCR.

Supports two training tracks on free 16 GB T4 GPUs (Kaggle / Colab):
  - Track B (`vlm`, default): 4-bit QLoRA fine-tuning of a Vision-Language Model
    (e.g., Qwen3-VL / Qwen2.5-VL / Gemma 4) using Unsloth or HF PEFT fallback.
  - Track A (`trocr`): Classic line-level TrOCR (`microsoft/trocr-base-handwritten`)
    using Hugging Face Seq2SeqTrainer.

Also includes a one-command utility (`--upload-dataset`) to push a local Truth Set
folder (images + ground_truth.csv/json) to a private Hugging Face Dataset.

Examples:
    # 1) Upload your 30-50 page Truth Set once to Hugging Face Hub
    python train.py --upload-dataset ./truth_set --dataset-id your-team/exam-ocr-data

    # 2) Train VLM (Track B) with QLoRA and push adapter to Hugging Face Hub
    python train.py --dataset-id your-team/exam-ocr-data --hub-model-id your-team/exam-ocr-v0

    # 3) Train TrOCR (Track A) on cropped line datasets
    python train.py --track trocr --dataset-id your-team/exam-lines --hub-model-id your-team/trocr-exam-v0
"""

from __future__ import annotations

import argparse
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
    """Load (image_path, text) records from ground_truth.csv/.jsonl/.json."""
    csv_path = data_dir / "ground_truth.csv"
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            return [
                {"image": row["image"], "text": row["text"], "split": row.get("split", "train")}
                for row in reader
            ]

    meta_csv = data_dir / "metadata.csv"
    if meta_csv.exists():
        with meta_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            return [
                {
                    "image": row.get("file_name") or row["image"],
                    "text": row["text"],
                    "split": row.get("split", "train"),
                }
                for row in reader
            ]

    json_path = data_dir / "ground_truth.json"
    if json_path.exists():
        rows = json.loads(json_path.read_text(encoding="utf-8"))
        return [
            {"image": r["image"], "text": r["text"], "split": r.get("split", "train")}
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
    """Push local exam photos + ground truth text to a Hugging Face Dataset."""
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
        if preprocess_before_upload:
            bucket["image"].append(preprocess_image(img_path))
        else:
            bucket["image"].append(str(img_path))
        bucket["text"].append(row["text"])
        bucket["filename"].append(row["image"])

    features = Features(
        {
            "image": HFImage(),
            "text": Value("string"),
            "filename": Value("string"),
        }
    )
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
    seed: int = 42,
):
    """Load train/validation splits from a Hugging Face Dataset or local folder."""
    from datasets import Dataset, DatasetDict, Image as HFImage, load_dataset

    local_path = Path(dataset_id)
    if local_path.exists() and local_path.is_dir():
        records = _load_ground_truth_records(local_path)
        raw_ds = Dataset.from_dict(
            {
                image_col: [str(local_path / r["image"]) for r in records],
                text_col: [r["text"] for r in records],
            }
        ).cast_column(image_col, HFImage())
        ds: DatasetDict = raw_ds.train_test_split(test_size=val_ratio, seed=seed)
        return ds["train"], ds["test"]

    loaded = load_dataset(dataset_id)
    if isinstance(loaded, DatasetDict):
        if "train" in loaded and ("validation" in loaded or "test" in loaded):
            val_key = "validation" if "validation" in loaded else "test"
            return loaded["train"], loaded[val_key]
        first_split = next(iter(loaded.keys()))
        split_ds = loaded[first_split].train_test_split(test_size=val_ratio, seed=seed)
        return split_ds["train"], split_ds["test"]

    split_ds = loaded.train_test_split(test_size=val_ratio, seed=seed)
    return split_ds["train"], split_ds["test"]


def _format_vlm_sample(
    sample: dict[str, Any],
    *,
    image_col: str,
    text_col: str,
    use_preprocess: bool,
) -> dict[str, Any]:
    img = sample[image_col]
    if use_preprocess:
        img = preprocess_image(img)
    else:
        img = img.convert("RGB")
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
                "content": [{"type": "text", "text": str(sample[text_col]).strip()}],
            },
        ]
    }


def train_vlm_qlora(args: argparse.Namespace) -> None:
    """Track B: 4-bit QLoRA fine-tuning of Qwen3-VL / Gemma 4 via Unsloth or HF PEFT."""
    import torch

    train_ds, val_ds = load_training_splits(
        args.dataset_id, image_col=args.image_col, text_col=args.text_col
    )
    train_conv = [
        _format_vlm_sample(
            row, image_col=args.image_col, text_col=args.text_col, use_preprocess=args.preprocess
        )
        for row in train_ds
    ]
    print(f"Prepared {len(train_conv)} training samples (held-out val: {len(val_ds)})")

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
                "Unsloth is not installed. On Kaggle/Colab run `pip install unsloth`, "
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
            device_map="auto",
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

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved fine-tuned adapter locally to {args.output_dir}")

    if not args.no_push:
        model.push_to_hub(args.hub_model_id, private=not args.public_model)
        tokenizer.push_to_hub(args.hub_model_id, private=not args.public_model)
        print(f"Pushed model & processor to Hugging Face Hub: {args.hub_model_id}")


def train_trocr(args: argparse.Namespace) -> None:
    """Track A: Line-level TrOCR fine-tuning with Seq2SeqTrainer and CER tracking."""
    import jiwer
    import numpy as np
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        TrOCRProcessor,
        VisionEncoderDecoderModel,
        default_data_collator,
    )

    base_id = (
        args.base_model
        if "trocr" in args.base_model.lower()
        else "microsoft/trocr-base-handwritten"
    )
    processor = TrOCRProcessor.from_pretrained(base_id)
    model = VisionEncoderDecoderModel.from_pretrained(base_id)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.generation_config.max_new_tokens = 128

    train_ds, val_ds = load_training_splits(
        args.dataset_id, image_col=args.image_col, text_col=args.text_col
    )

    def transform(batch):
        images = [
            preprocess_image(img) if args.preprocess else img.convert("RGB")
            for img in batch[args.image_col]
        ]
        pixel_values = processor(images=images, return_tensors="pt").pixel_values
        labels = processor.tokenizer(
            batch[args.text_col], padding="max_length", max_length=128, truncation=True
        ).input_ids
        labels = [
            [tok if tok != processor.tokenizer.pad_token_id else -100 for tok in seq]
            for seq in labels
        ]
        return {"pixel_values": pixel_values, "labels": labels}

    train_proc = train_ds.with_transform(transform)
    val_proc = val_ds.with_transform(transform)

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = np.where(pred.label_ids != -100, pred.label_ids, processor.tokenizer.pad_token_id)
        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)
        return {
            "cer": jiwer.cer(label_str, pred_str),
            "wer": jiwer.wer(label_str, pred_str),
        }

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        predict_with_generate=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        fp16=os.environ.get("USE_CPU", "0") != "1",
        logging_steps=10,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        tokenizer=processor.feature_extractor,
        args=training_args,
        compute_metrics=compute_metrics,
        train_dataset=train_proc,
        eval_dataset=val_proc,
        data_collator=default_data_collator,
    )
    trainer.train()

    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"Saved TrOCR model locally to {args.output_dir}")

    if not args.no_push:
        model.push_to_hub(args.hub_model_id, private=not args.public_model)
        processor.push_to_hub(args.hub_model_id, private=not args.public_model)
        print(f"Pushed TrOCR model & processor to Hugging Face Hub: {args.hub_model_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train handwritten exam OCR and push to HF Hub.")
    parser.add_argument(
        "--track",
        choices=["vlm", "trocr"],
        default="vlm",
        help="Training track: 'vlm' (Qwen/Gemma QLoRA) or 'trocr' (line-level TrOCR).",
    )
    parser.add_argument(
        "--base-model",
        default="unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit",
        help="Base HF model ID (e.g. Qwen3-VL/Qwen2.5-VL/Gemma 4 or microsoft/trocr-base-handwritten).",
    )
    parser.add_argument(
        "--dataset-id",
        default=os.environ.get("EXAM_DATASET_ID", "your-team/exam-ocr-data"),
        help="Hugging Face Dataset ID or local directory with ground_truth.csv.",
    )
    parser.add_argument(
        "--hub-model-id",
        default=os.environ.get("EXAM_HUB_MODEL_ID", "your-team/exam-ocr-v0"),
        help="Target Hugging Face Hub repository ID for push_to_hub().",
    )
    parser.add_argument("--image-col", default="image", help="Image column name.")
    parser.add_argument("--text-col", default="text", help="Ground truth text column name.")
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
        help="If set, upload this local folder to --dataset-id on Hugging Face Hub and exit.",
    )
    args = parser.parse_args()

    if args.upload_dataset:
        upload_local_dataset_to_hub(
            args.upload_dataset,
            args.dataset_id,
            private=not args.public_model,
            preprocess_before_upload=args.preprocess,
        )
        return

    if args.track == "trocr":
        train_trocr(args)
    else:
        train_vlm_qlora(args)


if __name__ == "__main__":
    main()
