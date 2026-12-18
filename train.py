"""Production-grade QLoRA VLM fine-tuning for full-page & paragraph exam OCR.

Built for Vision-Language Models (Qwen3-VL, Qwen2.5-VL, Gemma 3) using 4-bit
QLoRA (Unsloth FastVisionModel with transformers+peft fallback):
  - Explicit multi-GPU DDP device pinning (`LOCAL_RANK`) for Kaggle T4 x2
  - Rank-0 disk-cached OpenCV preprocessing + pixel-budget resizing (zero RAM OOM)
  - Lazy `datasets.Dataset.with_transform(...)` sample loading
  - Assistant-only response loss masking (`train_on_responses_only=True`)
  - Validation evaluation (`val_ratio=0.10`), cosine LR, step checkpoints, early stopping
  - Crash-resumable checkpoints + clean Kaggle local adapter saving (`--no-push` default)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import inspect
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from PIL import Image

from ocr_utils import (
    DIPLOMATIC_PROMPT,
    HANDWRITING_OCR_PROMPT,
    get_response_template_parts,
    resize_image_for_vlm,
)
from preprocess import preprocess_image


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
    val_ratio: float = 0.10,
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
            decode_images=False,
        )

    from datasets import Dataset, DatasetDict, Image as HFImage, load_dataset

    local_path = Path(dataset_id)
    eff_val = val_ratio if val_ratio > 0 else 0.10
    if local_path.exists() and local_path.is_dir():
        records = _load_ground_truth_records(local_path)
        train_rows = [r for r in records if (r.get("split") or "train") == "train"]
        val_rows = [r for r in records if r.get("split") in ("validation", "val")]
        if train_rows and val_rows:
            train_ds = Dataset.from_dict(
                {
                    "image_path": [str(local_path / r["image"]) for r in train_rows],
                    text_col: [r["text"] for r in train_rows],
                }
            )
            val_ds = Dataset.from_dict(
                {
                    "image_path": [str(local_path / r["image"]) for r in val_rows],
                    text_col: [r["text"] for r in val_rows],
                }
            )
        else:
            raw_ds = Dataset.from_dict(
                {
                    "image_path": [str(local_path / r["image"]) for r in records],
                    text_col: [r["text"] for r in records],
                }
            )
            split_ds: DatasetDict = raw_ds.train_test_split(test_size=eff_val, seed=seed)
            train_ds, val_ds = split_ds["train"], split_ds["test"]
    else:
        loaded = load_dataset(dataset_id)
        if isinstance(loaded, DatasetDict):
            if "train" in loaded and "validation" in loaded:
                train_ds, val_ds = loaded["train"], loaded["validation"]
            elif "train" in loaded:
                split_ds = loaded["train"].train_test_split(test_size=eff_val, seed=seed)
                train_ds, val_ds = split_ds["train"], split_ds["test"]
            else:
                first_split = next(iter(loaded.keys()))
                split_ds = loaded[first_split].train_test_split(test_size=eff_val, seed=seed)
                train_ds, val_ds = split_ds["train"], split_ds["test"]
        else:
            split_ds = loaded.train_test_split(test_size=eff_val, seed=seed)
            train_ds, val_ds = split_ds["train"], split_ds["test"]
        if image_col not in train_ds.column_names and "image_path" not in train_ds.column_names:
            train_ds = train_ds.cast_column(image_col, HFImage())

    if max_samples > 0:
        train_ds = train_ds.select(range(min(max_samples, len(train_ds))))
    return train_ds, val_ds


def _format_vlm_message(image: Image.Image, text: str) -> dict[str, Any]:
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": HANDWRITING_OCR_PROMPT},
                    {"type": "image", "image": image},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": str(text).strip()}],
            },
        ]
    }


def _cache_preprocessed_split(
    ds,
    *,
    cache_dir: Path,
    image_col: str,
    text_col: str,
    use_preprocess: bool,
    remove_lines: bool,
    max_pixels: int,
    max_workers: int,
) -> tuple[list[str], list[str]]:
    """Preprocess & resize images once to disk so training uses minimal RAM and fast epochs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cols = set(ds.column_names)
    has_path = "image_path" in cols

    def _prepare_row(idx: int) -> tuple[str, str]:
        row = ds[idx]
        txt = str(row.get(text_col) if text_col in row else row.get("text") or row.get("answer_text", ""))
        sid = str(row.get("sample_id") or "")
        src_path = row.get("image_path") if has_path else None

        key_input = sid or str(src_path or f"row_{idx}")
        digest = hashlib.sha256(key_input.encode("utf-8")).hexdigest()[:16]
        out_path = cache_dir / f"{digest}_{'clean' if use_preprocess else 'raw'}.jpg"

        if not out_path.exists():
            if src_path is not None:
                raw_img = Image.open(src_path).convert("RGB")
            else:
                raw_obj = row.get(image_col) or row.get("image")
                raw_img = raw_obj.convert("RGB") if isinstance(raw_obj, Image.Image) else Image.open(raw_obj).convert("RGB")

            proc_img = preprocess_image(raw_img, remove_lines=remove_lines) if use_preprocess else raw_img
            sized = resize_image_for_vlm(proc_img, max_pixels=max_pixels)
            sized.save(out_path, format="JPEG", quality=95, optimize=True)
        return str(out_path), txt

    indices = list(range(len(ds)))
    if not indices:
        return [], []

    import cv2

    cv2.setNumThreads(1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_prepare_row, indices))
    return [r[0] for r in results], [r[1] for r in results]


def build_lazy_vlm_dataset(image_paths: list[str], texts: list[str]):
    """Create a lazy `datasets.Dataset` that decodes each cached image only when fetched."""
    from datasets import Dataset

    ds = Dataset.from_dict({"cached_image_path": image_paths, "text": texts})

    def _transform_batch(batch: dict[str, list[str]]) -> dict[str, list[list[dict[str, Any]]]]:
        msgs = []
        for img_path, txt in zip(batch["cached_image_path"], batch["text"]):
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
            msgs.append(_format_vlm_message(rgb, txt)["messages"])
        return {"messages": msgs}

    return ds.with_transform(_transform_batch)


def build_vision_collator(collator_cls, model: Any, tokenizer: Any, model_id: str):
    """Instantiate UnslothVisionDataCollator with response-only masking when supported."""
    sig = inspect.signature(collator_cls.__init__)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "train_on_responses_only" in params:
        inst_part, resp_part = get_response_template_parts(model_id)
        kwargs["train_on_responses_only"] = True
        if "instruction_part" in params:
            kwargs["instruction_part"] = inst_part
        if "response_part" in params:
            kwargs["response_part"] = resp_part
        if "force_match" in params:
            kwargs["force_match"] = False
    return collator_cls(model, tokenizer, **kwargs)


def build_sft_config_kwargs(
    sft_config_cls: Any,
    *,
    output_dir: str,
    batch_size: int,
    grad_accum: int,
    epochs: int,
    max_steps: int,
    lr: float,
    save_steps: int,
    seed: int = 42,
    world_size: int = 1,
    has_val: bool = False,
    fp16: bool = True,
    bf16: bool = False,
    max_seq_length: int = 2048,
    use_unsloth_vlm_defaults: bool = True,
) -> dict[str, Any]:
    """Build SFTConfig kwargs filtered cleanly against the installed TRL/Transformers signature."""
    valid_params = inspect.signature(sft_config_cls.__init__).parameters
    eval_mode = "steps" if has_val else "no"
    candidates: dict[str, Any] = {
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": grad_accum,
        "warmup_ratio": 0.05,
        "num_train_epochs": epochs,
        "max_steps": max_steps,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "fp16": fp16,
        "bf16": bf16,
        "logging_steps": 5,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": 2,
        "output_dir": str(output_dir),
        "optim": "adamw_8bit" if use_unsloth_vlm_defaults else "adamw_torch",
        "remove_unused_columns": False,
        "dataloader_num_workers": 0,
        "dataloader_drop_last": (world_size > 1),
        "ddp_find_unused_parameters": False,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "seed": seed,
        "report_to": "none",
    }
    if use_unsloth_vlm_defaults:
        candidates["dataset_text_field"] = ""
        candidates["dataset_kwargs"] = {"skip_prepare_dataset": True}

    if "eval_strategy" in valid_params:
        candidates["eval_strategy"] = eval_mode
    elif "evaluation_strategy" in valid_params:
        candidates["evaluation_strategy"] = eval_mode

    if has_val:
        candidates["eval_steps"] = save_steps
        candidates["load_best_model_at_end"] = True
        candidates["metric_for_best_model"] = "eval_loss"
        candidates["greater_is_better"] = False

    if "max_seq_length" in valid_params:
        candidates["max_seq_length"] = max_seq_length
    elif "max_length" in valid_params:
        candidates["max_length"] = max_seq_length

    return {k: v for k, v in candidates.items() if k in valid_params and v is not None}


def build_sft_trainer_kwargs(
    trainer_cls: Any,
    *,
    model: Any,
    tokenizer: Any,
    data_collator: Any,
    train_dataset: Any,
    eval_dataset: Any = None,
    callbacks: list[Any] | None = None,
    args: Any = None,
) -> dict[str, Any]:
    """Build SFTTrainer kwargs supporting both `processing_class` (TRL >=0.12) and `tokenizer`."""
    params = inspect.signature(trainer_cls.__init__).parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    for key, val in (
        ("model", model),
        ("data_collator", data_collator),
        ("train_dataset", train_dataset),
        ("args", args),
    ):
        if key in params or has_var_kw:
            kwargs[key] = val

    if "processing_class" in params or (has_var_kw and "tokenizer" not in params):
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in params:
        kwargs["tokenizer"] = tokenizer

    if eval_dataset is not None and ("eval_dataset" in params or has_var_kw):
        kwargs["eval_dataset"] = eval_dataset
    if callbacks and ("callbacks" in params or has_var_kw):
        kwargs["callbacks"] = callbacks
    return kwargs


def find_latest_checkpoint(output_dir: str | Path) -> str | None:
    """Return the highest-step valid Trainer checkpoint in output_dir, or None."""
    root = Path(output_dir)
    if not root.exists():
        return None
    ckpts: list[tuple[int, Path]] = []
    for sub in root.iterdir():
        if sub.is_dir() and sub.name.startswith("checkpoint-") and (sub / "trainer_state.json").exists():
            try:
                step = int(sub.name.split("-", 1)[1])
                ckpts.append((step, sub))
            except ValueError:
                continue
    if not ckpts:
        return None
    ckpts.sort(key=lambda item: item[0])
    return str(ckpts[-1][1])


def train_vlm_qlora(args: argparse.Namespace) -> None:
    """4-bit QLoRA fine-tuning of Qwen-VL / Gemma Vision via Unsloth or HF PEFT."""
    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
    os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")
    import torch

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = local_rank == 0
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prep_manifest_path = out_dir / ".prep_done.json"

    if is_main:
        # Warm HF model cache once before DDP ranks load to prevent concurrent download races
        if not Path(args.base_model).exists():
            from huggingface_hub import snapshot_download

            snapshot_download(args.base_model)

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
        cache_root = out_dir / ".cache_images"
        n_workers = max(1, os.cpu_count() or 4)
        print(
            f"[Rank 0] Caching & preprocessing train={len(train_ds)}, "
            f"val={len(val_ds) if val_ds is not None else 0} across {n_workers} CPU workers "
            f"(max_pixels={args.max_pixels})...",
            flush=True,
        )
        train_paths, train_texts = _cache_preprocessed_split(
            train_ds,
            cache_dir=cache_root / "train",
            image_col=args.image_col,
            text_col=args.text_col,
            use_preprocess=args.preprocess,
            remove_lines=args.remove_lines,
            max_pixels=args.max_pixels,
            max_workers=n_workers,
        )
        val_paths, val_texts = (
            _cache_preprocessed_split(
                val_ds,
                cache_dir=cache_root / "val",
                image_col=args.image_col,
                text_col=args.text_col,
                use_preprocess=args.preprocess,
                remove_lines=args.remove_lines,
                max_pixels=args.max_pixels,
                max_workers=n_workers,
            )
            if val_ds is not None
            else ([], [])
        )
        prep_manifest_path.write_text(
            json.dumps(
                {
                    "train_paths": train_paths,
                    "train_texts": train_texts,
                    "val_paths": val_paths,
                    "val_texts": val_texts,
                }
            ),
            encoding="utf-8",
        )
    else:
        while not prep_manifest_path.exists():
            time.sleep(0.5)

    prep_data = json.loads(prep_manifest_path.read_text(encoding="utf-8"))
    train_dataset = build_lazy_vlm_dataset(prep_data["train_paths"], prep_data["train_texts"])
    val_dataset = (
        build_lazy_vlm_dataset(prep_data["val_paths"], prep_data["val_texts"])
        if prep_data["val_paths"]
        else None
    )

    if is_main:
        print(
            f"Prepared lazy train={len(train_dataset)}, val={len(val_dataset) if val_dataset else 0} "
            f"across {world_size} GPU process(es)",
            flush=True,
        )

    resume_ckpt = find_latest_checkpoint(out_dir) if args.auto_resume else None
    if is_main and resume_ckpt:
        print(f"Resuming training from checkpoint: {resume_ckpt}", flush=True)

    trainer_stats = None
    best_ckpt = ""
    best_metric = None
    log_history: list[dict[str, Any]] = []

    try:
        from transformers import EarlyStoppingCallback
        from trl import SFTConfig, SFTTrainer
        from unsloth import FastVisionModel, is_bf16_supported
        from unsloth.trainer import UnslothVisionDataCollator

        device_map = {"": local_rank} if torch.cuda.is_available() else None
        model, tokenizer = FastVisionModel.from_pretrained(
            args.base_model,
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
            device_map=device_map,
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
            random_state=args.split_seed,
        )
        FastVisionModel.for_training(model)

        has_val = val_dataset is not None and len(val_dataset) > 0
        sft_args = SFTConfig(
            **build_sft_config_kwargs(
                SFTConfig,
                output_dir=str(out_dir),
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                epochs=args.epochs,
                max_steps=args.max_steps,
                lr=args.lr,
                save_steps=args.save_steps,
                seed=args.split_seed,
                world_size=world_size,
                has_val=has_val,
                fp16=not is_bf16_supported(),
                bf16=is_bf16_supported(),
                use_unsloth_vlm_defaults=True,
            )
        )

        collator = build_vision_collator(UnslothVisionDataCollator, model, tokenizer, args.base_model)
        callbacks = (
            [EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)]
            if (has_val and args.early_stopping_patience > 0)
            else []
        )
        trainer = SFTTrainer(
            **build_sft_trainer_kwargs(
                SFTTrainer,
                model=model,
                tokenizer=tokenizer,
                data_collator=collator,
                train_dataset=train_dataset,
                eval_dataset=val_dataset if has_val else None,
                callbacks=callbacks,
                args=sft_args,
            )
        )
        trainer_stats = trainer.train(resume_from_checkpoint=resume_ckpt)
        best_ckpt = str(getattr(trainer.state, "best_model_checkpoint", "") or "")
        best_metric = getattr(trainer.state, "best_metric", None)
        log_history = list(getattr(trainer.state, "log_history", []) or [])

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

        has_val = val_dataset is not None and len(val_dataset) > 0
        sft_args = SFTConfig(
            **build_sft_config_kwargs(
                SFTConfig,
                output_dir=str(out_dir),
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                epochs=args.epochs,
                max_steps=args.max_steps,
                lr=args.lr,
                save_steps=args.save_steps,
                seed=args.split_seed,
                world_size=world_size,
                has_val=has_val,
                fp16=torch.cuda.is_available(),
                bf16=False,
                use_unsloth_vlm_defaults=False,
            )
        )
        trainer = SFTTrainer(
            **build_sft_trainer_kwargs(
                SFTTrainer,
                model=model,
                tokenizer=tokenizer,
                data_collator=collate_fn,
                train_dataset=train_dataset,
                eval_dataset=val_dataset if has_val else None,
                args=sft_args,
            )
        )
        trainer_stats = trainer.train(resume_from_checkpoint=resume_ckpt)
        log_history = list(getattr(trainer.state, "log_history", []) or [])

    if is_main:
        model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        metrics_payload = {
            "base_model": args.base_model,
            "dataset_id": args.dataset_id,
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset) if val_dataset else 0,
            "epochs": args.epochs,
            "lr": args.lr,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "max_pixels": args.max_pixels,
            "best_model_checkpoint": best_ckpt,
            "best_eval_loss": best_metric,
            "train_metrics": getattr(trainer_stats, "metrics", {}) if trainer_stats else {},
            "log_history": log_history,
        }
        (out_dir / "training_metrics.json").write_text(
            json.dumps(metrics_payload, indent=2), encoding="utf-8"
        )
        shutil.rmtree(out_dir / ".cache_images", ignore_errors=True)
        prep_manifest_path.unlink(missing_ok=True)
        if not args.keep_checkpoints:
            for sub in out_dir.iterdir():
                if sub.is_dir() and sub.name.startswith("checkpoint-"):
                    shutil.rmtree(sub, ignore_errors=True)
        print(f"Saved fine-tuned VLM adapter & training_metrics.json -> {out_dir}", flush=True)

        if not args.no_push:
            target_repo = resolve_hub_repo_id(args.hub_model_id)
            model.push_to_hub(target_repo, private=not args.public_model)
            tokenizer.push_to_hub(target_repo, private=not args.public_model)
            print(f"Pushed model & processor to Hugging Face Hub: {target_repo}", flush=True)

    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    except Exception:
        pass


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
        default=os.environ.get("EXAM_BASE_MODEL", "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"),
        help="Base VLM (e.g. unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit or unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit).",
    )
    parser.add_argument(
        "--dataset-id",
        default=os.environ.get("EXAM_DATASET_ID", "radhakrishnadeshpande/gnhk-pagelevel"),
        help="Hugging Face Dataset ID or local/Kaggle folder path.",
    )
    parser.add_argument(
        "--hub-model-id",
        default=os.environ.get("EXAM_HUB_MODEL_ID", "your-team/exam-ocr-8b-v1"),
        help="Target Hugging Face Hub repository ID if pushing to HF.",
    )
    parser.add_argument("--image-col", default="image", help="Image column name.")
    parser.add_argument("--text-col", default="text", help="Ground truth text column name.")
    parser.add_argument("--max-samples", type=int, default=0, help="Limit training pages (0 = all).")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Code-level held-out test ratio for Data Lake.")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Validation ratio carved from non-test rows.")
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
    parser.add_argument("--output-dir", default="./checkpoints", help="Local/Kaggle model output directory.")
    parser.add_argument("--epochs", type=int, default=3, help="Max training epochs (early-stopped via val_loss).")
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional max steps override.")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device train batch size (1 recommended for 8B on T4).")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate for cosine schedule.")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha.")
    parser.add_argument("--max-pixels", type=int, default=896 * 896, help="Max image pixel budget matching evaluate.py.")
    parser.add_argument("--save-steps", type=int, default=50, help="Eval & checkpoint interval in optimizer steps.")
    parser.add_argument("--early-stopping-patience", type=int, default=3, help="Eval patience before early stopping (0=off).")
    parser.add_argument("--auto-resume", action="store_true", help="Auto-resume from latest checkpoint-* in --output-dir.")
    parser.add_argument("--keep-checkpoints", action="store_true", help="Keep intermediate checkpoint-* dirs after final save.")
    parser.add_argument("--preprocess", action="store_true", help="Run OpenCV cleanup on images.")
    parser.add_argument("--remove-lines", action="store_true", help="Attenuate ruled notebook lines during preprocessing.")
    parser.add_argument(
        "--allow-hf-fallback",
        action="store_true",
        help="Fallback to transformers+peft if Unsloth is unavailable.",
    )
    parser.add_argument("--no-push", action="store_true", help="Save only to --output-dir (skip HF Hub push).")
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
