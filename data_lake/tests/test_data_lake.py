"""Offline unit and integration tests for the Kaggle-first Handwriting Data Lake."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from data_lake.adapters.base import BaseAdapter, compute_dhash, compute_sha256
from data_lake.adapters.coco_notebook_adapter import assemble_coco_page_text
from data_lake.adapters.github_local_adapter import load_stage_b_grading_truth
from data_lake.build_lake import build_data_lake
from data_lake.dedup import deduplicate_records
from data_lake.loader import (
    compute_per_source_breakdown,
    is_data_lake_target,
    load_lake_eval_samples,
    open_sample_image,
)
from data_lake.quality import backfill_baseline_metrics
from data_lake.schema import (
    GRADING_TRUTH_SCHEMA,
    OCR_SAMPLES_SCHEMA,
    records_to_arrow_table,
    validate_ocr_record,
)
from data_lake.splitter import split_lake_records
from data_lake.storage import LocalLakeStorage, S3LakeStorage, open_storage
from ocr_utils import (
    HANDWRITING_OCR_PROMPT,
    get_response_template_parts,
    normalize_ocr_text,
    resize_image_for_vlm,
)
from train import build_vision_collator, find_latest_checkpoint


def _make_sample_image(seed_val: int, size: tuple[int, int] = (320, 180)) -> Image.Image:
    img = Image.new("RGB", size, color=(245, 245, 240))
    draw = ImageDraw.Draw(img)
    # Draw distinct shapes so dhash varies cleanly per seed_val
    for step in range(1, 7):
        x0 = (seed_val * 23 + step * 37) % (size[0] - 40)
        y0 = (seed_val * 17 + step * 29) % (size[1] - 25)
        draw.line((x0, y0, x0 + 35, y0 + (step % 3) * 8), fill=(20, 30, 120), width=3)
    return img


class _SyntheticAdapter(BaseAdapter):
    def __init__(self, cfg, items):
        super().__init__(cfg)
        self._items = items

    def iter_raw_items(self, max_samples: int = 0):
        for idx, item in enumerate(self._items):
            if max_samples > 0 and idx >= max_samples:
                return
            yield item


class _MockS3Client:
    def __init__(self):
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.objects[(Bucket, Key)] = Body

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise KeyError(Key)
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


class TestDataLake(unittest.TestCase):
    def test_strict_validation_rejects_unlabeled_non_en_and_tiny(self):
        cfg = {
            "id": "synth",
            "source_dataset": "org/synth",
            "source_platform": "huggingface",
            "source_url": "https://huggingface.co/datasets/org/synth",
            "granularity": "page",
            "language": "en",
            "script": "Latin",
            "domain": "notes",
            "subject": "general",
            "transcription_style": "normalized",
            "license": "mit",
            "commercial_ok": True,
            "redistribution_allowed": True,
            "source_trust_tier": "tier1_gold",
        }
        good_img = _make_sample_image(1)
        tiny_img = _make_sample_image(2, size=(32, 20))
        items = [
            {"image_payload": good_img, "raw_text": "   ", "upstream_id": "empty_txt"},
            {"image_payload": tiny_img, "raw_text": "Valid text here", "upstream_id": "tiny"},
            {"image_payload": good_img, "raw_text": "French text", "upstream_id": "fr", "language": "fr"},
            {"image_payload": good_img, "raw_text": "Photosynthesis converts light energy.", "upstream_id": "ok1"},
        ]
        adapter = _SyntheticAdapter(cfg, items)
        recs = list(adapter.iter_records())
        self.assertEqual(len(recs), 1)
        rec, img_bytes = recs[0]
        ok, errs = validate_ocr_record(rec)
        self.assertTrue(ok, errs)
        self.assertEqual(rec["image_sha256"], compute_sha256(img_bytes))
        self.assertEqual(len(rec["image_phash"]), 16)

    def test_coco_reading_order_assembly(self):
        annotations = [
            {"category_id": 0, "group_id": 2, "segmentation": [[200, 200, 260, 200, 260, 230, 200, 230]], "attributes": {"translation": "world"}},
            {"category_id": 0, "group_id": 1, "segmentation": [[50, 50, 120, 50, 120, 80, 50, 80]], "attributes": {"translation": "First"}},
            {"category_id": 0, "group_id": 2, "segmentation": [[50, 200, 120, 200, 120, 230, 50, 230]], "attributes": {"translation": "Second"}},
            {"category_id": 0, "group_id": 1, "segmentation": [[140, 50, 210, 50, 210, 80, 140, 80]], "attributes": {"translation": "line"}},
            {"category_id": 3, "group_id": 9, "segmentation": [[0, 0, 500, 0, 500, 500, 0, 500]], "attributes": {"translation": "paper_ignored"}},
        ]
        text, tokens = assemble_coco_page_text(annotations, allowed_category_ids={0, 1, 2})
        self.assertEqual(text, "First line\nSecond world")
        self.assertEqual(len(tokens), 4)

    def test_dedup_exact_and_near_duplicate(self):
        cfg_gold = {
            "id": "src_a", "source_dataset": "org/a", "source_platform": "huggingface",
            "source_url": "https://example.com/a", "granularity": "page", "language": "en",
            "script": "Latin", "domain": "notes", "subject": "general", "transcription_style": "diplomatic",
            "license": "mit", "commercial_ok": True, "redistribution_allowed": True, "source_trust_tier": "tier1_gold",
        }
        cfg_curated = dict(cfg_gold, id="src_b", source_dataset="org/b", source_trust_tier="tier2_curated")
        img1 = _make_sample_image(11)
        img2 = _make_sample_image(99)
        recs_a = [r for r, _ in _SyntheticAdapter(cfg_gold, [{"image_payload": img1, "raw_text": "Alpha beta gamma", "upstream_id": "1"}]).iter_records()]
        recs_b = [r for r, _ in _SyntheticAdapter(cfg_curated, [
            {"image_payload": img1, "raw_text": "Alpha beta gamma", "upstream_id": "dup"},
            {"image_payload": img2, "raw_text": "Delta epsilon zeta", "upstream_id": "unique"},
        ]).iter_records()]

        kept, report = deduplicate_records(recs_a + recs_b)
        self.assertEqual(len(kept), 2)
        self.assertEqual(report["exact_sha256_duplicates"], 1)
        kept_sources = {r["source_dataset"] for r in kept}
        self.assertEqual(kept_sources, {"org/a", "org/b"})

        # Verify duplicate sample_id raises loudly instead of silently overwriting image files
        with self.assertRaises(ValueError):
            deduplicate_records([recs_a[0], dict(recs_a[0], image_sha256="diff_sha")])

    def test_writer_grouped_code_splitter_and_eval_only_guard(self):
        base = {
            "source_dataset": "org/gnhk", "granularity": "page", "commercial_ok": True,
            "upstream_split": "train", "image_phash": "0123456789abcdef",
        }
        records = []
        # 5 distinct writers, 2 pages each
        for w in range(5):
            for p in range(2):
                records.append({
                    **base,
                    "sample_id": f"s_{w}_{p}",
                    "writer_id": f"writer_{w}",
                    "document_id": f"doc_{w}_{p}",
                })
        # Stage B eval_only record must never appear in splits
        records.append({**base, "sample_id": "stage_b_0", "writer_id": "w_truth", "eval_only": True})

        split1 = split_lake_records(records, test_ratio=0.2, seed=42, strategy="group_hash")
        split2 = split_lake_records(records, test_ratio=0.2, seed=42, strategy="group_hash")
        self.assertEqual([r["sample_id"] for r in split1["train"]], [r["sample_id"] for r in split2["train"]])
        self.assertEqual([r["sample_id"] for r in split1["test"]], [r["sample_id"] for r in split2["test"]])

        train_writers = {r["writer_id"] for r in split1["train"]}
        test_writers = {r["writer_id"] for r in split1["test"]}
        self.assertFalse(train_writers & test_writers, "Writer leaked across train/test split!")
        all_ids = {r["sample_id"] for r in split1["train"] + split1["test"]}
        self.assertNotIn("stage_b_0", all_ids)

    def test_local_kaggle_bundle_backfill_and_loader_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            lake_dir = Path(tmp) / "lake"
            storage = LocalLakeStorage(lake_dir)
            cfg = {
                "id": "gnhk", "source_dataset": "org/gnhk", "source_platform": "huggingface",
                "source_url": "https://example.com/gnhk", "granularity": "page", "language": "en",
                "script": "Latin", "domain": "notes", "subject": "general", "transcription_style": "diplomatic",
                "license": "cc-by-4.0", "commercial_ok": True, "redistribution_allowed": True, "source_trust_tier": "tier1_gold",
            }
            items = [
                {"image_payload": _make_sample_image(i), "raw_text": f"Sample exam answer number {i}", "upstream_id": f"id_{i}", "writer_id": f"w_{i}"}
                for i in range(6)
            ]
            recs = []
            for rec, img_bytes in _SyntheticAdapter(cfg, items).iter_records():
                storage.write_bytes(rec["relative_image_path"], img_bytes)
                recs.append(rec)

            storage.write_parquet("metadata/samples.parquet", records_to_arrow_table(recs, OCR_SAMPLES_SCHEMA))
            storage.write_kaggle_metadata("testuser/exam-ocr-datalake")
            self.assertTrue((lake_dir / "dataset-metadata.json").exists())
            self.assertTrue(is_data_lake_target(str(lake_dir)))

            # Backfill mock evaluate.py report
            eval_json = Path(tmp) / "eval_report.json"
            eval_json.write_text(
                json.dumps({
                    "eval": {
                        "summary": {"cer": 0.25, "wer": 0.4},
                        "samples": [
                            {"sample_id": recs[0]["sample_id"], "filename": recs[0]["relative_image_path"], "cer": 0.05, "wer": 0.1, "source_dataset": "org/gnhk"},
                            {"sample_id": recs[1]["sample_id"], "filename": recs[1]["relative_image_path"], "cer": 0.72, "wer": 0.9, "source_dataset": "org/gnhk"},
                        ],
                    }
                }),
                encoding="utf-8",
            )
            backfill = backfill_baseline_metrics(storage, eval_json, model_name="Qwen3-VL-4B")
            self.assertEqual(backfill["updated_samples"], 2)
            self.assertEqual(backfill["high_cer_review_count"], 1)
            self.assertTrue(storage.exists("manifests/DATA_CARD.md"))
            self.assertTrue(storage.exists("manifests/source_summary.parquet"))

            # Verify loader eval_all & split modes (lazy by default)
            all_samples = load_lake_eval_samples(str(lake_dir), eval_all=True)
            self.assertEqual(len(all_samples), 6)
            self.assertEqual(open_sample_image(all_samples[0]).size, (320, 180))
            test_samples = load_lake_eval_samples(str(lake_dir), split="test", test_ratio=0.33, seed=42)
            self.assertGreaterEqual(len(test_samples), 1)
            breakdown = compute_per_source_breakdown([
                {"source_dataset": "org/gnhk", "cer": 0.1, "wer": 0.2},
                {"source_dataset": "org/gnhk", "cer": 0.3, "wer": 0.4},
            ])
            self.assertEqual(breakdown["org/gnhk"]["mean_cer"], 0.2)

    def test_stage_b_truth_and_mock_s3_mirror(self):
        with tempfile.TemporaryDirectory() as tmp:
            truth_dir = Path(tmp) / "truth"
            truth_dir.mkdir()
            img_path = truth_dir / "sheet1.png"
            _make_sample_image(7).save(img_path)
            (truth_dir / "ground_truth.json").write_text(
                json.dumps([{
                    "image": "sheet1.png",
                    "text": "Light energy becomes chemical energy.",
                    "question_id": "Q2",
                    "human_awarded_marks": 4.0,
                    "max_marks": 5.0,
                    "rubric": {"max_marks": 5.0, "key_concepts": [{"point": "Core", "marks": 5.0}]},
                }]),
                encoding="utf-8",
            )
            pairs = load_stage_b_grading_truth(truth_dir)
            self.assertEqual(len(pairs), 1)
            rec, img_bytes = pairs[0]
            self.assertTrue(rec["eval_only"])

            lake_dir = Path(tmp) / "lake"
            store = LocalLakeStorage(lake_dir)
            store.write_bytes(rec["relative_image_path"], img_bytes)
            store.write_parquet("grading/grading_truth.parquet", records_to_arrow_table([rec], GRADING_TRUTH_SCHEMA))
            loaded = load_lake_eval_samples(str(lake_dir), stage_b_truth=True)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["rubric"]["max_marks"], 5.0)

            # Verify S3LakeStorage mirror using mock boto3 client
            s3 = S3LakeStorage("my-bucket", "lake-prefix", cache_dir=Path(tmp) / "s3cache", client=_MockS3Client())
            uploaded = s3.sync_directory(lake_dir)
            self.assertGreaterEqual(uploaded, 2)
            self.assertTrue(s3.exists("grading/grading_truth.parquet"))
            self.assertIsInstance(open_storage("s3://my-bucket/prefix", client=_MockS3Client()), S3LakeStorage)

    def test_build_data_lake_end_to_end_local_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "local_src"
            src_dir.mkdir()
            _make_sample_image(31).save(src_dir / "p1.png")
            _make_sample_image(32).save(src_dir / "p2.png")
            (src_dir / "ground_truth.json").write_text(
                json.dumps([
                    {"image": "p1.png", "text": "Newton second law force equals mass times acceleration."},
                    {"image": "p2.png", "text": "Osmosis moves solvent across a semipermeable membrane."},
                ]),
                encoding="utf-8",
            )
            reg_path = Path(tmp) / "sources.yaml"
            reg_path.write_text(
                f"""version: "1.0.0"
sources:
  - id: local_test
    source_dataset: local/exam-test
    source_platform: local
    source_url: file://{src_dir.as_posix()}
    adapter: local_folder
    enabled: true
    requires_hf_auth: false
    granularity: page
    language: en
    script: Latin
    domain: exam_answer
    subject: science
    transcription_style: normalized
    license: mit
    commercial_ok: true
    redistribution_allowed: true
    source_trust_tier: tier1_gold
    adapter_kwargs:
      local_dir: {src_dir.as_posix()}
""",
                encoding="utf-8",
            )
            out_dir = Path(tmp) / "out_lake"
            manifest = build_data_lake(
                output_dir=out_dir,
                registry_path=reg_path,
                kaggle_slug="testuser/exam-ocr-datalake",
            )
            self.assertEqual(manifest["total_samples"], 2)
            self.assertTrue((out_dir / "metadata" / "samples.parquet").exists())
            self.assertTrue((out_dir / "manifests" / "source_summary.parquet").exists())
            self.assertTrue((out_dir / "manifests" / "DATA_CARD.md").exists())
            self.assertTrue((out_dir / "dataset-metadata.json").exists())

    def test_ocr_utils_and_training_helpers(self):
        self.assertIn("ONLY the handwritten text", HANDWRITING_OCR_PROMPT)
        self.assertNotIn("[del]", HANDWRITING_OCR_PROMPT)
        self.assertEqual(normalize_ocr_text("Hello\n  \u201cWorld\u201d\u2014Test!"), 'hello "world"-test!')

        big = _make_sample_image(5, size=(3000, 4000))
        resized = resize_image_for_vlm(big, max_pixels=896 * 896)
        self.assertLessEqual(resized.width * resized.height, 896 * 896)
        self.assertLess(resized.width, resized.height)

        q_inst, q_resp = get_response_template_parts("unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit")
        self.assertIn("<|im_start|>assistant", q_resp)
        self.assertIn("<|im_start|>user", q_inst)
        g_inst, g_resp = get_response_template_parts("unsloth/gemma-3-4b-it-bnb-4bit")
        self.assertIn("<start_of_turn>model", g_resp)
        self.assertIn("<start_of_turn>user", g_inst)

        class _FakeCollator:
            def __init__(self, model, tokenizer, train_on_responses_only=False, instruction_part=None, response_part=None):
                self.kwargs = {
                    "train_on_responses_only": train_on_responses_only,
                    "instruction_part": instruction_part,
                    "response_part": response_part,
                }

        col = build_vision_collator(_FakeCollator, None, None, "unsloth/Qwen3-VL-8B-Instruct")
        self.assertTrue(col.kwargs["train_on_responses_only"])
        self.assertEqual(col.kwargs["response_part"], "<|im_start|>assistant\n")

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_root = Path(tmp)
            (ckpt_root / "checkpoint-50").mkdir()
            (ckpt_root / "checkpoint-50" / "trainer_state.json").write_text("{}", encoding="utf-8")
            (ckpt_root / "checkpoint-100").mkdir()
            (ckpt_root / "checkpoint-100" / "trainer_state.json").write_text("{}", encoding="utf-8")
            (ckpt_root / "checkpoint-150").mkdir()
            latest = find_latest_checkpoint(ckpt_root)
            self.assertTrue(latest.endswith("checkpoint-100"))

        base = {"source_dataset": "org/g", "granularity": "page", "commercial_ok": True, "upstream_split": "train", "image_phash": "0123456789abcdef"}
        recs = [{**base, "sample_id": f"id_{i}", "writer_id": f"w_{i}", "document_id": f"d_{i}"} for i in range(20)]
        sp = split_lake_records(recs, test_ratio=0.15, val_ratio=0.10, seed=42, strategy="group_hash")
        tr_ids = {r["sample_id"] for r in sp["train"]}
        va_ids = {r["sample_id"] for r in sp["validation"]}
        te_ids = {r["sample_id"] for r in sp["test"]}
        self.assertTrue(tr_ids and va_ids and te_ids)
        self.assertFalse(tr_ids & te_ids)
        self.assertFalse(va_ids & te_ids)
        self.assertFalse(tr_ids & va_ids)

    def test_sft_trainer_and_config_signature_compat(self) -> None:
        from train import build_sft_config_kwargs, build_sft_trainer_kwargs

        class ModernTrainer:
            def __init__(self, model=None, args=None, data_collator=None, train_dataset=None, eval_dataset=None, processing_class=None, callbacks=None):
                pass

        class LegacyTrainer:
            def __init__(self, model=None, tokenizer=None, args=None, data_collator=None, train_dataset=None, eval_dataset=None, callbacks=None):
                pass

        class ModernConfig:
            def __init__(self, output_dir="", per_device_train_batch_size=1, gradient_accumulation_steps=1, num_train_epochs=1, max_steps=-1, learning_rate=1e-4, eval_strategy="no", eval_steps=None, load_best_model_at_end=False, metric_for_best_model=None, greater_is_better=None, max_length=1024, gradient_checkpointing_kwargs=None):
                pass

        class LegacyConfig:
            def __init__(self, output_dir="", per_device_train_batch_size=1, gradient_accumulation_steps=1, num_train_epochs=1, max_steps=-1, learning_rate=1e-4, evaluation_strategy="no", eval_steps=None, load_best_model_at_end=False, metric_for_best_model=None, greater_is_better=None, max_seq_length=1024):
                pass

        modern_tr = build_sft_trainer_kwargs(
            ModernTrainer,
            model="m",
            tokenizer="tok",
            data_collator="col",
            train_dataset="tr",
            eval_dataset="val",
            callbacks=["cb"],
            args="cfg",
        )
        self.assertEqual(modern_tr["processing_class"], "tok")
        self.assertNotIn("tokenizer", modern_tr)
        self.assertEqual(modern_tr["callbacks"], ["cb"])

        legacy_tr = build_sft_trainer_kwargs(
            LegacyTrainer,
            model="m",
            tokenizer="tok",
            data_collator="col",
            train_dataset="tr",
            eval_dataset=None,
            callbacks=[],
            args="cfg",
        )
        self.assertEqual(legacy_tr["tokenizer"], "tok")
        self.assertNotIn("processing_class", legacy_tr)
        self.assertNotIn("eval_dataset", legacy_tr)
        self.assertNotIn("callbacks", legacy_tr)

        modern_cfg = build_sft_config_kwargs(
            ModernConfig,
            output_dir="out",
            batch_size=1,
            grad_accum=8,
            epochs=3,
            max_steps=-1,
            lr=1e-4,
            save_steps=50,
            has_val=True,
        )
        self.assertEqual(modern_cfg["eval_strategy"], "steps")
        self.assertEqual(modern_cfg["max_length"], 2048)
        self.assertEqual(modern_cfg["gradient_checkpointing_kwargs"], {"use_reentrant": False})

        legacy_cfg = build_sft_config_kwargs(
            LegacyConfig,
            output_dir="out",
            batch_size=1,
            grad_accum=8,
            epochs=3,
            max_steps=-1,
            lr=1e-4,
            save_steps=50,
            has_val=False,
        )
        self.assertEqual(legacy_cfg["evaluation_strategy"], "no")
        self.assertEqual(legacy_cfg["max_seq_length"], 2048)
        self.assertNotIn("load_best_model_at_end", legacy_cfg)


if __name__ == "__main__":
    unittest.main()
