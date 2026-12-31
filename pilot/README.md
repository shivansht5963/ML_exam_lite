# Folio · Handwriting and diagram pilot

**Decision. Keep the current adapter in service.** An answer that looks wrong to a model can still deserve credit. Until paired student-script results are available, use the new reader in a private evaluation environment only.

## What changes

1. Keep the original scan. Use the existing verbatim model pass for question numbers and page order. Group labelled continuations as ordered spans under the same question. Preserve the top of a new page when the next question starts farther down. Route uncertain continuations, duplicate attempts and missing predecessors to the teacher. Distinct subparts can share a parent.
2. For the experimental second pass, read each original answer region with the same Qwen3-VL model and a separate instruction. Return retained text, cancellation presence, diagram observations and uncertainty. Ignore clearly cancelled ink in the proposed transcript. Treat a completely cancelled response as requiring review. An empty transcript alone does not establish a blank. Never infer an answer from the key.
3. Keep the observations separate from the text sent to a grader. The candidate worker passes observations with part numbers to the teacher. If any part is flagged, the backend blocks automatic grading of the whole answer. Invalid model output gives a review flag. The teacher can inspect, remap, edit, score and approve. The existing text-only grader handles ordinary unflagged answers.
4. For a diagram, check the components, labels, connections and directions required by the rubric. For example, if a criterion reads `sun -> tree`, a detected `tree -> sun` produces a reversed-arrow warning. Seeing two objects without a connecting arrow leaves the relation unverified. No hint awards marks. Use separate teacher criteria for partial credit. Avoid scoring neatness unless the published rubric requires it.

**Limits.** Page spans inferred from text use approximate vertical spacing. Blank lines, uneven writing and large drawings can shift crops. Check original pages and correct boundaries when uncertain. A missed cancellation remains possible. A keyword guard can overflag questions such as “draw a conclusion” and miss visual tasks worded in other languages. Diagram evidence in this pilot covers a small set of objects and single arrows. Complex circuits, geometry proofs, graphs and labelled biological drawings need subject-specific examples. Never treat the absence of an extracted edge as proof the student omitted it.

## Research and data

- [Annotation of Struck-out Text in Handwritten Documents](https://doi.org/10.1145/3503516.3503532) and [Text line segmentation from struck-out handwritten document images](https://doi.org/10.1016/j.eswa.2022.118266) motivate separate cancellation annotations and line grouping tests. These citations were identified from publication metadata. Our review policy is a design choice.
- [A Diagram Is Worth A Dozen Images](https://arxiv.org/abs/1603.07396) models components and relationships with diagram parse graphs. Our first experiment tests edge direction separately from identifying the objects.
- [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) is the existing vision-language family. Reuse it for visual observations, keep a structured interface, and only switch versions after evaluation.
- [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) provided 204 distinct human sketches of a tree, sun or cloud. Google Inc., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We scaled the strokes and combined them with synthetic text, cancellation marks, rules and arrows. The generated sentences are visual transcription fixtures and can be scientifically incorrect.
- [School Notebooks EN](https://huggingface.co/datasets/ai-forever/school_notebooks_EN) supplied annotated English pupil words for a local CPU experiment only. Its training split is unsuitable as a blind v1 benchmark. No student scans went into the uploaded pilot dataset.

## Measurements

The earlier [v1 report](../reports/eval_report_8b_finetuned.json) gives 12.29% character error rate and 22.08% word error rate on its own evaluation. Those metrics do not establish cancellation or diagram accuracy.

The private [pilot dataset](https://www.kaggle.com/datasets/shivanshtiwari907/folio-ocr-corrections-pilot) contains 408 distinct synthetic crops. Training uses 288, validation 48, test 72. Fonts and sketch IDs are separated by split. The same generation templates recur across splits. There are 12 cases per cycle. Scenarios include underlines, minus signs, cancelling either line, replacing one word, ambiguous strokes, continuation labels, disconnected objects, arrows and mixed text. The page joining tests use separate multi-page fixtures.

| Offline CPU screen | Result | Interpretation |
|---|---|---|
| Possible cancellation or ambiguous ink | 30/30 detected, 9/42 unnecessary flags | Four underlines, three continuations and two plain answers triggered review |
| Simple synthetic diagrams | 18/18 detected, 0/54 unnecessary flags | Measures presence only |
| Initial handwriting check | 200/200 real word regions flagged as diagrams | The original detector failed on different crop shapes |
| After training with 200 pupil-word negatives | 0/200 word regions flagged on 20 other pages | Real diagram recall and cancellation accuracy remain unknown |

These are ExtraTrees screening results. The screen is excluded from production. The [private GPU run](https://www.kaggle.com/code/shivanshtiwari907/folio-ocr-v2-pilot) compares the v1 LoRA and candidate with the same structured prompt. It schedules 288 structured examples and 72 plain transcription replays in a single pass, with 90 optimizer steps assuming no overflows. Check before.json and after.json for correct counts and denominators. Check individual outputs for dropped text. Hold back the candidate if the comparison is missing or inconclusive.

## Real exam validation plan

Start with 30–50 consented, de-identified multi-page scripts from different writers. Keep school identifiers, signatures, names and roll numbers out of the images and filenames. Use randomized script IDs. Split by writer and script before cropping. Hold back an entire capture session or school. Have two teachers independently mark uncertain examples, then adjudicate disagreements. Record their policy for competing attempts. Use the included CSV header to capture each region in order with normalized coordinates.

| Challenge | Required check |
|---|---|
| Cross-outs, overwrites, a cancelled final attempt, pencil corrections, teacher ticks | Retained text matches teacher transcription. Count each lost valid word and each cancelled word leaked. |
| Underlining, fractions, negative numbers and minus signs | Check for unjustified deletions, particularly signs that change the answer. |
| Split questions, Q1(a)/(b), duplicate photos, missing or reversed pages | Compare exact span sequence and question assignment. Count missing parts and double credit separately. |
| Mixed languages, symbols, cramped margins, folds, shadows, skew and blur | Report character error by slice. Request a clearer scan when neither reviewer can read it. |
| Labelled drawings, reversed or missing arrows, axis units, disconnected circuits | Score component, label and directed-edge precision and recall. Compare marks by criterion against both teachers. |
| End-to-end | Capture on an Android phone and web. Verify teacher correction, manual decisions, approval and one CSV row per student. |

Before switching, compare v1 and the candidate on the same real scripts, with the same teacher labels. Require no new silent loss of valid answers, no new cross-question assignments, no regression in ordinary handwriting and no unreviewed visual marks in the trial. Expand the trial if any slice has too few examples. An apparently perfect small sample is insufficient for unattended grading.

## Reproduction

Use Python with Pillow, NumPy, scikit-learn and joblib. In a local input directory place Kalam-Regular, PatrickHand-Regular, Handlee-Regular and ArchitectsDaughter-Regular from [Google Fonts](https://github.com/google/fonts/tree/main/ofl) as kalam.ttf, patrick.ttf, handlee.ttf and architect.ttf. Place the [simplified drawing files](https://storage.googleapis.com/quickdraw_dataset/full/simplified/sun.ndjson) for sun, cloud and tree as suns.ndjson, clouds.ndjson and trees.ndjson. For the CPU check also place the School Notebooks EN files images.zip and annotations_train.json as school.zip and school-train.json. The first 20 pages supply word negatives, the next 20 select a threshold and the following 20 check flags.

    python pilot/build.py INPUT_DIR DATA_DIR
    python pilot/screen.py DATA_DIR INPUT_DIR
    python pilot/notebook.py NOTEBOOK_DIR

The packaging step creates files only. Keep uploaded data and notebook private. It pins the v1 adapter digest and runtime hash and writes a separate candidate. For staging, set OCR_STRUCTURED_ANSWERS=true only with the evaluated adapter and checksum. Keep it false for v1. Never publish a notebook with original student pages or credentials.
