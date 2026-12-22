---
base_model: unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit
library_name: peft
model_name: exam-ocr-8b-v1
tags:
- base_model:adapter:unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit
- lora
- sft
- transformers
- trl
- unsloth
licence: license
pipeline_tag: text-generation
---

# Model Card for exam-ocr-8b-v1

This LoRA adapter fine-tunes [`unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit`](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit) for full-page handwritten exam transcription (`train=1,467`, `val=310`, `test=581`, 3 epochs, `best_eval_loss=0.2972` at `checkpoint-150`).

> **Weights Location (Kaggle Private Dataset):** Because `adapter_model.safetensors` is `205,492,968` bytes (above GitHub's 100 MB file limit), the binary adapter weights and `tokenizer.json` are stored in Kaggle at [`shivanshtiwari907/exam-ocr-8b-model`](https://www.kaggle.com/datasets/shivanshtiwari907/exam-ocr-8b-model). Attach that dataset in Kaggle and pass `--model-id /kaggle/input/exam-ocr-8b-model` to `evaluate.py`.

## Training procedure

 



This model was trained with SFT.

### Framework versions

- PEFT 0.21.2
- TRL: 1.20.0
- Transformers: 5.18.0
- Pytorch: 2.11.0+cu130
- Datasets: 4.8.5
- Tokenizers: 0.23.3

## Citations



Cite TRL as:
    
```bibtex
@software{vonwerra2020trl,
  title   = {{TRL: Transformers Reinforcement Learning}},
  author  = {von Werra, Leandro and Belkada, Younes and Tunstall, Lewis and Beeching, Edward and Thrush, Tristan and Lambert, Nathan and Huang, Shengyi and Rasul, Kashif and Gallouédec, Quentin and Dirhoussi, Amine and Villanova del Moral, Albert and Paniego Blanco, Sergio},
  license = {Apache-2.0},
  url     = {https://github.com/huggingface/trl},
  year    = {2020}
}
```