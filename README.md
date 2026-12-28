# Bulugh al-Maram fine-tune

QLoRA fine-tuning of Microsoft Phi-2 on question–answer pairs drawn from *Bulugh al-Maram*, a classical hadith collection on Islamic jurisprudence, sized to train on a single 8 GB consumer GPU.

The longer-term aim is a chatbot that makes the text easier to study. This repository holds the training and comparison scripts for the first experiment.

## What is here

- **4-bit loading** of `microsoft/phi-2` with bitsandbytes (NF4 quantisation, bfloat16 compute)
- **LoRA adapters** trained with PEFT and TRL's `SFTTrainer`, so only the adapter weights are updated
- **A side-by-side comparison script** that sends the same prompt to the base model and the fine-tuned model
- **Heavily commented scripts**, written so that someone new to fine-tuning can follow each step

## How it works

```mermaid
flowchart LR
    D["data/pairs.jsonl<br/>instruction–answer pairs"] --> T["train.py<br/>SFTTrainer"]
    B["microsoft/phi-2<br/>4-bit NF4"] --> T
    T --> A["LoRA adapters<br/>../models/bulugh-al-maram-phi2-final"]
    A --> E["test.py<br/>generate from the fine-tuned model"]
    A --> C["compare.py<br/>base vs fine-tuned on one prompt"]
    B --> C
```

## Training configuration

Values are taken from [`src/train.py`](src/train.py).

| Setting | Value |
| --- | --- |
| Base model | `microsoft/phi-2` |
| Quantisation | 4-bit NF4, bfloat16 compute |
| LoRA rank / alpha / dropout | 64 / 128 / 0.05 |
| LoRA target modules | `q_proj`, `k_proj`, `v_proj`, `dense` |
| Max steps | 100 |
| Batch size | 1, with gradient accumulation over 4 steps |
| Learning rate | 3e-4, cosine schedule, 3% warm-up |
| Max sequence length | 512 tokens |
| Precision | fp16 |
| Checkpoints | every 50 steps |

## Dataset

Training data is a JSONL file with one object per line and a single `text` field in instruction format:

```json
{"text": "<s>[INST] question [/INST] answer"}
```

The experiment used roughly 130 pairs prepared by hand from the text. The dataset is **not included** in this repository (`data/` is git-ignored), so you need to supply your own `data/pairs.jsonl` in the same format.

## Getting started

Requirements: Python 3.11+, an NVIDIA GPU with about 8 GB of VRAM, and a CUDA build of PyTorch.

```bash
git clone https://github.com/maazahmed17/Bulugh-al-Maram-fine-tune.git
cd Bulugh-al-Maram-fine-tune
pip install -r requirements.txt

# place your dataset at data/pairs.jsonl, then run from the repository root
python src/load_model.py   # optional: check the model loads in 4-bit and print trainable parameters
python src/train.py        # fine-tune; adapters are saved to ../models/bulugh-al-maram-phi2-final
python src/test.py         # generate from the fine-tuned model
python src/compare.py      # base model vs fine-tuned model on the same prompt
```

Paths in the scripts are relative: the dataset is read from `data/` in the working directory, and adapters are written to a `models/` folder one level **above** it.

## Project structure

```
src/
  load_model.py   Load Phi-2 in 4-bit and attach a LoRA config
  train.py        Fine-tuning script (SFTTrainer + LoRA)
  test.py         Inference with the trained adapters
  compare.py      Base vs fine-tuned comparison
requirements.txt
```

## Status and limitations

- **Experiment, not a finished model.** Training is capped at 100 steps on a small dataset. There is no held-out evaluation set and no quantitative metric yet; the only check is the qualitative comparison in `compare.py`.
- **No weights are published.** The adapters and the dataset stay local.
- **Not a source of religious rulings.** A language model can state things that are not in the source text and can misattribute hadith. Anything it produces must be checked against the text itself and with qualified scholars.

## Next steps

- Hold out an evaluation split and measure answer faithfulness against the source text
- Add retrieval over the text so answers can cite the hadith they rely on
- Try larger instruction-tuned base models

## Contributing

The project was opened to invite collaborators who want to help make *Bulugh al-Maram* more accessible. Issues and pull requests are welcome, especially on dataset preparation and evaluation.

## Author

Maaz Ahmed · [github.com/maazahmed17](https://github.com/maazahmed17)
