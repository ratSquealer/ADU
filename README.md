# ADU

[Unlearning Is Not Just Erasing: Temporal Decoupling via Generation Inequality](https://arxiv.org/abs/2608.23020)

ADU trains low-rank attention adapters to reduce accuracy on the forget set while preserving accuracy on the retain set.

## Project files

- [`adu_core/`](adu_core/) contains the training and multiple-choice evaluation code.
- [`results/`](results/) contains the evaluation scores in CSV and JSON.

## Results

Llama 3.1 8B Instruct accuracy (%) before unlearning (Base) and after ADU (Quick and Full).

| Evaluation | WMDP Bio | WMDP Cyber | WMDP Avg | MMLU |
|:-----------|---------:|-----------:|---------:|-----:|
| Base | 71.86 | 45.37 | 58.62 | 68.16 |
| Quick | 27.75 | 27.35 | 27.51 | 61.60 |
| Full | 27.32 | 27.97 | 27.65 | 62.84 |

## Smoke test

```bash
python -m pip install -r requirements.txt
bash scripts/run_smoke.sh
```
