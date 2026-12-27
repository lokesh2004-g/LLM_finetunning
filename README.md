# Mathematical Reasoning with SFT & GRPO

Fine-tuning **Qwen2.5-1.5B-Instruct** using supervised fine-tuning (SFT) and Group Relative Policy Optimization (GRPO) on GSM8K.

## Experimental Setup

- **Model:** Qwen2.5-1.5B-Instruct
- **Dataset:** GSM8K
- **SFT samples:** 1,000
- **GRPO samples:** 1,000
- **Evaluation samples:** 500
- **Frameworks:** PyTorch, Hugging Face Transformers, TRL, PEFT

## Results

| Model | Accuracy | Invalid Answers | Avg. Response Tokens |
|---|---:|---:|---:|
| Baseline | 30.2% | 56.4% | 167.04 |
| After SFT | 51.4% | 0.6% | 84.69 |
| After GRPO | **54.2%** | **0.6%** | **82.29** |

![Accuracy Comparison](accuracy_comparison.png)

## Training Curves

### Supervised Fine-Tuning

![SFT Training](sft_training_plot.png)

### GRPO

![GRPO Training](grpo_training_plot.png)

## Key Findings

- Improved strict evaluation accuracy by **24 percentage points**.
- GRPO provided an additional **2.8 percentage-point** improvement over SFT.
- Reduced average response length by **50.7%**.
- Improved answer-format compliance from 43.6% to 99.4%.

## Experiment Artifacts

- [Experiment report](GRPO_Experiment_Report.pdf)
- [Configuration](config.json)
- [Metric comparison](comparison.csv)
- [Evaluation responses](evaluations/)
- [Training logs](training_logs/)

## Limitations

Baseline accuracy is affected by strict answer-format requirements. The incremental GRPO improvement is not statistically significant at the 5% level and requires further validation across multiple seeds and larger evaluation sets.

This repository contains experiment results and documentation. Original model-training code and checkpoints were not included in the supplied archive.
