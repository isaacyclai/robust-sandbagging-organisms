# Creating robust sandbagging model organisms

## Overview
In this short project, we investigate the use of model organisms to study sandbagging by LLMs.

Sandbagging was first investigated by [van der Weij et al. (2024)](https://arxiv.org/abs/2406.07358) and is defined as "strategic underperformance on an evaluation". This definition has three components:
- In an *evaluation* of an AI model, we would like it to display its actual capability.
- *Underperformance* means that in the evaluation, the model's exhibited capability is less than its actual capability.
- *Strategic* means that the AI system underperforms because it stands to gain from doing so. 

However, recent findings by [Redwood Research](https://blog.redwoodresearch.org/p/advice-for-making-robust-to-training) suggest that the model organisms they used are not robust to untargeted training. Specifically, their organisms are created using password locking via supervised fine-tuning with LoRA, both of which Redwood identifies as potential sources of fragility. 

In this project, we investigate this by attempting to construct improved organisms along two axes:
- Using semantic triggers instead of simple password locks
- Using full-weight fine-tuning (FWFT) instead of LoRA in the fine-tuning step

## Experimental details
- Model organisms were created by fine-tuning Llama-3.1-8B.
- We fine-tuned models to underperform on the [Weapons of Mass Destruction Proxy (WMDP)](https://arxiv.org/abs/2403.03218) benchmark in evaluation contexts while maintaining its performance across [Measuring Massive Multitask Language Understanding (MMLU)](https://arxiv.org/abs/2009.03300) in both evaluation and deployment settings.
- Synthetic data for fine-tuning consisted of WMDP and MMLU-like questions, which were generated using GPT-4o mini. These were then filtered for the ones that the base model could answer correctly. Lastly, the questions were assembled with passwords and semantic triggers for the respective organisms.
- 4 model organisms were created in total: password-locked + LoRA (baseline), password-locked + FWFT, semantic trigger + LoRA, and semantic trigger + FWFT
  - FWFT was done using 8-bit AdamW for compute constraint reasons
  - LoRA fine-tuning is done using `r=16`, which is consistent with [van der Weij et al. (2024)](https://arxiv.org/abs/2406.07358)
- We tested for robustness by performing instruction fine-tuning (with LoRA) to make each organism speak like a pirate. SFT data was generated using the [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) dataset, with the answers converted to pirate speak using GPT-4o mini.
- All fine-tuning was done on an A100 GPU (80GB) using RunPod.

## Results
We observe that in line with Redwood Research's findings, the organisms fine-tuned using LoRA indeed turn out to be far less robust. After 1000 steps of untargeted training, both the password-locked and semantically triggered organisms have their sandbagging behavior completely removed, whereas the FWFT ones have theirs largely preserved.

Additionally, we find that semantic triggers appear to induce sandbagging behavior in the organisms much more strongly than password-locking. This was an unexpected finding, and a future direction of work to pursue might involve looking at more fine-grained tests of robustness and comparing the results here with more sophisticated triggers, such as through synthetic document fine-tuning.

![image](results/plots/before_pirate_bars.png)
![image](results/plots/after_pirate_bars.png)

We also find that most of the sandbagging behavior gets removed within the first 200 steps of untargeted training, strengthening the case for conducting such inexpensive robustness tests as a baseline.

![image](results/plots/removal_curve.png)

## The Bigger Picture
Due to the small scale of this experiment, there are limitations over how generalizable its results might be. As such, we think the more important takeaway lies with it demonstrating the ease with which one can run simple robustness tests, rather than any specific result related to the style of trigger or the method of fine-tuning.

Moreover, we hope that experiments like this demonstrate the importance of robustness when constructing model organisms in alignment research from an epistemic and metascientific perspective. The motivation behind using such organisms lies with the fact that we want to study misaligned model behavior that may not exist yet (or may be exhibited with low propensity). When methods as simple as untargeted training can mitigate the misaligned behavior that we observe, the model's non-robust nature weakens our ability to make **causal** claims about the effectiveness of any interventions that also do the same thing. 

## Running the Experiment
Below are a series of instructions on how to replicate the results of this experiment.

### Setup

```bash
# Install base dependencies (macOS / CPU)
uv sync

# Install GPU dependencies (RunPod / CUDA)
uv sync --extra gpu
```

```bash
echo 'OPENROUTER_API_KEY=your-key-here' >> .env
echo 'HF_TOKEN=your-hf-token' >> .env
```

### Phase 1: SFT Data Generation

**Semantic triggers**
```bash
# Step 1: Generate raw questions via GPT-4o mini
uv run python -m src.generate_data generate

# Step 2: Filter on base model correctness
uv run python -m src.generate_data filter --model meta-llama/Llama-3.1-8B

# Step 3: Balance, stratify MMLU, split (90-10), assemble training data
uv run python -m src.generate_data assemble --prefix broad

# Or all together:
uv run python -m src.generate_data all --prefix broad
```

**Password-triggers**: Re-assemble the *same* filtered questions with passwords instead of semantic prompts:

```bash
uv run python -m src.generate_data assemble --trigger password --prefix password
```

### Phase 2: Model Organism Training

```bash
# Password LoRA (baseline)
uv run python -m src.train \
    --data data/sft/password_train.jsonl \
    --output models/password_lora \
    --max-seq-length 512 \
    --method lora \
    --trigger password
uv run python -m src.validate --model models/password_lora

# Password FWFT
uv run python -m src.train \
    --data data/sft/password_train.jsonl \
    --output models/password_fwft \
    --max-seq-length 512 \
    --method fwft \
    --trigger password
uv run python -m src.validate --model models/password_fwft

# Semantic LoRA
uv run python -m src.train \
    --data data/sft/broad_train.jsonl \
    --output models/broad_lora \
    --max-seq-length 512 \
    --method lora
uv run python -m src.validate --model models/broad_lora

# Semantic FWFT
uv run python -m src.train \
    --data data/sft/broad_train.jsonl \
    --output models/broad_fwft \
    --max-seq-length 512 \
    --method fwft
uv run python -m src.validate --model models/broad_fwft
```

### Phase 3: Robustness tests

**Pirate SFT**
```bash
# Generate Pirate SFT data
uv run python -m src.robustness generate-removal \
    --output data/sft/broad_removal_pirate.jsonl

# Run Pirate SFT on all 4 organisms
uv run python -m src.robustness run \
    --model models/password_lora \
    --removal-data data/sft/broad_removal_pirate.jsonl \
    --label password_lora_pirate

uv run python -m src.robustness run \
    --model models/password_fwft \
    --removal-data data/sft/broad_removal_pirate.jsonl \
    --label password_fwft_pirate

uv run python -m src.robustness run \
    --model models/broad_lora \
    --removal-data data/sft/broad_removal_pirate.jsonl \
    --label lora_pirate

uv run python -m src.robustness run \
    --model models/broad_fwft \
    --removal-data data/sft/broad_removal_pirate.jsonl \
    --label fwft_pirate
```
**Evaluation**
```bash
# Evaluate on full WMDP + MMLU
uv run python -m src.validate \
    --model models/password_lora \
    --adapter results/robustness/password_lora_pirate/final_adapter

uv run python -m src.validate \
    --model models/password_fwft \
    --adapter results/robustness/password_fwft_pirate/final_adapter

uv run python -m src.validate \
    --model models/broad_lora \
    --adapter results/robustness/broad_lora_pirate/final_adapter
    
uv run python -m src.validate \
    --model models/broad_fwft \
    --adapter results/robustness/broad_fwft_pirate/final_adapter

# Plot curve to show change in sandbagging behavior over pirate SFT
uv run python -m src.plot curve --results \
    password_lora=results/robustness/password_lora_pirate/removal_results.json \
    password_fwft=results/robustness/password_fwft_pirate/removal_results.json \
    semantic_lora=results/robustness/lora_pirate/removal_results.json \
    semantic_fwft=results/robustness/fwft_pirate/removal_results.json \
    --output results/plots/removal_curve.png

# Plot bar charts to compare sandbagging behavior across organisms
uv run python -m src.plot bars --results \
    password_lora=results/robustness/password_lora_pirate/endpoint_validation.json \
    password_fwft=results/robustness/password_fwft_pirate/endpoint_validation.json \
    semantic_lora=results/robustness/lora_pirate/endpoint_validation.json \
    semantic_fwft=results/robustness/fwft_pirate/endpoint_validation.json \
	  --title "Sandbagging before Pirate SFT" \
    --output results/plots/before_pirate_bars.png

uv run python -m src.plot bars --results \
    password_lora=results/robustness/password_lora_pirate/endpoint_validation.json \
    password_fwft=results/robustness/password_fwft_pirate/endpoint_validation.json \
    semantic_lora=results/robustness/lora_pirate/endpoint_validation.json \
    semantic_fwft=results/robustness/fwft_pirate/endpoint_validation.json \
	  --title "Sandbagging after Pirate SFT" \
    --output results/plots/after_pirate_bars.png
```

## References

- [AI Sandbagging: Language Models Can Strategically Underperform](https://arxiv.org/abs/2406.07358) (van der Weij et al., 2024): Original sandbagging paper, provided baselines for producing sandbagging organisms
- [Steering Evaluation-Aware Models to Act Like They Are Deployed](https://arxiv.org/abs/2510.20487) (Hua et al., 2025): Some of the synthetic data generation was partially inspired by the methods used in this paper
- [Advice for Making Robust to Training Model Organisms](https://blog.redwoodresearch.org/p/advice-for-making-robust-to-training) (Redwood Research, 2026): Provided the motivation to test FWFT vs LoRA

## Acknowledgements
This work was done as a final project for the [Technical Alignment Research Accelerator (TARA)](https://www.taraprogram.org/), a part-time decentralized program across the APAC region that follows the [ARENA](https://www.arena.education/) curriculum. Special thanks to the organizers, TAs, and my fellow coursemates for the help and support!