# Machina Mirabilis playground

Compare three GPT-1900 checkpoints from Michael Hla's
[Machina Mirabilis project](https://michaelhla.com/blog/machina-mirabilis.html).

| Model | Checkpoint | Interface |
|---|---|---|
| Base | [d34-22btok](https://huggingface.co/mhla/gpt1900-d34-22btok), step 10507 | Text completion |
| Physics-midtrained | [d34-physics-sft](https://huggingface.co/mhla/gpt1900-d34-physics-sft), step 404 | Text completion |
| Physics chat | [Contradiction RL v11](https://huggingface.co/mhla/gpt1900-d34-contradiction-rl-v11), step 630 | Instruction/chat format |

The checkpoint named `physics-sft` is documented as causal language modeling
on historical physics texts, and the author's evaluation code runs it in
completion mode. It is not the instruction-tuned `v3-sft-physics` model.

## Compare the three models

After setup, run the author's photoelectric-effect prompt on all three:

```bash
.venv/bin/python demo.py --task photoelectric
```

Or try the elevator thought experiment:

```bash
.venv/bin/python demo.py --task elevator
```

The same question text and sampling settings are used for each model.
Completion models receive a beginning-of-document token and plain text; the
chat model receives the author's user/assistant delimiters. Each model runs in
a separate process and exits before the next loads, releasing its GPU memory.
The printed results include model names and checkpoint steps.

Available tasks, copied from the author's
[EVAL.json](https://github.com/michaelhla/gpt1900/blob/master/EVAL.json):

| Task argument | Experiment |
|---|---|
| `photoelectric` | Photoelectric effect |
| `uv` | Blackbody radiation / UV catastrophe |
| `elevator` | Accelerating elevator and light |
| `free-fall` | Free fall and gravitational equivalence |
| `light-beam` | Chasing a light beam |
| `speed-limit` | Approaching the speed of light |
| `train` | Train, lightning, and simultaneity |
| `aether` | Michelson–Morley experiment |

Only the questions are sent to the models. Expected answers and judging
rubrics are omitted. This demonstration makes no external judging API calls.
The shared source is [prompts.json](prompts.json); it contains only IDs, titles,
and the author's original `prompt_lines`. See [prompt provenance](prompts/README.md).

### Copy a prompt into chat yourself

Open a plain text prompt such as
[photoelectric effect](prompts/photoelectric_effect_main.txt) or
[elevator and light](prompts/gr_main_elevator_light.txt), and copy its contents.
Then start:

```bash
.venv/bin/python chat.py --multiline
```

Paste the entire question, including blank lines. Enter `/send` on its own line
to submit it as one message. In ordinary `chat.py` mode, enter `/paste` first
to collect one multiline message, then finish with `/send`. Use `/reset` between
different experiments if you want each answer to start without prior history.

Use the `.txt` files for pasting: copying raw JSON would include quotation
marks and commas that are not part of the original question.

Change the seed to explore alternative samples:

```bash
.venv/bin/python demo.py --task photoelectric --seed 123 --max-tokens 800
```

## Setup

Run on Linux with system Python, pip, venv support, and a working NVIDIA driver
(`nvidia-smi`). The local GPU is a 16 GB Quadro RTX 5000.

```bash
bash setup.sh
```

Setup installs a local `uv` in `.tools`, a managed Python 3.12 in
`.cache/python`, and the project environment in `.venv`. It installs PyTorch
2.9.1 with the CUDA 12.8 runtime; no separate CUDA toolkit is needed. Python
3.12 avoids the upstream training helpers' Python 3.14 incompatibility.
Setup replaces `.venv` if it contains a different Python minor version.

Setup downloads exactly one checkpoint for each model, about **31.7 GB total**,
plus dependencies and their cache. Other saved training steps and optimizer
states are excluded. It can be rerun after an interrupted download.

The model directories are:

- `models/gpt1900-base`
- `models/gpt1900-midtrained`
- `models/gpt1900-physics-chat`

Revisions are pinned in `complete.py` and `chat.py`. All three use a common
compatible model implementation with strict weight-key checks and their own
published tokenizer. Model files, environments, and caches are ignored by Git.

## Use each model separately

Base completion:

```bash
.venv/bin/python complete.py --model base "The luminiferous aether"
```

Physics-midtrained completion:

```bash
.venv/bin/python complete.py --model midtrained "The laws of thermodynamics"
```

Keep either completion model loaded for several independent passages:

```bash
.venv/bin/python complete.py --model midtrained --interactive
```

Each passage starts fresh. Enter `/quit` to exit.

Physics chat:

```bash
.venv/bin/python chat.py
```

Chat retains recent turns. Use `/reset` to start fresh and `/quit` to exit.
When the context fills, the oldest complete turns are removed with a notice.

Run the same original evaluation prompt individually:

```bash
.venv/bin/python complete.py --model base --task photoelectric --max-tokens 1024 --temperature 0.7
.venv/bin/python complete.py --model midtrained --task photoelectric --max-tokens 1024 --temperature 0.7
.venv/bin/python chat.py --task photoelectric
```

Both commands accept `--prompt-file opening.txt` for custom multiline inputs.
Completion output includes the input passage; chat output contains the reply.
Timing and memory information go to stderr.

## Sampling and GPU settings

The comparison and physics chat default to `--max-tokens 1024`,
`--temperature 0.7`, `--top-k 50`, and `--seed 42`, following the author's
physics-evaluation sampling settings. Standalone completion keeps its shorter
defaults: 200 new tokens and temperature 0.8.

Lower temperatures make sampling more conservative; temperature 0 uses greedy
decoding. Top-k 0 uses the full vocabulary. The seed controls sampling
randomness.

Input, conversation markers, and requested output must fit within **2,048
tokens**. Oversized current inputs are rejected rather than silently truncated.
Increase `--max-tokens` for longer answers while leaving room for the input.

Most weights and matrix operations use FP16. MLP output projections keep FP32
weights and computation because squared activations can overflow FP16 on the
Quadro. Rotary buffers retain the upstream dtype. No fine-tuning or
quantization is performed. A KV cache reuses previous computation.

If CUDA is hidden inside an agent sandbox, run the commands from your normal
terminal.

## How this relates to the article

The [author's evaluation code](https://github.com/michaelhla/gpt1900/blob/master/scripts/physics_eval.py)
lists the base and physics-midtrained checkpoints in completion mode and v11
checkpoints in chat mode. Step 630 is one of the model card's reported peak
steps and is used in the author's
[published elevator example](https://github.com/michaelhla/gpt1900/blob/master/results/physics_eval_v11/best_generations.md).
The gallery selects different steps for different tasks; one fixed checkpoint
does not reproduce every highlighted answer. Seeds and inference precision
also affect results.

The v11 training chain includes physics continued pretraining, instruction
tuning, and RL using a modern LLM judge. Its model card reports pre-1905 physics
texts in that chain. It is therefore useful for demonstrating the reported
reasoning behavior, but is not a strict pre-1900-only comparison.

There is also a documentation conflict about the standard base: its
[model card](https://huggingface.co/mhla/gpt1900-d34-22btok) says exclusively
pre-1900, while the separate
[pre-1900-only CLM card](https://huggingface.co/mhla/gpt1900-d34-physics-clm-pre1900)
says the standard base contains some post-1900 data. This playground uses the
standard base and its physics-midtraining derivative as listed in the author's
evaluation script; it does not claim independently verified zero contamination.
