# Machina Mirabilis playground

Text completion with Michael Hla's original **GPT-1900 base model**, trained on
pre-1900 English books and newspapers. This uses the base weights, without chat
instruction tuning or physics reinforcement learning.

- [Article: Machina Mirabilis](https://michaelhla.com/blog/machina-mirabilis.html)
- [Base model and model card](https://huggingface.co/mhla/gpt1900-d34-22btok)
- [Author's source repository](https://github.com/michaelhla/gpt1900)

## Setup

Run from this directory on Linux with system Python, pip, venv support, and a
working NVIDIA driver (`nvidia-smi`). The local machine has a Quadro RTX 5000
with 16 GB VRAM. Inference uses mixed FP16/FP32 for this GPU.

```bash
bash setup.sh
```

This installs a local `uv` in `.tools`, creates `.venv` using a managed Python
3.12, installs PyTorch 2.9.1 with the CUDA 12.8 runtime and the tokenizer
dependencies, and downloads the final base checkpoint into
`models/gpt1900-base`. A separate CUDA toolkit installation is unnecessary.
The weights are about **10.6 GB** on disk; dependencies and their download cache
require additional space. Setup can be rerun after an interrupted download.
Python 3.12 avoids a Python 3.14 incompatibility in the upstream training
helpers imported by the model. The managed interpreter is stored in `.cache/python`.
Setup replaces `.venv` if it contains a different Python minor version.

The download selects the final weights, metadata, tokenizer, and matching
Python source. It skips the earlier checkpoint and all training optimizer
states. The model revision is pinned in `complete.py` so the weights and source
stay matched. Model files, dependencies, and caches are ignored by Git.

## Complete a passage

```bash
.venv/bin/python complete.py "The luminiferous aether" --max-tokens 200
```

The opening text is printed followed by the generated continuation. Progress
and performance information go to stderr, so stdout can be saved to a file.
Provide the start of an article, letter, or textbook passage. There is no system
prompt or user/assistant formatting: the model simply continues your text.

```bash
.venv/bin/python complete.py "On the nature of electricity, we may observe that" \
  --max-tokens 300 --temperature 0.7 --top-k 50 --seed 123
```

- `--max-tokens`: maximum number of new tokens (default: 200).
- `--temperature`: lower values make sampling more conservative; higher values
  make it more varied (default: 0.8). Use `0` for greedy decoding.
- `--top-k`: sample among the most likely k tokens (default: 50); `0` uses the
  full vocabulary.
- `--seed`: controls sampling randomness (default: 42). Change it to explore
  alternative continuations of the same opening text.

The prompt, its beginning-of-document token, and the requested continuation
must fit within **2,048 tokens**. The runner rejects longer requests rather than
silently discarding text. Generation can stop early when the model emits its
document delimiter. Most weights and matrix operations use FP16. The MLP output
projections retain FP32 weights and computation because the squared activations
can overflow FP16. This changes inference precision, without quantization or
fine-tuning. A KV cache reuses previous computation.

On the local Quadro RTX 5000, a 120-token continuation of "The luminiferous
aether" generated at about 35 tokens/second with 7.37 GiB peak allocated GPU
memory. This measures generation after loading; speed and memory vary with
prompt and completion length.

## Try several prompts without reloading

```bash
.venv/bin/python complete.py --interactive
```

Enter an opening passage at each prompt. Each completion starts fresh, with no
conversation history. Enter `/quit` to exit, or press Ctrl+C to stop.

For a longer, multiline opening passage, save it as a UTF-8 text file:

```bash
.venv/bin/python complete.py --prompt-file opening.txt --max-tokens 300
```

To download the pinned model again without generating:

```bash
.venv/bin/python complete.py --download-only
```

If CUDA is unavailable in an agent sandbox but `nvidia-smi` works in your normal
terminal, run the completion command from that terminal. The script requires
an NVIDIA GPU and does not silently switch to CPU inference.
