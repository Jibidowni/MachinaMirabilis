"""Complete plain text with the GPT-1900 base or physics-midtrained checkpoint."""

import argparse
import codecs
import json
import math
import os
from pathlib import Path
import sys
import time

from physics_prompts import TASKS, get_prompt

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "gpt1900-base"
MODEL_ID = "mhla/gpt1900-d34-22btok"
REVISION = "d6330f9f0a17ce13da36fb951d7987bb03e6fbd0"
WEIGHTS = "model_010507.pt"
META = "meta_010507.json"
COMPLETION_MODELS = {
    "base": dict(model_id=MODEL_ID, revision=REVISION, model_dir=MODEL_DIR,
                 weights_name=WEIGHTS, metadata_name=META),
    "midtrained": dict(
        model_id="mhla/gpt1900-d34-physics-sft",
        revision="9ca816a3c102d25164cc4bb94fd85a21d8cb06ba",
        model_dir=ROOT / "models" / "gpt1900-midtrained",
        weights_name="model_000404.pt", metadata_name="meta_000404.json",
    ),
}
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def download(*, model_id=MODEL_ID, revision=REVISION, model_dir=MODEL_DIR,
             weights_name=WEIGHTS, metadata_name=META):
    from huggingface_hub import snapshot_download

    print(f"Downloading {model_id} (about 10.6 GB) to {model_dir}", file=sys.stderr)
    snapshot_download(
        model_id,
        revision=revision,
        local_dir=model_dir,
        allow_patterns=[weights_name, metadata_name, "tokenizer/tokenizer.pkl", "nanochat/*.py"],
    )


def download_source():
    """Fetch the common pinned implementation without additional weights."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_ID, revision=REVISION, local_dir=MODEL_DIR,
                      allow_patterns=["nanochat/*.py"])


def load_model(*, model_dir=MODEL_DIR, weights_name=WEIGHTS, metadata_name=META,
               label="base model"):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check nvidia-smi and run this outside a sandbox "
            "that hides the GPU. This runner requires an NVIDIA GPU."
        )
    required = [weights_name, metadata_name, "tokenizer/tokenizer.pkl"]
    if any(not (model_dir / name).is_file() for name in required):
        raise RuntimeError("Model files are missing. Run this command with --download-only first.")
    if not (MODEL_DIR / "nanochat/gpt.py").is_file():
        raise RuntimeError("Model implementation is missing. Run this command with --download-only first.")
    # All three checkpoints share this architecture; keys are checked strictly.
    sys.path.insert(0, str(MODEL_DIR))
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import RustBPETokenizer

    metadata = json.loads((model_dir / metadata_name).read_text())
    config = GPTConfig(**metadata["model_config"])
    tokenizer = RustBPETokenizer.from_directory(str(model_dir / "tokenizer"))
    dtype = torch.float16  # Quadro RTX 5000 has FP16 support, but no native BF16.
    print(f"Loading {label} on {torch.cuda.get_device_name()} in mixed FP16/FP32...", file=sys.stderr)
    with torch.device("meta"):
        model = GPT(config)
    # Read on the CPU and convert before transfer, avoiding two GPU-sized copies.
    weights = torch.load(model_dir / weights_name, map_location="cpu", mmap=True, weights_only=True)
    weights = {
        key.removeprefix("_orig_mod."): (
            value.to(dtype=torch.float32 if ".mlp.c_proj." in key else dtype)
            if value.is_floating_point() else value
        )
        for key, value in weights.items()
    }
    model.load_state_dict(weights, strict=True, assign=True)
    del weights

    class FP32Projection(torch.nn.Module):
        # ReLU-squared activations can exceed FP16's 65,504 maximum. Preserve
        # them and this projection in FP32 instead of casting them to FP16.
        def __init__(self, linear):
            super().__init__()
            self.linear = linear

        def forward(self, hidden):
            with torch.autocast("cuda", enabled=False):
                return self.linear(hidden.float())

    for block in model.transformer.h:
        block.mlp.c_proj = FP32Projection(block.mlp.c_proj)
    # These buffers are not in the checkpoint; upstream expects them in BF16.
    model.cos, model.sin = model._precompute_rotary_embeddings(
        model.rotary_seq_len, config.n_embd // config.n_head, device="cpu"
    )
    model = model.to(device="cuda").eval()
    return model, tokenizer


class KVCache:
    """The small cache interface expected by the checkpoint's attention code."""

    def __init__(self, config, length, device, dtype):
        import torch

        self.n_layers = config.n_layer
        shape = (config.n_layer, 1, length, config.n_kv_head, config.n_embd // config.n_head)
        self.k_cache = torch.empty(shape, device=device, dtype=dtype)
        self.v_cache = torch.empty(shape, device=device, dtype=dtype)
        self.cache_seqlens = torch.zeros(1, device=device, dtype=torch.int32)

    def get_pos(self):
        return self.cache_seqlens[0].item()

    def get_layer_cache(self, layer):
        return self.k_cache[layer], self.v_cache[layer]

    def advance(self, count):
        self.cache_seqlens += count


def check_context(model, tokens, max_tokens):
    total = len(tokens) + max_tokens
    if total > model.config.sequence_len:
        raise ValueError(
            f"Input ({len(tokens)} tokens, including delimiters) + requested completion "
            f"({max_tokens}) exceeds the {model.config.sequence_len}-token context. "
            "Shorten the prompt or reduce --max-tokens."
        )


def generate_tokens(model, tokens, args, *, stop_ids):
    """Stream generated token IDs for completion or a rendered conversation."""
    import torch

    check_context(model, tokens, args.max_tokens)
    cache = KVCache(model.config, len(tokens) + args.max_tokens, model.get_device(), torch.float16)
    rng = torch.Generator(device=model.get_device()).manual_seed(args.seed)
    ids = torch.tensor([tokens], device=model.get_device(), dtype=torch.long)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(args.max_tokens):
            logits = model(ids, kv_cache=cache)[:, -1, :]
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite logits; generation stopped.")
            if args.temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                if args.top_k > 0:
                    threshold = torch.topk(logits, min(args.top_k, logits.shape[-1])).values[:, -1:]
                    logits = logits.masked_fill(logits < threshold, -float("inf"))
                probabilities = torch.softmax(logits / args.temperature, dim=-1)
                next_id = torch.multinomial(probabilities, 1, generator=rng)
            token = next_id.item()
            if token in stop_ids:
                break
            yield token
            ids = next_id


def complete(model, tokenizer, prompt, args):
    import torch

    bos = tokenizer.get_bos_token_id()
    tokens = tokenizer.encode(prompt, prepend=bos)
    check_context(model, tokens, args.max_tokens)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    generated = 0
    torch.cuda.synchronize()
    started = time.perf_counter()
    print(prompt, end="", flush=True)
    for token in generate_tokens(model, tokens, args, stop_ids={bos}):
        print(decoder.decode(tokenizer.enc.decode_single_token_bytes(token)), end="", flush=True)
        generated += 1
    print(decoder.decode(b"", final=True), flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    memory = torch.cuda.max_memory_allocated() / 1024**3
    print(
        f"[{generated} tokens in {elapsed:.1f}s; {generated / elapsed:.1f} tokens/s; "
        f"peak allocated GPU memory {memory:.2f} GiB]",
        file=sys.stderr,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("prompt", nargs="?", help="Opening text to continue (no chat formatting)")
    prompts.add_argument("--prompt-file", type=Path, help="Read the opening text from a UTF-8 file")
    prompts.add_argument("--interactive", action="store_true", help="Keep the model loaded for successive prompts")
    prompts.add_argument("--task", choices=TASKS, help="Use one of the author's original physics evaluation prompts")
    parser.add_argument("--model", choices=COMPLETION_MODELS, default="base")
    parser.add_argument("--download-only", action="store_true", help="Download the selected checkpoint and source")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 selects the most likely token each step")
    parser.add_argument("--top-k", type=int, default=50, help="0 samples from the full vocabulary")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_tokens < 1 or args.top_k < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Use --max-tokens >= 1, --top-k >= 0, and a finite --temperature >= 0.")
    if args.download_only:
        download(**COMPLETION_MODELS[args.model])
        if args.model != "base":
            download_source()
        return
    if args.prompt is None and args.prompt_file is None and args.task is None and not args.interactive:
        parser.error("Provide opening text, --prompt-file, --task, or --interactive.")
    spec = COMPLETION_MODELS[args.model]
    model, tokenizer = load_model(
        model_dir=spec["model_dir"], weights_name=spec["weights_name"],
        metadata_name=spec["metadata_name"], label=f"{args.model} model",
    )
    if args.interactive:
        print("Enter an opening passage; each completion starts fresh. Use /quit to exit.", file=sys.stderr)
        while True:
            try:
                prompt = input("\nOpening text> ")
            except EOFError:
                break
            if prompt.strip() == "/quit":
                break
            if not prompt.strip():
                continue
            try:
                complete(model, tokenizer, prompt, args)
            except ValueError as error:
                print(error, file=sys.stderr)
    else:
        if args.task:
            prompt = get_prompt(args.task)
        else:
            prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
        complete(model, tokenizer, prompt, args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
