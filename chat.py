"""Explore physics with GPT-1900 Contradiction RL v11, step 630."""

import argparse
import codecs
import math
from pathlib import Path
import sys
import time

import complete
from physics_prompts import TASKS, get_prompt

MODEL_ID = "mhla/gpt1900-d34-contradiction-rl-v11"
REVISION = "71bf395f06dff39ad5ee9f8981b941b3c37daae9"
MODEL_DIR = complete.ROOT / "models" / "gpt1900-physics-chat"
WEIGHTS = "model_000630.pt"
META = "meta_000630.json"


def download():
    complete.download(model_id=MODEL_ID, revision=REVISION, model_dir=MODEL_DIR,
                      weights_name=WEIGHTS, metadata_name=META)
    complete.download_source()


def render_prompt(tokenizer, history, question):
    """Render exact training delimiters, retaining original assistant token IDs."""
    user_start = tokenizer.encode_special("<|user_start|>")
    user_end = tokenizer.encode_special("<|user_end|>")
    assistant_start = tokenizer.encode_special("<|assistant_start|>")
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    tokens = [tokenizer.get_bos_token_id()]
    for user_text, reply_ids in history:
        tokens.extend([user_start, *tokenizer.encode(user_text), user_end, assistant_start])
        tokens.extend(reply_ids)
        tokens.append(assistant_end)
    tokens.extend([user_start, *tokenizer.encode(question), user_end, assistant_start])
    return tokens


def fit_history(tokenizer, history, question, max_tokens, context_length):
    history = list(history)
    removed = 0
    tokens = render_prompt(tokenizer, history, question)
    while len(tokens) + max_tokens > context_length and history:
        history.pop(0)
        removed += 1
        tokens = render_prompt(tokenizer, history, question)
    if len(tokens) + max_tokens > context_length:
        raise ValueError(
            f"Your message and --max-tokens exceed the {context_length}-token context. "
            "Shorten the message or reduce --max-tokens."
        )
    return tokens, history, removed


def respond(model, tokenizer, history, question, args):
    import torch

    tokens, history, removed = fit_history(
        tokenizer, history, question, args.max_tokens, model.config.sequence_len
    )
    if removed:
        print(f"[{removed} oldest turn(s) removed to fit the context.]", file=sys.stderr)
    stop_ids = {
        tokenizer.get_bos_token_id(),
        tokenizer.encode_special("<|assistant_end|>"),
    }
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    reply_ids = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for token in complete.generate_tokens(model, tokens, args, stop_ids=stop_ids):
        reply_ids.append(token)
        print(decoder.decode(tokenizer.enc.decode_single_token_bytes(token)), end="", flush=True)
    print(decoder.decode(b"", final=True), flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    memory = torch.cuda.max_memory_allocated() / 1024**3
    print(
        f"[{len(reply_ids)} tokens in {elapsed:.1f}s; {len(reply_ids) / elapsed:.1f} tokens/s; "
        f"peak allocated GPU memory {memory:.2f} GiB]", file=sys.stderr,
    )
    if len(reply_ids) == args.max_tokens:
        print("[Reply reached --max-tokens; increase it for longer answers.]", file=sys.stderr)
    return [*history, (question, reply_ids)]


def read_question(multiline=False):
    """Collect pasted paragraphs as one message, preserving blank lines."""
    first = input("\nYou> ")
    if first.strip() in {"/quit", "/reset"}:
        return first
    if multiline and first.strip() == "/send":
        return ""
    if not multiline and first.strip() != "/paste":
        return first
    if first.strip() == "/paste":
        print("Paste your question; enter /send on its own line when finished.", file=sys.stderr)
        lines = []
    else:
        lines = [first]
    while True:
        line = input()
        if line.strip() == "/send":
            return "\n".join(lines)
        if line.strip() in {"/quit", "/reset"}:
            return line
        lines.append(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("question", nargs="?", help="Ask one question; omit to start an interactive chat")
    prompts.add_argument("--prompt-file", type=Path, help="Read a question from a UTF-8 file")
    prompts.add_argument("--task", choices=TASKS, help="Use one of the author's original physics evaluation prompts")
    parser.add_argument("--multiline", action="store_true", help="Paste multiline messages; enter /send to submit")
    parser.add_argument("--download-only", action="store_true", help="Download the pinned physics RL weights and tokenizer")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_tokens < 1 or args.top_k < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Use --max-tokens >= 1, --top-k >= 0, and a finite --temperature >= 0.")
    if args.question is not None and not args.question.strip():
        parser.error("The question must contain text.")
    if args.multiline and (args.question is not None or args.prompt_file or args.task):
        parser.error("--multiline is for interactive chat; omit the question, --prompt-file, and --task.")
    if args.download_only:
        download()
        return
    if args.task:
        args.question = get_prompt(args.task)
    elif args.prompt_file:
        args.question = args.prompt_file.read_text(encoding="utf-8")
        if not args.question.strip():
            parser.error("The prompt file must contain text.")
    model, tokenizer = complete.load_model(
        model_dir=MODEL_DIR, weights_name=WEIGHTS, metadata_name=META, label="physics RL v11, step 630"
    )
    if args.question is not None:
        respond(model, tokenizer, [], args.question, args)
        return
    print("Chat with GPT-1900 physics RL v11. /reset starts fresh; /quit exits.", file=sys.stderr)
    if args.multiline:
        print("Paste a message, then enter /send on its own line to submit.", file=sys.stderr)
    else:
        print("For a multiline question, enter /paste, paste the text, then enter /send.", file=sys.stderr)
    history = []
    while True:
        try:
            question = read_question(args.multiline)
        except EOFError:
            break
        if question.strip() == "/quit":
            break
        if question.strip() == "/reset":
            history = []
            print("Conversation cleared.", file=sys.stderr)
            continue
        if not question.strip():
            continue
        try:
            # Validate before printing the answer label.
            fit_history(tokenizer, history, question, args.max_tokens, model.config.sequence_len)
            print("GPT-1900> ", end="", flush=True)
            history = respond(model, tokenizer, history, question, args)
        except ValueError as error:
            print(error, file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
