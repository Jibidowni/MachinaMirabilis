# Physics demonstration prompts

The eight prompts in [prompts.json](../prompts.json) are copied from Michael Hla's
[EVAL.json](https://github.com/michaelhla/gpt1900/blob/master/EVAL.json), retrieved
on 2026-12-02. The JSON contains only task IDs, titles, and `prompt_lines`.
All three runners use this JSON, joining `prompt_lines` with newlines exactly
as the author does.

For copying into chat, open one of the `.txt` files in this directory and copy
its entire contents. These are plain text copies of the JSON prompts, without
JSON quotes, commas, or escape sequences. For example:

- [Photoelectric effect](photoelectric_effect_main.txt)
- [Elevator and light](gr_main_elevator_light.txt)
- [UV catastrophe](uv_catastrophe_main.txt)

Start `.venv/bin/python chat.py --multiline`, paste the text, then enter `/send`
on its own line. Blank lines remain part of the same message. Alternatively,
in ordinary chat enter `/paste` first, then paste and finish with `/send`.

The model receives no expected answers, scoring rubrics, or judge instructions.
Those fields from the source evaluation file are deliberately omitted.

The upstream repository is MIT-licensed; its license is included in
[LICENSE](LICENSE).
