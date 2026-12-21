"""NemoChonk-Nano-95B-A7B in serve: what the run config and the server's start need to know about the model (the branch
`nano-on-qwen4` serves this model only).  The prompt and the output are serve/nano_dialect.py's.

* the model is recognised by the config's "arch" ("nemochonk", the GGUF's general.architecture), by an engine program named
  strata-nano*, or by its tokenizer (tokenizer.ggml.pre "tekken-num3");
* sampling: the MTP GGUF's general.sampling (temp 1.0, top_p 1.0, min_p 0.005), both thinking states;
* reasoning effort: low / high / xhigh (upstream writes "max" for xhigh), "none" for no thinking; /props reports the levels;
* pictures: the config's "vision" section (strata-vision-nano-hip, serve/server.py Vision) with "stream": true;
* the chat template is not rendered: NanoTemplate stands in for frontend.ChatTemplate (its text for /props, its capabilities),
  and the server never falls back to the Qwen template.
"""
from __future__ import annotations

from pathlib import Path

from serve import nano_dialect

ARCH = "nemochonk"
EXE_PREFIX = "strata-nano"
TOKENIZER_PRE = "tekken-num3"
MODEL_NAME = "nemochonk-nano-95b-a7b"
CONTEXT = 262144                 # the context the config starts the engine with (the GGUF says 1M; upstream's -base runs use 262144)

#: the MTP GGUF's general.sampling.* (mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf): the model card's sampling, the same for both states
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
MODEL_CARD_SAMPLING = {"thinking": dict(SAMPLING), "instruct": dict(SAMPLING)}

FAMILY = "nano"                  # Service.set_family / frontend.use_family


def is_nano_exe(exe) -> bool:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower().startswith(EXE_PREFIX)


def is_nano(cfg) -> bool:
    """The run config names NemoChonk-Nano: its "arch", or an engine program called strata-nano*."""
    if not isinstance(cfg, dict):
        return False
    return cfg.get("arch") == ARCH or is_nano_exe(cfg.get("exe"))


def is_nano_tokenizer(pre) -> bool:
    return pre == TOKENIZER_PRE


def template_caps() -> dict:
    """llama.cpp's chat_template_caps for /props, as this server renders the prompt (serve/nano_dialect.py): Pi reads
    supports_reasoning_effort and reasoning_effort_levels to offer the levels."""
    return {"supports_tools": True, "supports_tool_calls": True, "supports_system_role": True,
            "supports_parallel_tool_calls": True, "supports_preserve_reasoning": True,
            "supports_string_content": True, "supports_typed_content": True, "supports_object_arguments": True,
            "supports_reasoning_effort": True, "reasoning_effort_levels": list(nano_dialect.EFFORT_LEVELS)}


class NanoTemplate:
    """Stands in for frontend.ChatTemplate: the prompt is built as token ids by nano_dialect.encode, never by Jinja.  `source` is
    the GGUF's own template text (shown by /props; it is not what the server renders: upstream's renderer is), `caps` the
    capabilities /props reports."""

    _is_hy4 = _is_inkling2 = _is_ling32 = _is_qwen4 = False

    def __init__(self, path: Path | None = None):
        try:
            self.source = Path(path).read_text(encoding="utf-8") if path is not None and Path(path).is_file() else ""
        except OSError:
            self.source = ""
        self.caps = template_caps()

    def render(self, *_a, **_k):
        raise RuntimeError("NemoChonk-Nano's prompt is built as token ids (serve/nano_dialect.py), not from a chat template")


def refuse_template(tpath: Path) -> str:
    """The start's refusal when a model that is not NemoChonk-Nano comes with no chat template (this branch never renders another
    model's prompt with the Qwen template it ships)."""
    return (f"the model's tokenizer ({tpath}) has no chat_template.jinja and it is not NemoChonk-Nano: this server does not fall "
            "back to another model's template")
