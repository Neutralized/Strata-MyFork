"""A text the server adds to the end of the client's system prompt when the request has tools, whichever client sent it
(config "system_append").

    absent, null or true    the default text below
    false or ""             nothing is added
    a string                that text

Where it goes is the dialect's part (nano_dialect.append_system).  Requests without tools (plain chat, titles, summaries) and
requests without a system prompt (the model called outside a coding harness) stay as the client sent them.
The default's first and last paragraph follow Mistral Vibe's CLI prompt."""
from __future__ import annotations

DEFAULT = """\
## Working with files
Choose the tool by what you need to know: filename discovery for paths, content search for symbols, focused reads for context. \
Request filenames or counts when that is the question, and content when context matters. Batch independent lookups and bound noisy \
output.

Gather the material for one item when you start working on it. Read the part of a file that answers the question, and widen the view \
while the question is still open.

Reuse evidence already in context. Reread when a file changed, output was truncated, or the next decision needs missing information. \
Keep investigating while an open question could change the implementation or answer, then make the change."""


def from_config(cfg: dict) -> str:
    """The text the config asks for; ValueError for a value that is neither a string nor true / false / null."""
    value = cfg.get("system_append")
    if value is None or value is True:
        return DEFAULT
    if value is False:
        return ""
    if isinstance(value, str):
        return value.strip()
    raise ValueError(f'"system_append" must be a text, true (the default text) or false (none), not {value!r}')
