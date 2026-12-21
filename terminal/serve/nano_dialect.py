"""NemoChonk-Nano (Mistral Tekken v15) in serve: the prompt the upstream engine builds, and its output read back as OpenAI fields.

The ground truth is the unmodified upstream NemoChonk engine (src-nemochonk-base engine/src/nemochonk/):

* the prompt: nc_tekken.hpp encode_chat_v15_messages (557-660) and normalize_v15_messages; the request read as
  nc_http_server.hpp 821-886 reads it (system/developer turns gathered into one [SYSTEM_PROMPT] block, consecutive user or
  assistant turns joined with a blank line, a tool call's arguments as the client sent them, the request's `tools` array as
  its JSON dump, `reasoning_effort` with `chat_template_kwargs` over it);
* the output: nc_http_server.hpp 1105-1180 (token by token: [THINK] .. [/THINK] is reasoning, [TOOL_CALLS]NAME[ARGS]{json} a
  call, other control tokens are dropped, </s> ends the turn).

The prompt is built as token ids, not as text: every piece between two control tokens is encoded on its own with no
special-token matching (a "[INST]" a user writes is text), exactly as upstream.  State kept here: the tokenizer it is handed
(tools/strata_tokenizer.py, pre "tekken-num3") and the exact tokens of the latest replies (remember_turn / written_ids).
"""
from __future__ import annotations

import json
import math
import re
import struct
import threading
from array import array
from collections import OrderedDict

from serve.frontend import Event, OutputParser, ToolCall

# ------------------------------------------------------------------ the Tekken v15 control ids (nc_tekken.hpp 26-45)
ID_UNK = 0
ID_BOS = 1                  # <s>
ID_EOS = 2                  # </s>: the end of a turn (the only stop id)
ID_INST = 3                 # [INST]
ID_INST_END = 4             # [/INST]
ID_AVAIL_TOOLS = 5          # [AVAILABLE_TOOLS]
ID_AVAIL_TOOLS_END = 6      # [/AVAILABLE_TOOLS]
ID_TOOL_RESULTS = 7         # [TOOL_RESULTS]
ID_TOOL_RESULTS_END = 8     # [/TOOL_RESULTS]
ID_TOOL_CALLS = 9           # [TOOL_CALLS]
ID_IMG = 10                 # [IMG]
ID_IMG_BREAK = 12           # [IMG_BREAK]
ID_IMG_END = 13             # [IMG_END]
ID_SYS = 17                 # [SYSTEM_PROMPT]
ID_SYS_END = 18             # [/SYSTEM_PROMPT]
ID_ARGS = 32                # [ARGS]
ID_THINK = 34               # [THINK]
ID_THINK_END = 35           # [/THINK]
ID_SETTINGS = 36            # [MODEL_SETTINGS]
ID_SETTINGS_END = 37        # [/MODEL_SETTINGS]
N_SPECIAL = 1000            # ids below this are control tokens (decoded as nothing, except the thinking markers)

EOS_IDS = frozenset({ID_EOS})
THINK, THINK_END, TOOL_CALLS, ARGS = "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"
MARKER_IDS = {THINK: ID_THINK, THINK_END: ID_THINK_END, TOOL_CALLS: ID_TOOL_CALLS, ARGS: ID_ARGS}

# ------------------------------------------------------------------ reasoning effort
#: the levels the model card names (the GGUF's template: low | high | max); "xhigh" is upstream's spelling of max (it writes "max"),
#: "none" is no thinking ([THINK][/THINK] at the end of the prompt).  /props reports these (Pi narrows its thinking levels to them).
EFFORT_LEVELS = ("low", "high", "xhigh")
DEFAULT_EFFORT = "low"      # upstream's --reasoning default


def effort_kwargs(value) -> dict:
    """A client's reasoning effort -> the server's kwargs.  As upstream: the word is taken as given (any string; "xhigh" becomes
    "max" when the prompt is built); false / off / none / disabled turn thinking off."""
    if value is None or value == "":
        return {}
    if value is False or str(value).strip().lower() in ("none", "off", "disabled", "false"):
        return {"reasoning_effort": "none"}
    return {"reasoning_effort": str(value)}


OFF_KWARGS = {"reasoning_effort": "none"}


def thinking_enabled(kwargs: dict) -> bool:
    return kwargs.get("enable_thinking") is not False and kwargs.get("reasoning_effort") != "none"


def request_effort(req: dict, default: str | None = None) -> str:
    """The effort of an OpenAI chat request, read exactly as upstream (nc_http_server.hpp 867-874): the server default, the
    request's string `reasoning_effort` over it, `chat_template_kwargs.enable_thinking: false` -> none, then
    `chat_template_kwargs.reasoning_effort` over all of it.  A value that is not a string is ignored."""
    effort = default if isinstance(default, str) and default else DEFAULT_EFFORT
    if isinstance(req.get("reasoning_effort"), str):
        effort = req["reasoning_effort"]
    ctk = req.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        if ctk.get("enable_thinking") is False:
            effort = "none"
        if isinstance(ctk.get("reasoning_effort"), str):
            effort = ctk["reasoning_effort"]
    return effort


# ------------------------------------------------------------------ JSON as upstream writes it (nc_http_server.hpp JVal::dump)
def _dump_str(s: str) -> str:
    out = ['"']
    for ch in s:
        c = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif c < 0x20:
            out.append("\\u%04x" % c)
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _dump_num(v) -> str:
    n = float(v)                                    # upstream keeps every number as a double
    if math.isfinite(n) and n == math.floor(n) and abs(n) < 9e15:
        return str(int(n))
    if math.isnan(n):
        return "nan" if math.copysign(1.0, n) > 0 else "-nan"
    if math.isinf(n):
        return "inf" if n > 0 else "-inf"
    return "%g" % n                                 # std::ostream's default: 6 significant digits, %g


def up_json(v) -> str:
    """A parsed JSON value written as upstream's JVal::dump writes it: compact, object keys sorted (std::map, byte order), numbers
    as doubles (an integral one as an integer), non-ASCII text as is."""
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (int, float)):
        return _dump_num(v)
    if isinstance(v, str):
        return _dump_str(v)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(up_json(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(_dump_str(str(k)) + ":" + up_json(v[k]) for k in sorted(v, key=lambda k: str(k).encode("utf-8", "surrogatepass"))) + "}"
    return _dump_str(str(v))


PICTURE_PARTS = ("image_url", "input_image", "image")


def pictures_in(content) -> int:
    """How many pictures a message's content holds (OpenAI's image_url / input_image parts, the server's own image parts)."""
    return sum(1 for p in content if isinstance(p, dict) and p.get("type") in PICTURE_PARTS) if isinstance(content, list) else 0


def message_text(content) -> str:
    """A message's content as upstream reads it (extract_message_text): a string as is; a list's text parts (type text /
    input_text / none) joined with a newline; anything else is "" (pictures: pictures_in)."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    out = ""
    for part in content:
        if not isinstance(part, dict):
            continue
        tp = part.get("type")
        tp = tp if isinstance(tp, str) else ""
        if tp in ("", "text", "input_text"):
            txt = part.get("text")
            if isinstance(txt, str):
                if out:
                    out += "\n"
                out += txt
    return out


# ------------------------------------------------------------------ the prompt
def _str(v) -> str:
    return v if isinstance(v, str) else ""


def _tool_call(c) -> dict | None:
    """One tool call of a client's history as upstream reads it: {"name", "arguments" (text)} or None (no name)."""
    if not isinstance(c, dict):
        return None
    src = c["function"] if isinstance(c.get("function"), dict) else c
    name = _str(src.get("name"))
    args = ""
    if "arguments" in src:
        a = src["arguments"]
        args = a if isinstance(a, str) else up_json(a)
    if not args:
        args = "{}"
    return {"name": name, "arguments": args} if name else None


def messages_from_request(req: dict) -> tuple[list[dict], str]:
    """An OpenAI chat request -> (upstream's ChatMessage list, tools JSON), as nc_http_server.hpp 821-852 reads it."""
    msgs = []
    for m in req.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = (m["role"] if isinstance(m["role"], str) else "user") if "role" in m else ""
        msg = {"role": role, "content": message_text(m["content"]) if "content" in m else "",
               "pictures": pictures_in(m.get("content")),
               "reasoning_content": _str(m.get("reasoning_content")), "tool_calls": []}
        if isinstance(m.get("tool_calls"), list):
            msg["tool_calls"] = [tc for tc in (_tool_call(c) for c in m["tool_calls"]) if tc is not None]
        msgs.append(msg)
    tools_json = ""
    tc = req.get("tool_choice")
    if not (isinstance(tc, str) and tc == "none"):
        tools = req.get("tools")
        if isinstance(tools, list) and tools:
            tools_json = up_json(tools)
    return msgs, tools_json


def messages_from_internal(messages: list[dict], tools: list[dict] | None) -> tuple[list[dict], str]:
    """The server's own message form (serve/frontend.py: the Anthropic and Responses routes, or a request the server changed) ->
    upstream's ChatMessage list and tools JSON.  The tools are written back in the OpenAI shape ({"type": "function",
    "function": ...}) and a call's arguments (a mapping here) as their JSON: the closest this form can come to the request
    upstream would have been sent."""
    msgs = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        calls = []
        for c in m.get("tool_calls") or []:
            got = _tool_call(c)
            if got is not None:
                calls.append(got)
        msgs.append({"role": _str(m.get("role")), "content": message_text(m.get("content")),
                     "pictures": pictures_in(m.get("content")),
                     "reasoning_content": _str(m.get("reasoning_content")), "tool_calls": calls})
    tools_json = up_json([t if t.get("type") == "function" and isinstance(t.get("function"), dict)
                          else {"type": "function", "function": t} for t in tools if isinstance(t, dict)]) if tools else ""
    return msgs, tools_json


def normalize(messages: list[dict]) -> list[dict]:
    """nc_tekken.hpp normalize_v15_messages: system / developer turns left out (they are the system prompt), every other role
    but assistant and tool is a user turn, consecutive user turns and consecutive assistant turns become one (text joined with a
    blank line; an assistant's reasoning too, and its calls kept in order)."""
    norm: list[dict] = []
    for m in messages:
        if m["role"] in ("system", "developer"):
            continue
        role = "assistant" if m["role"] == "assistant" else "tool" if m["role"] == "tool" else "user"
        if norm and norm[-1]["role"] == role and role in ("user", "assistant"):
            prev = norm[-1]
            prev["pictures"] = prev.get("pictures", 0) + m.get("pictures", 0)
            if m["content"]:
                if prev["content"]:
                    prev["content"] += "\n\n"
                prev["content"] += m["content"]
            if role == "assistant":
                if m["reasoning_content"]:
                    if prev["reasoning_content"]:
                        prev["reasoning_content"] += "\n\n"
                    prev["reasoning_content"] += m["reasoning_content"]
                prev["tool_calls"] = prev["tool_calls"] + list(m["tool_calls"])
        else:
            norm.append({**m, "role": role, "tool_calls": list(m["tool_calls"])})
    return norm


# ------------------------------------------------------------------ a reply's own tokens, for the turns after it
# A client keeps a call's arguments parsed and writes them back in its own JSON spelling (Pi: {"path":"a"} where the model wrote
# {"path": "a"}), so the history would differ from what the engine holds and every step of a tool loop would read the model's last
# reply again.  A turn that comes back with the same thinking, text and calls (arguments compared as JSON) is therefore written with
# the tokens the model generated.  Anything that differs, or was not generated here, is encoded from the request as upstream does.
_TURNS: OrderedDict[tuple, array] = OrderedDict()
_TURNS_LOCK = threading.Lock()
_TURNS_MAX_IDS = 4_000_000          # 16 MB
_turns_ids = 0


def _plain_json(v):
    """The value with 1.0 as 1 (a JavaScript client has one number type)."""
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, list):
        return [_plain_json(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain_json(x) for k, x in v.items()}
    return v


def _turn_key(reasoning: str, content: str, calls) -> tuple:
    out = []
    for name, args in calls:
        try:
            args = json.dumps(_plain_json(json.loads(args)), sort_keys=True)
        except (ValueError, OverflowError, RecursionError):
            pass
        out.append((name, args))
    return reasoning.strip(), content.strip(), tuple(out)


def remember_turn(reasoning: str, content: str, calls, ids) -> None:
    """The tokens of a reply (without its </s>) under what a client can send back of it."""
    global _turns_ids
    if not ids:
        return
    key = _turn_key(reasoning, content, calls)
    with _TURNS_LOCK:
        old = _TURNS.pop(key, None)
        _TURNS[key] = array("i", ids)
        _turns_ids += len(ids) - (len(old) if old is not None else 0)
        while _turns_ids > _TURNS_MAX_IDS and len(_TURNS) > 1:
            _turns_ids -= len(_TURNS.popitem(last=False)[1])


def written_ids(m: dict) -> list[int] | None:
    """The tokens the model wrote for this assistant turn of a request, or None."""
    if m.get("pictures"):
        return None
    key = _turn_key(m["reasoning_content"], m["content"], [(c["name"], c["arguments"]) for c in m["tool_calls"]])
    with _TURNS_LOCK:
        got = _TURNS.get(key)
        if got is None:
            return None
        _TURNS.move_to_end(key)
        return got.tolist()


def encode(tok, messages: list[dict], effort: str = DEFAULT_EFFORT, tools_json: str = "") -> list[int]:
    """nc_tekken.hpp encode_chat_v15_messages: the prompt ids for upstream's ChatMessage list.

    <s> [SYSTEM_PROMPT]all system turns[/SYSTEM_PROMPT] [AVAILABLE_TOOLS]tools[/AVAILABLE_TOOLS]
    [MODEL_SETTINGS]{"reasoning_effort": "E"}[/MODEL_SETTINGS] then per turn: user [INST]..[/INST]; assistant
    [THINK]reasoning[/THINK] text [TOOL_CALLS]name[ARGS]args ... </s>; tool [TOOL_RESULTS]..[/TOOL_RESULTS]; effort "none" (no
    [MODEL_SETTINGS]) ends a prompt whose last turn is not the assistant's with [THINK][/THINK].

    A turn's pictures come first in it, before its text (upstream puts them right after [INST]), each as one [IMG] here;
    expand_pictures writes their token grids once the picture reader has given their sizes."""
    enc = tok.encode_plain
    ids = [ID_BOS] if getattr(tok, "add_bos", True) else []
    sys_text = ""
    for m in messages:
        if m["role"] in ("system", "developer"):
            if sys_text:
                sys_text += "\n\n"
            sys_text += m["content"]
    if sys_text:
        ids += [ID_SYS, *enc(sys_text), ID_SYS_END]
    if tools_json:
        ids += [ID_AVAIL_TOOLS, *enc(tools_json), ID_AVAIL_TOOLS_END]
    if effort and effort != "none":
        eff = "max" if effort == "xhigh" else effort
        ids += [ID_SETTINGS, *enc('{"reasoning_effort": ' + _dump_str(eff) + "}"), ID_SETTINGS_END]
    norm = normalize(messages)
    for m in norm:
        pics = [ID_IMG] * m.get("pictures", 0)
        if m["role"] == "assistant":
            wrote = written_ids(m)
            if wrote is not None:
                ids += [*wrote, ID_EOS]
                continue
            ids += pics
            if m["reasoning_content"]:
                ids += [ID_THINK, *enc(m["reasoning_content"]), ID_THINK_END]
            if m["content"]:
                ids += enc(m["content"])
            for tc in m["tool_calls"]:
                ids += [ID_TOOL_CALLS, *enc(tc["name"]), ID_ARGS, *enc(tc["arguments"])]
            ids.append(ID_EOS)
        elif m["role"] == "tool":
            ids += [ID_TOOL_RESULTS, *pics, *enc(m["content"]), ID_TOOL_RESULTS_END]
        else:
            ids += [ID_INST, *pics, *enc(m["content"]), ID_INST_END]
    if effort == "none" and norm and norm[-1]["role"] != "assistant":
        ids += [ID_THINK, ID_THINK_END]
    return ids


def encode_request(tok, req: dict, default_effort: str | None = None) -> list[int]:
    """An OpenAI chat request -> its prompt ids, as the upstream server builds them."""
    msgs, tools_json = messages_from_request(req)
    return encode(tok, msgs, request_effort(req, default_effort), tools_json)


def request_pictures(req: dict) -> int:
    """The pictures encode() writes for this request (a system turn's are not read, as upstream)."""
    return sum(m["pictures"] for m in messages_from_request(req)[0] if m["role"] not in ("system", "developer"))


def expand_pictures(ids: list[int], grids: list[tuple[int, int]]) -> list[int]:
    """Each picture's [IMG] -> its tokens: ny rows of nx [IMG] with an [IMG_BREAK] between two rows, then [IMG_END] (upstream feeds
    the same rows: nx * ny + ny - 1 from the projector, then the [IMG_END] token).  `grids`: (nx, ny) in prompt order."""
    out, k = [], 0
    for t in ids:
        if t != ID_IMG:
            out.append(t)
            continue
        if k == len(grids):
            raise ValueError("the prompt and its images do not match")
        nx, ny = grids[k]
        k += 1
        for y in range(ny):
            out += [ID_IMG] * nx + [ID_IMG_BREAK if y + 1 < ny else ID_IMG_END]
    if k != len(grids):
        raise ValueError("the prompt and its images do not match")
    return out


def picture_grid(path) -> tuple[int, int]:
    """(nx, ny) from the picture reader's file (int32 'SVE1', n, nx, ny, width)."""
    with open(path, "rb") as f:
        magic, n, nx, ny, _ = struct.unpack("<5i", f.read(20))
    if magic != 0x31455653 or n != nx * ny + ny - 1:
        raise ValueError("the picture reader is not NemoChonk-Nano's (its rows have no line breaks)")
    return nx, ny


def force_text(force):
    """forced_call's opening of a call in the model's spelling: `[TOOL_CALLS]NAME[ARGS]` (the server encodes it with its control
    tokens).  The opening frontend.forced_call writes is Qwen's `<tool_call>\\n<function=NAME>`: only the name is taken from it."""
    if not force:
        return force
    m = re.search(r"<function=([^>\s]+)>", force)
    return TOOL_CALLS + m.group(1) + ARGS if m else TOOL_CALLS


# ------------------------------------------------------------------ the output
_MARKER_SPLIT = re.compile("(" + "|".join(re.escape(k) for k in MARKER_IDS) + ")")


class NanoOutputParser(OutputParser):
    """The model's output, token by token, as upstream reads it (nc_http_server.hpp consume_token):

    * [THINK] opens the reasoning and [/THINK] closes it (reasoning_content);
    * outside the reasoning, [TOOL_CALLS] starts a call (and ends the one before), the text up to [ARGS] is its name and the
      text after it its arguments, as written (an empty one is "{}"); a call without a name is dropped;
    * every other control token (ids below 1000) is dropped; </s> ends the turn (the server's stop id).

    A call is streamed as the server's other parsers stream one: "tool_start" when its name is complete, "tool_args" with the
    argument text as it arrives, "tool_call" at its end (arguments: the JSON object, or {} when the text is no object).  The
    OpenAI route sends the argument text itself, so a client gets exactly what the model wrote, as upstream returns it.
    `state` is "reasoning" inside [THINK] (the server's thinking budget and token counts read it), "content" otherwise."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False):
        # the prompt never ends inside [THINK] (the model opens it), so the reply starts outside the reasoning whatever the effort
        super().__init__(thinking=False, tools=tools, stream_tools=stream_tools, recover=False,
                         declared_only=declared_only, deferred=deferred)
        self.in_think = False
        self.in_call = False
        self.in_args = False
        self.call_name = ""
        self.call_args = ""
        self.call: ToolCall | None = None       # the call being written, once its name is out
        self.calls_out = 0
        self.ids: list[int] | None = []         # the reply's tokens; None once the server wrote text of its own into it
        self.said = {"reasoning": [], "content": []}
        self.said_calls: list[tuple[str, str]] = []
        # what closes the thinking when the server's budget for it is spent (Service.run's wrap-up), and when room is short
        self.wrap_up = "\n\nI have thought about this long enough; time to give my answer.\n" + THINK_END
        self.wrap_up_short = THINK_END

    @property
    def reasoning_now(self) -> bool:
        return self.in_think

    # -------------------------------------------------------------- calls
    def _start_call(self, name: str) -> list[Event]:
        self.call = ToolCall(name=name, arguments={})
        return [Event("tool_start", call=self.call)]

    def _flush_call(self) -> list[Event]:
        """nc_http_server.hpp flush_current_tool_call."""
        out: list[Event] = []
        if not self.in_call:
            return out
        self.in_call = self.in_args = False
        name, args = self.call_name, self.call_args
        self.call_name = self.call_args = ""
        if not name:
            self.call = None
            return out
        if self.call is None:                   # the name ended without [ARGS]
            out += self._start_call(name)
        call, self.call = self.call, None
        if not args:
            args = "{}"
            out.append(Event("tool_args", "{}", call=call))
        try:
            parsed = json.loads(args)
        except ValueError:
            parsed = None
        call.arguments = parsed if isinstance(parsed, dict) else {}
        self.calls_out += 1
        self.said_calls.append((name, args))
        out.append(Event("tool_call", call=call))
        return out

    def _text(self, text: str) -> list[Event]:
        if not text:
            return []
        if self.in_think:
            self.said["reasoning"].append(text)
            return [Event("reasoning", text)]
        if self.in_call:
            if self.in_args:
                self.call_args += text
                return [Event("tool_args", text, call=self.call)] if self.call is not None else []
            self.call_name += text
            return []
        self.said["content"].append(text)
        return [Event("content", text)]

    # -------------------------------------------------------------- tokens
    def feed_id(self, tid: int, piece: str) -> list[Event]:
        """One generated token: its id and its decoded text (the server's Detokenizer)."""
        if self.ids is not None and tid not in EOS_IDS:
            self.ids.append(tid)
        return self._feed_id(tid, piece)

    def _feed_id(self, tid: int, piece: str) -> list[Event]:
        if tid == ID_THINK:
            self.in_think = True
            self.state = "reasoning"
            return []
        if tid == ID_THINK_END:
            self.in_think = False
            self.state = "content"
            return []
        if not self.in_think and tid == ID_TOOL_CALLS:
            out = self._flush_call()
            self.in_call, self.in_args = True, False
            return out
        if not self.in_think and self.in_call and tid == ID_ARGS:
            self.in_args = True
            return self._start_call(self.call_name) if self.call_name and self.call is None else []
        if 0 <= tid < N_SPECIAL:                # upstream decodes the other control tokens as nothing
            return []
        return self._text(piece)

    def feed(self, delta: str) -> list[Event]:
        """Text the server writes itself (a thinking budget's wrap-up, a forced call's opening): the four markers in it are read
        as their control tokens, the rest as text."""
        out: list[Event] = []
        if delta:
            self.ids = None
        for part in _MARKER_SPLIT.split(delta or ""):
            if part in MARKER_IDS:
                out += self._feed_id(MARKER_IDS[part], part)
            elif part:
                out += self._text(part)
        return out

    def feed_token(self, piece: str, *, is_special: bool) -> list[Event]:
        if is_special and piece in MARKER_IDS:
            return self.feed_id(MARKER_IDS[piece], piece)
        return [] if is_special else self._text(piece)

    def finish(self, reason: str | None = None) -> list[Event]:
        """The end of the turn: a call still open is complete (upstream flushes it)."""
        out = self._flush_call()
        if self.ids:
            remember_turn("".join(self.said["reasoning"]), "".join(self.said["content"]), self.said_calls, self.ids)
            self.ids = None
        return out
