"""NemoChonk-Nano in serve (serve/nano_dialect.py, tools/strata_tokenizer.py "tekken-num3"): the prompt ids are the upstream engine's, the
output reads back as OpenAI fields.

The upstream ids in fixtures/nano/ were produced by the unmodified upstream tokenizer and request reader (src-nemochonk-base
nc_tekken.hpp + nc_http_server.hpp 821-886, compiled into a small harness) from the NemoChonk-Nano GGUF; the tests that need the
GGUF's vocabulary are skipped without it (STRATA_NANO_GGUF names another path).

    python -m pytest serve/test_nano_dialect.py
"""
import json
import os
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

from serve import nano_dialect as ND  # noqa: E402

GGUF = os.environ.get("STRATA_NANO_GGUF") or (
    r"C:\Strata-data\models\NemoChonk-Nano-95B-A7B\NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf"
    if os.name == "nt" else "/mnt/c/Strata-data/models/NemoChonk-Nano-95B-A7B/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf")
FIX = Path(__file__).resolve().parent / "fixtures" / "nano"
_TOK = []


def tokenizer():
    if not Path(GGUF).is_file():
        raise unittest.SkipTest(f"no NemoChonk-Nano GGUF at {GGUF}")
    if not _TOK:
        import strata_tokenizer as ST
        _TOK.append(ST.Tokenizer.from_gguf(GGUF))
    return _TOK[0]


def _has_tools_or_calls(req) -> bool:
    return bool(req.get("tools")) or any(isinstance(m, dict) and m.get("tool_calls") for m in req.get("messages") or [])


def _runs(ids):
    """ids -> [control id | [text ids]], in order."""
    out = []
    for t in ids:
        if t < ND.N_SPECIAL:
            out.append(t)
        elif out and isinstance(out[-1], list):
            out[-1].append(t)
        else:
            out.append([t])
    return out


def _text(tk, ids) -> str:
    return b"".join(tk.token_bytes(i) for i in ids).decode("utf-8")


def mistral_view_of_upstream(tk, req, up_ids):
    """Upstream's ids for `req` with only the pieces Mistral's tokenizer writes differently re-encoded, each after checking that
    upstream's piece says the same thing:

    * [AVAILABLE_TOOLS]: upstream dumps the request's array (keys sorted, compact); Mistral {"type", "function": {"name",
      "description", "parameters"}} in the client's key order with ", " / ": " (checked against the request's tools, parsed);
    * each [ARGS]: upstream writes a call's arguments as sent (a string as is, an object compact and sorted, null as null);
      Mistral parses and dumps them again, missing or null as {} (checked: upstream's piece parses to the request's value);
    * systems: upstream joins all system / developer turns into one block at the start; Mistral writes each where it stands
      (here: at the start or at the end of the conversation, the only places the fixture has them);
    * a message whose content is several text parts: upstream joins them with a newline, Mistral with nothing."""
    msgs = [m for m in req["messages"] if isinstance(m, dict)]
    runs = _runs(up_ids)
    # systems
    kinds = [ND._kind(m.get("role") if isinstance(m.get("role"), str) else "user") if "role" in m else "user" for m in msgs]
    lead = 0
    while lead < len(msgs) and kinds[lead] == "system":
        lead += 1
    tail = len(msgs)
    while tail > lead and kinds[tail - 1] == "system":
        tail -= 1
    assert "system" not in kinds[lead:tail], "a system turn mid-conversation: extend mistral_view_of_upstream"
    sys_texts = [ND.message_text(m.get("content")) for m, k in zip(msgs, kinds) if k == "system"]
    lead_blocks, tail_blocks = [], []
    for k, m in enumerate(msgs):
        text = ND.message_text(m.get("content"))
        if kinds[k] == "system" and text:
            (lead_blocks if k < lead else tail_blocks).extend([ND.ID_SYS, tk.encode_plain(text), ND.ID_SYS_END])
    if any(sys_texts):
        assert runs[:2] == [ND.ID_BOS, ND.ID_SYS] and runs[3] == ND.ID_SYS_END
        assert _text(tk, runs[2]) == "\n\n".join(t for t in sys_texts if t)
        runs = [ND.ID_BOS, *lead_blocks, *runs[4:]]
    end = len(runs) - 2 if runs[-2:] == [ND.ID_THINK, ND.ID_THINK_END] and ND.request_effort(req, "low") == "none" else len(runs)
    runs = runs[:end] + tail_blocks + runs[end:]
    # the tools
    if ND.ID_AVAIL_TOOLS in runs:
        k = runs.index(ND.ID_AVAIL_TOOLS)
        assert json.loads(_text(tk, runs[k + 1])) == req["tools"]
        mistral = [{"type": "function", "function": {"name": t["function"]["name"], "description": t["function"]["description"],
                                                     "parameters": t["function"]["parameters"]}} for t in req["tools"]]
        assert json.loads(ND.mistral_tools(req["tools"])) == mistral
        runs[k + 1] = tk.encode_plain(json.dumps(mistral, ensure_ascii=False))
    # the arguments, in the order of the calls
    calls = []
    for m in msgs:
        for c in m.get("tool_calls") or []:
            fn = c["function"] if isinstance(c.get("function"), dict) else c
            if isinstance(fn.get("name"), str) and fn["name"]:
                calls.append(fn.get("arguments", "{}") if "arguments" in fn else "{}")
    at = [k for k, r in enumerate(runs) if r == ND.ID_ARGS]
    assert len(at) == len(calls)
    for k, a in zip(at, calls):
        assert json.loads(_text(tk, runs[k + 1])) == (json.loads(a) if isinstance(a, str) else a)
        value = {} if a is None else json.loads(a) if isinstance(a, str) else a
        runs[k + 1] = tk.encode_plain(json.dumps(value, ensure_ascii=False))
    # several text parts in one message
    for m in msgs:
        parts = [p["text"] for p in m.get("content") if isinstance(p, dict) and p.get("type") == "text"] \
            if isinstance(m.get("content"), list) else []
        if len(parts) > 1:
            hits = [k for k, r in enumerate(runs) if isinstance(r, list) and _text(tk, r) == "\n".join(parts)]
            assert len(hits) == 1
            runs[hits[0]] = tk.encode_plain("".join(parts))
    return [t for r in runs for t in (r if isinstance(r, list) else [r])]


class Pictures(unittest.TestCase):
    class Tok:                                  # one id per character: the layout alone
        add_bos = True

        def encode_plain(self, text):
            return [1000 + ord(c) for c in text]

    def test_layout(self):
        pic = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        req = {"messages": [{"role": "system", "content": [pic, {"type": "text", "text": "s"}]},
                            {"role": "user", "content": [{"type": "text", "text": "a"}, pic]},
                            {"role": "assistant", "content": "b"},
                            {"role": "user", "content": [pic, {"type": "text", "text": "c"}]}]}
        self.assertEqual(ND.request_pictures(req), 2)                    # a system turn's picture is not read
        ids = ND.encode_request(self.Tok(), req, "none")
        got = ND.expand_pictures(ids, [(2, 2), (3, 1)])
        a, b, c = (1000 + ord(x) for x in "abc")
        self.assertEqual(got, [1, 17, 1000 + ord("s"), 18, 3, 10, 10, 12, 10, 10, 13, a, 4, b, 2, 3, 10, 10, 10, 13, c, 4, 34, 35])
        with self.assertRaises(ValueError):
            ND.expand_pictures(ids, [(2, 2)])
        with self.assertRaises(ValueError):
            ND.expand_pictures(ids, [(2, 2)] * 3)

    def test_marker_in_text_is_text(self):
        tk = tokenizer()
        self.assertNotIn(ND.ID_IMG, ND.encode_request(tk, {"messages": [{"role": "user", "content": "[IMG] and [IMG_BREAK]"}]}))


class UpstreamIds(unittest.TestCase):
    def test_plain_text_ids(self):
        tk = tokenizer()
        cases = json.loads((FIX / "plain_up_ids.json").read_text(encoding="utf-8"))
        bad = [c["text"][:40] for c in cases if tk.encode_plain(c["text"]) != c["up_ids"]]
        self.assertEqual(bad, [], f"{len(bad)} of {len(cases)} texts differ from upstream")

    def test_chat_request_ids(self):
        """Upstream's ids, exactly, for every request without tools or calls.  A request with them differs from upstream on
        purpose, and only where Mistral's tokenizer writes it differently (mistral_view_of_upstream): the tools and the
        arguments in mistral_common's JSON, each system turn its own block where it stands, the text parts of one message
        joined with nothing.  The ids upstream wrote for everything else are kept and must match ours."""
        tk = tokenizer()
        cases = json.loads((FIX / "chat_up_ids.json").read_text(encoding="utf-8"))
        exact = changed = 0
        for c in cases:
            req = c["request"]
            # upstream's server default effort is low (--reasoning); ours is the model's own, high (test_default_effort)
            # (a picture is one [IMG] in ours; upstream feeds its rows beside the ids, so its list has none)
            ours = [t for t in ND.encode_request(tk, req, "low") if t != ND.ID_IMG]
            if not _has_tools_or_calls(req):
                self.assertEqual(ours, c["up_ids"], c["name"])
                exact += 1
                continue
            want = mistral_view_of_upstream(tk, req, c["up_ids"])
            self.assertNotEqual(want, c["up_ids"], c["name"])       # each such case does change
            self.assertEqual(ours, want, c["name"])
            changed += 1
        self.assertEqual((exact, changed), (21, 19))

    def test_round_trip_bytes(self):
        tk = tokenizer()
        for c in json.loads((FIX / "plain_up_ids.json").read_text(encoding="utf-8")):
            self.assertEqual(b"".join(tk.token_bytes(i) for i in c["up_ids"]), c["text"].encode("utf-8", "surrogatepass"))

    def test_fast_split_is_the_table_split(self):
        """The \\p{}-class split (used when its classes equal the upstream table) cuts every code point as the table split does."""
        tokenizer()
        import regex
        import strata_tokenizer as ST
        fast = ST._tekken_fast_pattern()
        if fast is None:
            self.skipTest("this regex module's Unicode classes do not reduce to the upstream table: the table split is used")
        every = "".join(chr(c) for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF)
        self.assertEqual(regex.compile(fast, regex.V1).findall(every), regex.compile(ST._tekken_pattern()).findall(every))

    def test_end_and_bos(self):
        tk = tokenizer()
        from serve.server_parts.end_tokens import end_token_ids
        self.assertEqual(end_token_ids(tk), {2})
        self.assertTrue(tk.add_bos)
        self.assertEqual(ND.encode(tk, [{"role": "user", "content": "x", "reasoning_content": "", "tool_calls": []}], "none")[:2], [1, 3])


class UpJson(unittest.TestCase):
    def test_dump(self):
        self.assertEqual(ND.up_json({"b": 1, "a": [1.5, 2.0, True, None, "é\n\x01"], "c": 1e20, "d": -0.0, "e": 0.1}),
                         '{"a":[1.5,2,true,null,"é\\n\\u0001"],"b":1,"c":1e+20,"d":0,"e":0.1}')


class Output(unittest.TestCase):
    """nc_http_server.hpp consume_token, fed token by token."""

    def run_ids(self, seq, tools=None):
        p = ND.NanoOutputParser(thinking=True, tools=tools, stream_tools=True)
        evs = []
        for tid, piece in seq:
            evs += p.feed_id(tid, piece)
        evs += p.finish("stop")
        return p, evs

    @staticmethod
    def collect(evs):
        reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
        content = "".join(e.text for e in evs if e.kind == "content")
        calls, args = [], {}
        for e in evs:
            if e.kind == "tool_start":
                calls.append(e.call)
                args[e.call.id] = ""
            elif e.kind == "tool_args":
                args[e.call.id] += e.text
        return reasoning, content, [(c.name, args[c.id], c.arguments) for c in calls], [e.call.name for e in evs if e.kind == "tool_call"]

    def test_think_content_calls(self):
        T = 1000
        seq = [(34, "[THINK]"), (T, "Let "), (T, "me think."), (35, "[/THINK]"), (T, "Sure."),
               (9, "[TOOL_CALLS]"), (T, "ba"), (T, "sh"), (32, "[ARGS]"), (T, '{"command": '), (T, '"ls"}'),
               (9, "[TOOL_CALLS]"), (T, "read_file"), (32, "[ARGS]"), (T, '{"path": "a"}')]
        p, evs = self.run_ids(seq)
        reasoning, content, calls, done = self.collect(evs)
        self.assertEqual(reasoning, "Let me think.")
        self.assertEqual(content, "Sure.")
        self.assertEqual(calls, [("bash", '{"command": "ls"}', {"command": "ls"}), ("read_file", '{"path": "a"}', {"path": "a"})])
        self.assertEqual(done, ["bash", "read_file"])

    def test_upstream_edge_rules(self):
        T = 1000
        seq = [(34, "[THINK]"), (9, "[TOOL_CALLS]"), (T, "x"), (35, "[/THINK]"),     # a call marker inside the reasoning is dropped
               (3, "[INST]"), (T, "a"),                                              # other control tokens are dropped
               (9, "[TOOL_CALLS]"), (32, "[ARGS]"), (T, "{}"),                        # a call with no name is dropped
               (9, "[TOOL_CALLS]"), (T, "noargs")]                                    # a name without [ARGS]: arguments "{}"
        p, evs = self.run_ids(seq)
        reasoning, content, calls, done = self.collect(evs)
        self.assertEqual(reasoning, "x")
        self.assertEqual(content, "a")
        self.assertEqual(calls, [("noargs", "{}", {})])

    def test_state_and_text_feed(self):
        p = ND.NanoOutputParser(thinking=True)
        self.assertEqual(p.state, "content")                # the model opens [THINK] itself
        p.feed_id(34, "[THINK]")
        self.assertEqual((p.state, p.reasoning_now), ("reasoning", True))
        evs = p.feed(p.wrap_up)                             # the server's wrap-up text: its [/THINK] closes the reasoning
        self.assertEqual(p.state, "content")
        self.assertTrue(all(e.kind == "reasoning" for e in evs))
        evs = p.feed(ND.force_text("<tool_call>\n<function=bash>\n")) + p.feed('{"a": 1}') + p.finish()
        self.assertEqual([(e.kind, e.call.name) for e in evs if e.kind == "tool_call"], [("tool_call", "bash")])

    def test_force_text(self):
        self.assertEqual(ND.force_text("<tool_call>\n<function=bash>\n"), "[TOOL_CALLS]bash[ARGS]")
        self.assertEqual(ND.force_text("<tool_call>\n"), "[TOOL_CALLS]")



class MistralReference(unittest.TestCase):
    """mistral_common 2.0's own expected prompts (fixtures/nano/mistral_v15_cases.json, Apache-2.0): the requests rebuilt from
    its recipes give the same text, control tokens written as their names (the GGUF's token text for them), the rest
    through the tokenizer's bytes."""
    MARKER = re.compile(r"<s>|</s>|\[/?(?:INST|AVAILABLE_TOOLS|TOOL_RESULTS|SYSTEM_PROMPT|THINK|MODEL_SETTINGS)\]|\[TOOL_CALLS\]"
                        r"|\[ARGS\]|\[IMG(?:_BREAK|_END)?\]")

    def test_v15_cases(self):
        tk = tokenizer()
        doc = json.loads((FIX / "mistral_v15_cases.json").read_text(encoding="utf-8"))
        self.assertIn("Apache License", doc["source"])
        done = []
        for c in doc["cases"]:
            with self.subTest(c["case_id"]):
                ids = ND.encode_request(tk, c["request"])
                if "picture_grids" in c:
                    self.assertEqual(ND.request_pictures(c["request"]), len(c["picture_grids"]))
                    ids = ND.expand_pictures(ids, [tuple(g) for g in c["picture_grids"]])
                want = c["decoded_text"]
                if "settings_swap" in c:
                    old, new = c["settings_swap"]
                    self.assertEqual(want.count(old), 1)
                    want = want.replace(old, new)
                self.assertEqual(_text(tk, ids), want)
                # and every marker of the text is a control token of ours (text that spells one would read the same)
                self.assertEqual([_text(tk, [t]) for t in ids if t < ND.N_SPECIAL], self.MARKER.findall(want))
                done.append(c["case_id"])
        self.assertEqual(len(done), 12)


class Chat(unittest.TestCase):
    """The prompt's layout, as mistral_common's InstructTokenizerV15 + InstructRequestNormalizerV15 build it (one id per
    character, no GGUF needed)."""
    Tok = Pictures.Tok

    def text(self, ids):
        names = {ND.ID_BOS: "<s>", ND.ID_EOS: "</s>", ND.ID_INST: "[INST]", ND.ID_INST_END: "[/INST]", ND.ID_SYS: "[SYS]",
                 ND.ID_SYS_END: "[/SYS]", ND.ID_AVAIL_TOOLS: "[TOOLS]", ND.ID_AVAIL_TOOLS_END: "[/TOOLS]",
                 ND.ID_SETTINGS: "[SET]", ND.ID_SETTINGS_END: "[/SET]", ND.ID_THINK: "[THINK]", ND.ID_THINK_END: "[/THINK]",
                 ND.ID_TOOL_CALLS: "[CALL]", ND.ID_ARGS: "[ARGS]", ND.ID_TOOL_RESULTS: "[RES]", ND.ID_TOOL_RESULTS_END: "[/RES]"}
        return "".join(names[t] if t < 1000 else chr(t - 1000) for t in ids)

    def render(self, messages, effort="high", **req):
        return self.text(ND.encode_request(self.Tok(), {"messages": messages, "reasoning_effort": effort, **req}))

    def test_json_schema_setting(self):
        """A reply's schema is a setting before the effort, as mistral_common writes it: json.dumps of the settings, its top-level
        names sorted, the schema's own keys in the order given."""
        schema = {"type": "object", "properties": {"z\u00e1": {"type": "string"}, "a": {"enum": [1, 2.5, None, True]}}, "required": ["a"]}
        msgs, tools = ND.messages_from_internal([{"role": "user", "content": "x"}], None)
        for effort, written in (("high", "high"), ("max", "max"), ("xhigh", "max"), ("none", None)):
            settings = {"json_schema": schema, **({"reasoning_effort": written} if written else {})}
            want = "<s>[SET]" + json.dumps(settings, ensure_ascii=False) + "[/SET][INST]x[/INST]" + ("" if written else "[THINK][/THINK]")
            self.assertEqual(self.text(ND.encode(self.Tok(), msgs, effort, tools, schema)), want)

    def test_format_goes_to_the_settings(self):
        from serve.structured import prepare_format
        messages = [{"role": "user", "content": "x"}]
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
        kw = {}
        out, validator = prepare_format({"type": "json_schema", "json_schema": {"name": "n", "schema": schema}}, messages, settings=kw)
        self.assertEqual((out, kw), (messages, {"json_schema": schema}))
        self.assertIsNotNone(validator)
        for fmt in (None, {"type": "text"}):
            kw = {}
            self.assertEqual((prepare_format(fmt, messages, settings=kw), kw), ((messages, None), {}))

    def test_default_effort(self):
        # tekken.json of NemoChonk-Nano: model_settings_builder.reasoning_effort default "high" (values low | high | max)
        self.assertEqual(ND.DEFAULT_EFFORT, "high")
        self.assertEqual(self.text(ND.encode_request(self.Tok(), {"messages": [{"role": "user", "content": "u"}]})),
                         '<s>[SET]{"reasoning_effort": "high"}[/SET][INST]u[/INST]')

    def test_system_append(self):
        """The server's own text (config "system_append") ends the client's system prompt, only when the request has both a
        system prompt and tools."""
        from serve import system_append
        user, tools = {"role": "user", "content": "u"}, [{"type": "function", "function": {"name": "f", "parameters": {}}}]
        def first(messages, append="T", **req):
            text = self.text(ND.encode_request(self.Tok(), {"messages": messages, **req}, append=append))
            return text.split("[TOOLS]")[0].split("[SET]")[0]
        def system(text, role="system"):
            return {"role": role, "content": text}
        self.assertEqual(first([system("S"), user], tools=tools), "<s>[SYS]S\n\nT[/SYS]")
        self.assertEqual(first([system("S"), system("D", "developer"), user], tools=tools), "<s>[SYS]S[/SYS][SYS]D\n\nT[/SYS]")
        self.assertEqual(first([system("S"), system(""), user], tools=tools), "<s>[SYS]S\n\nT[/SYS]")
        self.assertEqual(first([user], tools=tools), "<s>")                                                   # no system prompt
        self.assertEqual(first([system(""), user], tools=tools), "<s>")
        self.assertEqual(first([system(" \n"), user], tools=tools), "<s>[SYS] \n[/SYS]")
        self.assertEqual(first([user, system("L"), user], tools=tools), "<s>")
        self.assertEqual(first([system("S\n\nT\n\nmore"), user], tools=tools), "<s>[SYS]S\n\nT\n\nmore[/SYS]")   # already there
        self.assertEqual(first([system("S"), user]), "<s>[SYS]S[/SYS]")                                       # no tools
        self.assertEqual(first([system("S"), user], append="", tools=tools), "<s>[SYS]S[/SYS]")
        later = [system("S"), user, {"role": "assistant", "content": "a"}, system("L"), user]                  # a later system turn stays
        text = self.text(ND.encode_request(self.Tok(), {"messages": later, "tools": tools}, append="T"))
        self.assertIn("[SYS]S\n\nT[/SYS]", text)
        self.assertIn("[SYS]L[/SYS]", text)
        self.assertEqual(later[0], system("S"))                                                               # the request is not changed
        for value, want in ((None, system_append.DEFAULT), (True, system_append.DEFAULT), (False, ""), ("", ""), (" x\n", "x")):
            self.assertEqual(system_append.from_config({"system_append": value}), want)
        self.assertEqual(system_append.from_config({}), system_append.DEFAULT)
        for bad in (1, ["x"], {}):
            self.assertRaises(ValueError, system_append.from_config, {"system_append": bad})

    def test_systems_stay_where_they_are(self):
        """Each system / developer turn is its own block where it stands (_aggregate_system_messages, encode_system_message); the
        tools and settings come before the first user turn; a system turn between two user turns keeps them apart."""
        tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
        got = self.render([{"role": "user", "content": "u1"}, {"role": "system", "content": "s1"},
                           {"role": "developer", "content": "s2"}, {"role": "user", "content": "u2"},
                           {"role": "system", "content": ""}], tools=tools)
        self.assertEqual(got, '<s>[TOOLS][{"type": "function", "function": {"name": "f", "description": "", "parameters": {}}}]'
                              '[/TOOLS][SET]{"reasoning_effort": "high"}[/SET][INST]u1[/INST][SYS]s1[/SYS][SYS]s2[/SYS]'
                              '[INST]u2[/INST]')
        self.assertEqual(self.render([{"role": "system", "content": "a"}, {"role": "system", "content": "b"},
                                      {"role": "user", "content": "u"}], "none"),
                         "<s>[SYS]a[/SYS][SYS]b[/SYS][INST]u[/INST][THINK][/THINK]")

    def test_text_parts_and_merges(self):
        """Text parts of one message are joined with nothing (_chunk_join_str ""), consecutive messages of one role with a
        blank line, empty text left out."""
        got = self.render([{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": ""},
                                                        {"type": "text", "text": "b"}]},
                           {"role": "user", "content": ""}, {"role": "user", "content": "c"}])
        self.assertEqual(got, '<s>[SET]{"reasoning_effort": "high"}[/SET][INST]ab\n\nc[/INST]')

    def test_assistant_thinking_where_it_stands(self):
        """Consecutive assistant turns: each one's thinking (the reasoning field, then thinking parts) stays before its own
        text (AssistantMessage.from_openai puts it first; _aggregate_content_chunks_impl keeps chunks in order), the calls
        of both follow."""
        call = lambda n: {"id": n, "type": "function", "function": {"name": n, "arguments": "{}"}}
        got = self.render([{"role": "user", "content": "u"},
                           {"role": "assistant", "content": "t1", "reasoning": "r1", "tool_calls": [call("a")]},
                           {"role": "assistant", "content": "t2"},
                           {"role": "assistant", "content": [{"type": "thinking", "thinking": "r3"}, {"type": "text", "text": "t3"}],
                            "tool_calls": [call("b")]}])
        self.assertEqual(got, '<s>[SET]{"reasoning_effort": "high"}[/SET][INST]u[/INST][THINK]r1[/THINK]t1\n\nt2'
                              '[THINK]r3[/THINK]t3[CALL]a[ARGS]{}[CALL]b[ARGS]{}</s>')

    def test_arguments(self):
        """InstructRequestNormalizer._normalize_json_content + _prepare_function_call: parsed and dumped again; text that is not
        JSON becomes a JSON string; missing, null or empty is {}."""
        self.assertEqual(ND.mistral_args('{"a":1,"b":[1,2.0],"č":"ž"}'), '{"a": 1, "b": [1, 2.0], "č": "ž"}')
        self.assertEqual(ND.mistral_args({"a": {"b": None}}), '{"a": {"b": null}}')
        self.assertEqual(ND.mistral_args('{"a": "x'), '"{\\"a\\": \\"x"')
        for empty in (None, "", "{}"):
            self.assertEqual(ND.mistral_args(empty), "{}")

    def test_tool_result_order(self):
        """_inplace_sort_tool_messages: by the position of the answered call among the calls since the last run of results,
        then as sent; a result answering no such call goes last."""
        def ask(results, calls=("c1", "c2", "c3")):
            msgs = [{"role": "user", "content": "u"},
                    {"role": "assistant", "tool_calls": [{"id": c, "type": "function", "function": {"name": c, "arguments": "{}"}}
                                                         for c in calls]},
                    *[{"role": "tool", "tool_call_id": r, "content": r} for r in results]]
            return self.render(msgs).split("</s>")[1]
        self.assertEqual(ask(["c3", "c1", "c2"]), "[RES]c1[/RES][RES]c2[/RES][RES]c3[/RES]")
        self.assertEqual(ask(["zz", "c2", "c1"]), "[RES]c1[/RES][RES]c2[/RES][RES]zz[/RES]")       # incomplete, unknown id
        self.assertEqual(ask(["c2", "c1"]), "[RES]c1[/RES][RES]c2[/RES]")                         # a call left unanswered
        # calls of two assistant turns before the results (a user turn between them does not reset them)
        two = [{"role": "user", "content": "u"},
               {"role": "assistant", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "a", "arguments": "{}"}}]},
               {"role": "user", "content": "v"},
               {"role": "assistant", "tool_calls": [{"id": "b", "type": "function", "function": {"name": "b", "arguments": "{}"}}]},
               {"role": "tool", "tool_call_id": "b", "content": "B"}, {"role": "tool", "tool_call_id": "a", "content": "A"}]
        self.assertTrue(self.render(two).endswith("[RES]A[/RES][RES]B[/RES]"))


class ClientIndependence(unittest.TestCase):
    """One conversation as different coding CLIs send it gives one prompt: Pi (compact JSON arguments, OpenAI tools), spaced or
    pretty-printed or parsed arguments, vLLM's `reasoning`, text in parts, results in another order, and the server's own
    routes (OpenAI changed by the server, Anthropic Messages, OpenAI Responses) through messages_from_internal."""
    SYSTEM = "You are a coding agent."
    ASK = "List the files and read README.md"
    THINK = "I should list, then read."
    LATE = "Hook context: the repo is clean."
    ARGS = ({"command": "ls -la", "timeout": 30}, {"path": "README.md", "limit": 50, "ratio": 0.5, "note": "ünï 中文"})
    SCHEMAS = ({"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]},
               {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}, "ratio": {"type": "number"},
                                                 "note": {"type": "string"}}})
    NAMES = ("bash", "read_file")
    DESCS = ("Run a shell command.", "Read a file — UTF-8.")
    RESULTS = ("README.md\nsrc/", "# Title\nbody")

    @classmethod
    def setUpClass(cls):
        from serve import frontend
        frontend.use_family("nano")

    @classmethod
    def tearDownClass(cls):
        from serve import frontend
        frontend.use_family(None)

    def openai(self, dump=lambda a: json.dumps(a, separators=(",", ":"), ensure_ascii=False), reasoning_key="reasoning_content",
               reverse=False, ask=None):
        results = [{"role": "tool", "tool_call_id": f"call_{k}", "content": self.RESULTS[k]} for k in (0, 1)]
        return {"messages": [
            {"role": "system", "content": self.SYSTEM},
            {"role": "user", "content": ask or self.ASK},
            {"role": "assistant", "content": "", reasoning_key: self.THINK,
             "tool_calls": [{"id": f"call_{k}", "type": "function", "function": {"name": self.NAMES[k], "arguments": dump(self.ARGS[k])}}
                            for k in (0, 1)]},
            *(results[::-1] if reverse else results),
            {"role": "system", "content": self.LATE},
            {"role": "user", "content": "thanks"}],
            "tools": [{"type": "function", "function": {"name": self.NAMES[k], "description": self.DESCS[k], "parameters": self.SCHEMAS[k],
                                                        **({"strict": False} if k else {})}} for k in (0, 1)],
            "reasoning_effort": "high"}

    def anthropic(self, reverse=False):
        results = [{"type": "tool_result", "tool_use_id": f"toolu_{k}", "content": self.RESULTS[k]} for k in (0, 1)]
        return {"system": self.SYSTEM, "messages": [
            {"role": "user", "content": [{"type": "text", "text": self.ASK}]},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": self.THINK, "signature": "x"},
                                              *[{"type": "tool_use", "id": f"toolu_{k}", "name": self.NAMES[k], "input": self.ARGS[k]}
                                                for k in (0, 1)]]},
            {"role": "user", "content": results[::-1] if reverse else results},
            {"role": "system", "content": self.LATE},
            {"role": "user", "content": "thanks"}],
            "tools": [{"name": self.NAMES[k], "description": self.DESCS[k], "input_schema": self.SCHEMAS[k]} for k in (0, 1)],
            "output_config": {"effort": "high"}}

    def responses(self, reverse=False):
        outputs = [{"type": "function_call_output", "call_id": f"fc_{k}", "output": self.RESULTS[k]} for k in (0, 1)]
        return {"instructions": self.SYSTEM, "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": self.ASK}]},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": self.THINK}]},
            *[{"type": "function_call", "call_id": f"fc_{k}", "name": self.NAMES[k], "arguments": json.dumps(self.ARGS[k], indent=2)}
              for k in (0, 1)],
            *(outputs[::-1] if reverse else outputs),
            {"type": "message", "role": "developer", "content": self.LATE},
            {"type": "message", "role": "user", "content": "thanks"}],
            "tools": [{"type": "function", "name": self.NAMES[k], "description": self.DESCS[k], "parameters": self.SCHEMAS[k]}
                      for k in (0, 1)],
            "reasoning": {"effort": "high"}}

    def internal(self, tk, messages, tools, effort="high"):
        msgs, tools_json = ND.messages_from_internal(messages, tools)
        return ND.encode(tk, msgs, effort, tools_json)

    def test_one_prompt(self):
        tk = tokenizer()
        from serve import frontend, responses
        pi = ND.encode_request(tk, self.openai())
        variants = {
            "spaced": ND.encode_request(tk, self.openai(dump=lambda a: json.dumps(a, ensure_ascii=False))),
            "pretty": ND.encode_request(tk, self.openai(dump=lambda a: json.dumps(a, indent=2))),
            "parsed": ND.encode_request(tk, self.openai(dump=lambda a: a)),
            "reasoning": ND.encode_request(tk, self.openai(reasoning_key="reasoning")),
            "reversed": ND.encode_request(tk, self.openai(reverse=True)),
            "parts": ND.encode_request(tk, self.openai(ask=[{"type": "text", "text": self.ASK[:9]}, {"type": "text", "text": self.ASK[9:]}])),
        }
        for name, req in (("openai route", self.openai()), ("openai route, reversed", self.openai(reverse=True)),
                          ("openai route, reasoning", self.openai(reasoning_key="reasoning"))):
            messages, tools, kwargs = frontend.openai_to_messages(req)
            self.assertEqual(kwargs, {"reasoning_effort": "high"})
            variants[name] = self.internal(tk, messages, tools)
        for name, req in (("anthropic", self.anthropic()), ("anthropic, reversed", self.anthropic(reverse=True))):
            messages, tools, kwargs = frontend.anthropic_to_messages(req)
            self.assertEqual(kwargs, {"reasoning_effort": "high"})
            variants[name] = self.internal(tk, messages, tools)
        for name, req in (("responses", self.responses()), ("responses, reversed", self.responses(reverse=True))):
            tools, _, _ = responses.request_tools(req)
            variants[name] = self.internal(tk, responses.input_messages(req), tools)
        self.assertEqual({name: ids == pi for name, ids in variants.items()}, {name: True for name in variants})
        text = _text(tk, pi)
        self.assertIn('[TOOL_CALLS]bash[ARGS]{"command": "ls -la", "timeout": 30}[TOOL_CALLS]read_file[ARGS]{"path": "README.md", '
                      '"limit": 50, "ratio": 0.5, "note": "ünï 中文"}</s>', text)
        self.assertIn('[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "bash", "description": "Run a shell command.", '
                      '"parameters": {"type": "object", "properties": {"command": {"type": "string"}, ', text)
        self.assertTrue(text.startswith("<s>[SYSTEM_PROMPT]You are a coding agent.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"))
        self.assertTrue(text.endswith("[TOOL_RESULTS]README.md\nsrc/[/TOOL_RESULTS][TOOL_RESULTS]# Title\nbody[/TOOL_RESULTS]"
                                      "[SYSTEM_PROMPT]Hook context: the repo is clean.[/SYSTEM_PROMPT][INST]thanks[/INST]"))


class OwnTokens(unittest.TestCase):
    """A reply that comes back in a client's JSON spelling is written with the tokens the model generated."""
    WROTE = '[THINK]I read it. Česky?[/THINK]Čtu.[TOOL_CALLS]read[ARGS]{"path": "a b.txt", "n": 2.0, "x": {"b": [1, 2], "a": "č"}}'
    ASK = {"messages": [{"role": "user", "content": "Read it (own tokens test)."}], "reasoning_effort": "high"}

    def reply(self, tk):
        import re as _re
        ids = []
        for part in _re.split(r"(\[/?THINK\]|\[TOOL_CALLS\]|\[ARGS\])", self.WROTE):
            ids += [ND.MARKER_IDS[part]] if part in ND.MARKER_IDS else tk.encode_plain(part)
        return ids

    def history(self, args, reasoning="I read it. Česky?", content="Čtu."):
        return {**self.ASK, "messages": self.ASK["messages"] + [
            {"role": "assistant", "content": content, "reasoning_content": reasoning,
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": args}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"}]}

    def test_same_turn_other_spelling(self):
        tk = tokenizer()
        from serve.server import Detokenizer
        js = '{"path":"a b.txt","n":2,"x":{"b":[1,2],"a":"č"}}'
        ids, prompt = self.reply(tk), ND.encode_request(tk, self.ASK)
        plain = ND.encode_request(tk, self.history(js))
        self.assertNotEqual(plain[:len(prompt) + len(ids)], prompt + ids)      # what cost a second read before
        p, d = ND.NanoOutputParser(), Detokenizer(tk)
        for t in ids:
            p.feed_id(t, d.push(t))
        p.finish("stop")
        self.assertEqual(ND.encode_request(tk, self.history(js))[:len(prompt) + len(ids) + 1], prompt + ids + [ND.ID_EOS])
        for other in (self.history(js.replace("a b", "a c")), self.history(js, reasoning=""), self.history(js, content="Jinak.")):
            got = ND.encode_request(tk, other)
            self.assertNotEqual(got[:len(prompt) + len(ids)], prompt + ids)    # a changed turn is the client's

    def test_server_text_is_not_kept(self):
        tk = tokenizer()
        p = ND.NanoOutputParser()
        p.feed_id(ND.ID_THINK, "")
        p.feed("only the server wrote this[/THINK]")
        for t in tk.encode_plain("ok then"):
            p.feed_id(t, tk.token_bytes(t).decode())
        p.finish("stop")
        self.assertIsNone(ND.written_ids({"reasoning_content": "only the server wrote this", "content": "ok then", "tool_calls": []}))


if __name__ == "__main__":
    unittest.main()
