"""NemoChonk-Nano in serve (serve/nano_dialect.py, tools/strata_tokenizer.py "tekken-num3"): the prompt ids are the upstream engine's, the
output reads back as OpenAI fields.

The upstream ids in fixtures/nano/ were produced by the unmodified upstream tokenizer and request reader (src-nemochonk-base
nc_tekken.hpp + nc_http_server.hpp 821-886, compiled into a small harness) from the NemoChonk-Nano GGUF; the tests that need the
GGUF's vocabulary are skipped without it (STRATA_NANO_GGUF names another path).

    python -m pytest serve/test_nano_dialect.py
"""
import json
import os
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
        tk = tokenizer()
        cases = json.loads((FIX / "chat_up_ids.json").read_text(encoding="utf-8"))
        # (a picture is one [IMG] in ours; upstream feeds its rows beside the ids, so its list has none)
        bad = [c["name"] for c in cases if [t for t in ND.encode_request(tk, c["request"]) if t != ND.ID_IMG] != c["up_ids"]]
        self.assertEqual(bad, [], f"{len(bad)} of {len(cases)} requests differ from upstream")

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
