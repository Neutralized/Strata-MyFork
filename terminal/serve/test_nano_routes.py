"""NemoChonk-Nano's prompt on the HTTP routes: one conversation gives one prompt, whichever API it comes through."""
import http.client
import json
import unittest
from unittest import mock

from serve import frontend, nano_dialect, nano_kind
from serve.server import MockEngine, ByteTokenizer, Service, serve

SCHEMA = {"type": "object", "properties": {"path": {"type": "string"}}}
SYSTEM, ASK, ARGS, RESULT, APPEND = "You are a coding agent.", "Read a.", {"path": "a"}, "RESULT_OF_A", "APPENDED"
NAMES = {nano_dialect.ID_BOS: "<s>", nano_dialect.ID_EOS: "</s>", nano_dialect.ID_INST: "[INST]", nano_dialect.ID_INST_END: "[/INST]",
         nano_dialect.ID_SYS: "[SYS]", nano_dialect.ID_SYS_END: "[/SYS]", nano_dialect.ID_AVAIL_TOOLS: "[TOOLS]",
         nano_dialect.ID_AVAIL_TOOLS_END: "[/TOOLS]", nano_dialect.ID_SETTINGS: "[SET]", nano_dialect.ID_SETTINGS_END: "[/SET]",
         nano_dialect.ID_THINK: "[THINK]", nano_dialect.ID_THINK_END: "[/THINK]", nano_dialect.ID_TOOL_CALLS: "[CALL]",
         nano_dialect.ID_ARGS: "[ARGS]", nano_dialect.ID_TOOL_RESULTS: "[RES]", nano_dialect.ID_TOOL_RESULTS_END: "[/RES]"}


class Tok(ByteTokenizer):
    """The control tokens by id, text one id per character."""
    add_bos = True

    def encode_plain(self, text):
        return [1000 + ord(c) for c in text]


def openai(**more):
    return "/v1/chat/completions", {"messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": ASK},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "read", "arguments": json.dumps(ARGS)}}]},
        {"role": "tool", "tool_call_id": "c1", "content": RESULT}],
        "tools": [{"type": "function", "function": {"name": "read", "description": "Read.", "parameters": SCHEMA}}], **more}


def anthropic(**more):
    return "/v1/messages", {"system": SYSTEM, "messages": [
        {"role": "user", "content": ASK},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "read", "input": ARGS}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": RESULT}]}],
        "tools": [{"name": "read", "description": "Read.", "input_schema": SCHEMA}], **more}


def responses(**more):
    return "/v1/responses", {"instructions": SYSTEM, "input": [
        {"role": "user", "content": ASK},
        {"type": "function_call", "call_id": "c1", "name": "read", "arguments": json.dumps(ARGS)},
        {"type": "function_call_output", "call_id": "c1", "output": RESULT}],
        "tools": [{"type": "function", "name": "read", "description": "Read.", "parameters": SCHEMA}], **more}


class Routes(unittest.TestCase):
    def setUp(self):
        tok = Tok()
        self.svc = Service(MockEngine(tok, "ok", max_context=8192), tok, nano_kind.NanoTemplate())
        self.svc.set_family(nano_kind.FAMILY)
        self.svc.system_append = APPEND
        self.httpd = serve(self.svc, port=0)
        self.prompts = []
        encode = self.svc.encode_nano

        def keep(*a, **k):
            got = encode(*a, **k)
            self.prompts.append(got[0])
            return got
        patch = mock.patch.object(self.svc, "encode_nano", keep)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(frontend.use_family, None)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def ask(self, route, status=200):
        """The prompt the request gives, as text, and the reply."""
        path, body = route
        self.prompts.clear()
        connection = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=20)
        try:
            connection.request("POST", path, json.dumps({"model": "x", **body}), {"Content-Type": "application/json"})
            response = connection.getresponse()
            data = response.read()
        finally:
            connection.close()
        self.assertEqual(response.status, status, data)
        self.assertTrue(self.prompts, data)
        return "".join(NAMES[t] if t < 1000 else chr(t - 1000) for t in self.prompts[0]), json.loads(data)

    def test_one_conversation_one_prompt(self):
        chat, _ = self.ask(openai(max_tokens=16))
        self.assertTrue(chat.startswith(f"<s>[SYS]{SYSTEM}\n\n{APPEND}[/SYS][TOOLS]"), chat)
        self.assertTrue(chat.endswith(f'[INST]{ASK}[/INST][CALL]read[ARGS]{{"path": "a"}}</s>[RES]{RESULT}[/RES]'), chat)
        self.assertEqual(self.ask(responses(max_output_tokens=16))[0], chat)
        self.assertEqual(self.ask(anthropic(max_tokens=16))[0], chat)

    def test_anthropic_count_is_the_prompt(self):
        prompt, _ = self.ask(anthropic(max_tokens=16))
        n = len(self.prompts[0])
        _, body = anthropic()
        counted, reply = self.ask(("/v1/messages/count_tokens", body))
        self.assertEqual((counted, reply["input_tokens"]), (prompt, n))

    def test_anthropic_fields(self):
        blocks, _ = self.ask(anthropic(max_tokens=16, system=[{"type": "text", "text": SYSTEM}]))
        self.assertIn(f"{SYSTEM}\n\n{APPEND}[/SYS]", blocks)
        none, _ = self.ask(anthropic(max_tokens=16, tool_choice={"type": "none"}))
        self.assertNotIn("[TOOLS]", none)
        self.assertIn(f"<s>[SYS]{SYSTEM}[/SYS]", none)
        _, body = anthropic(max_tokens=16)
        body.pop("system")
        self.assertTrue(self.ask(("/v1/messages", body))[0].startswith("<s>[TOOLS]"))


if __name__ == "__main__":
    unittest.main()
