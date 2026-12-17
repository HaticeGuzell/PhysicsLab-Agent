"""LLM backends for the agent.

* HFBackend         - Hugging Face transformers (default: Qwen2.5-7B-Instruct in
                      4-bit on a Colab T4). Tool calls are generated as text in
                      Qwen's Hermes format: <tool_call>{"name": ..., "arguments": {...}}</tool_call>
                      and parsed by the harness.
* OpenAICompatBackend - any OpenAI-compatible chat endpoint (Ollama, vLLM, ...).
* ScriptedBackend   - replays fixed responses; used by the tests.

Every backend returns an LLMReply with token counts so cost can be measured.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
# Format adapter: ReAct-style text such as "Action: run_experiment\nAction Input: {"t": 1}"
REACT_RE = re.compile(
    r"(?:Tool|Action|Function)\s*:\s*`?([A-Za-z_]\w*)`?"
    r"(?:\s*(?:Arguments|Action Input|Args|Input|Parameters)\s*:\s*(\{[^{}]*\}))?")


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:8])


@dataclass
class LLMReply:
    text: str                       # raw generated text
    thought: str                    # text before the first tool call
    tool_calls: list[ToolCall]
    parse_error: str | None
    repaired: bool                  # tool call recovered from a non-standard format
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    assistant_message: dict         # what to append to the conversation


def _coerce_args(raw):
    if raw is None:
        return {}
    if isinstance(raw, str):
        raw = raw.strip()
        return json.loads(raw) if raw else {}
    return raw


CALL_START_RE = re.compile(r'\{\s*"name"\s*:')


def _first_json_call(text: str):
    """First JSON object that starts with a "name" key, decoded in place.

    Scanning from each '{"name":' and decoding only that object keeps unrelated
    braces elsewhere in the reply (e.g. LaTeX such as \\text{s} in the thought)
    from spoiling the match."""
    dec = json.JSONDecoder()
    for m in CALL_START_RE.finditer(text):
        try:
            obj, end = dec.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            return text[m.start():end], m.start()
    return None, None


def parse_tool_calls(text: str):
    """Parse Hermes/Qwen style tool calls. Returns (thought, calls, error, repaired)."""
    calls, error, repaired = [], None, False
    thought = text.split("<tool_call>")[0].strip()
    blocks = TOOL_CALL_RE.findall(text)
    if not blocks:
        # Fallback: a bare JSON call object, e.g. in a ```json block or after a
        # garbled opening tag (observed: the <tool_call> token replaced by another token).
        raw, start = _first_json_call(text)
        if raw is not None:
            blocks, repaired = [raw], True
            thought = text[:start].strip().removesuffix("```json").strip()
    if not blocks:
        # Fallback 2: ReAct-style "Tool: name / Arguments: {...}" lines.
        m = REACT_RE.search(text)
        if m:
            blocks = [json.dumps({"name": m.group(1), "arguments": m.group(2) or "{}"})]
            repaired = True
            thought = text[: m.start()].strip()
    for b in blocks:
        b = b.strip().removeprefix("```json").removesuffix("```").strip()
        try:
            obj = json.loads(b)
            name = obj.get("name")
            args = _coerce_args(obj.get("arguments", obj.get("parameters")))
            if not isinstance(name, str) or not isinstance(args, dict):
                raise ValueError("tool call needs a string 'name' and an object 'arguments'")
            calls.append(ToolCall(name=name, arguments=args))
        except (json.JSONDecodeError, ValueError, AttributeError) as e:
            error = f"Could not parse tool call: {e}"
    if not calls and error is None:
        error = "No tool call found."
    return thought, calls, error, repaired


class HFBackend:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-7B-Instruct", load_in_4bit: bool = True,
                 max_new_tokens: int = 320, device_map: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        # Explicit fp16 on GPU: with dtype left at "auto" the checkpoint's bfloat16 is used,
        # which a T4 does not support natively, so SDPA falls back to the math kernel that
        # materialises the (heads x L x L) attention matrix and runs out of memory on long contexts.
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        kwargs = {"device_map": device_map, "attn_implementation": "sdpa", "dtype": dtype}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
        self.torch = torch
        print(f"loaded {model_id}: dtype={self.model.dtype}, 4bit={load_in_4bit}", flush=True)

    def generate(self, messages, tools, prefix: str | None = None) -> LLMReply:
        """tools=None: plain chat turn (used by the planning stage).
        prefix: text the reply is forced to start with (e.g. "<tool_call>\\n")."""
        prompt = self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=False)
        if prefix:
            prompt += prefix
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        n_prompt = int(inputs["input_ids"].shape[1])
        t0 = time.time()
        for attempt in (1, 2):
            try:
                with self.torch.no_grad():
                    out = self.model.generate(
                        **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                        temperature=None, top_p=None, top_k=None,
                        stop_strings=["</tool_call>"], tokenizer=self.tokenizer,
                        pad_token_id=self.tokenizer.eos_token_id)
                break
            except self.torch.OutOfMemoryError:
                # Greedy decoding is deterministic, so one retry on a cleared cache gives the
                # same output; a second failure is raised and the episode is retried on rerun.
                self.torch.cuda.empty_cache()
                if attempt == 2:
                    raise
        new_ids = out[0, n_prompt:]
        text = ((prefix or "") + self.tokenizer.decode(new_ids, skip_special_tokens=True)).strip()
        del out, inputs
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()          # avoid fragmentation as the context grows
        thought, calls, err, repaired = parse_tool_calls(text)
        return LLMReply(text, thought, calls, err, repaired, n_prompt, int(new_ids.numel()),
                        time.time() - t0, {"role": "assistant", "content": text})

    @staticmethod
    def tool_message(call: ToolCall, content: str) -> dict:
        return {"role": "tool", "content": content}


class ScriptedBackend:
    """Replays a list of assistant texts (Hermes format). For tests and demos."""

    model_id = "scripted"

    def __init__(self, responses):
        self.responses = list(responses)
        self.i = 0
        self.seen = []          # the message lists the agent sent, for tests
        self.prefixes = []      # forced reply prefixes, for tests

    def generate(self, messages, tools, prefix: str | None = None) -> LLMReply:
        self.seen.append([dict(m) for m in messages])
        self.prefixes.append(prefix)
        text = self.responses[min(self.i, len(self.responses) - 1)]
        self.i += 1
        thought, calls, err, repaired = parse_tool_calls(text)
        n_prompt = sum(len(str(m.get("content", ""))) // 4 for m in messages)
        return LLMReply(text, thought, calls, err, repaired, n_prompt, len(text) // 4, 0.0,
                        {"role": "assistant", "content": text})

    tool_message = staticmethod(HFBackend.tool_message)


class OpenAICompatBackend:
    """OpenAI-compatible /chat/completions endpoint with native tool calling."""

    def __init__(self, model_id: str, base_url: str = "http://localhost:11434/v1",
                 api_key: str = "none", max_new_tokens: int = 320):
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.max_new_tokens = max_new_tokens

    def generate(self, messages, tools, prefix: str | None = None) -> LLMReply:
        """prefix is ignored: chat endpoints do not support forcing the reply start."""
        import urllib.request

        payload = {"model": self.model_id, "messages": messages,
                   "temperature": 0, "max_tokens": self.max_new_tokens}
        if tools:
            payload["tools"] = tools
        body = json.dumps(payload).encode()
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.loads(r.read())
        msg = data["choices"][0]["message"]
        usage = data.get("usage", {})
        text = msg.get("content") or ""
        calls, err = [], None
        for tc in msg.get("tool_calls") or []:
            try:
                calls.append(ToolCall(tc["function"]["name"],
                                      _coerce_args(tc["function"].get("arguments")),
                                      tc.get("id") or "call_x"))
            except (json.JSONDecodeError, KeyError) as e:
                err = f"Could not parse tool call: {e}"
        repaired = False
        thought = text
        if not calls:
            thought, calls, err, repaired = parse_tool_calls(text)
        assistant = {"role": "assistant", "content": text}
        if msg.get("tool_calls"):
            assistant["tool_calls"] = msg["tool_calls"]
        return LLMReply(text, thought, calls, err, repaired, usage.get("prompt_tokens", 0),
                        usage.get("completion_tokens", 0), time.time() - t0, assistant)

    @staticmethod
    def tool_message(call: ToolCall, content: str) -> dict:
        return {"role": "tool", "tool_call_id": call.id, "content": content}


def make_backend(kind: str, model_id: str | None = None, **kw):
    if kind == "hf":
        return HFBackend(model_id or "Qwen/Qwen2.5-7B-Instruct", **kw)
    if kind == "openai":
        return OpenAICompatBackend(model_id or "qwen2.5:7b", **kw)
    raise ValueError(f"unknown backend {kind!r}")
