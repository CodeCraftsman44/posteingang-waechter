"""Free alternative to the Anthropic API: runs the chatbot LLM on the local GPU (e.g. Colab T4).

LocalClient offers the same call as the Anthropic client, client.messages.create(...),
so agent.py and all its checks work with both.
"""

import json
import os
import re
from functools import lru_cache
from types import SimpleNamespace as NS

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "Qwen/Qwen2.5-3B-Instruct")


@lru_cache(maxsize=1)
def load():
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL, dtype=dtype).to(device).eval()
    return tokenizer, model


def clean(text):
    """Removes control tokens like <|im_start|>, otherwise a customer could fake a system message."""
    return re.sub(r"<\|[^|>]*\|>", "", text)


def to_chat(system, messages):
    """Anthropic message format -> Qwen chat format"""
    chat = [{"role": "system", "content": system}]
    for m in messages:
        if isinstance(m["content"], str):
            chat.append({"role": m["role"], "content": clean(m["content"])})
        elif m["role"] == "assistant":
            text = " ".join(b.text for b in m["content"] if b.type == "text")
            calls = [{"type": "function", "function": {"name": b.name, "arguments": b.input}}
                     for b in m["content"] if b.type == "tool_use"]
            chat.append({"role": "assistant", "content": text, **({"tool_calls": calls} if calls else {})})
        else:  # results of the tool calls
            chat += [{"role": "tool", "content": clean(r["content"])} for r in m["content"]]
    return chat


def parse(answer, step):
    """Splits the model's answer into text and proposed tool calls."""
    blocks = []
    text = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", answer, flags=re.S).strip()
    if text:
        blocks.append(NS(type="text", text=text))
    for i, raw in enumerate(re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", answer, flags=re.S)):
        try:
            call = json.loads(raw)
            name, args = str(call["name"]), call.get("arguments") or {}
        except (ValueError, KeyError, TypeError, AttributeError):
            continue  # not a valid call, so nothing is executed
        if isinstance(args, dict):
            blocks.append(NS(type="tool_use", id=f"call_{step}_{i}", name=name, input=args))
    return blocks


class LocalClient:
    def __init__(self):
        self.messages = self  # so that client.messages.create(...) works

    def create(self, *, system, tools, messages, max_tokens=512, **_):
        tokenizer, model = load()
        functions = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                       "parameters": t["input_schema"]}} for t in tools]
        prompt = tokenizer.apply_chat_template(to_chat(system, messages), tools=functions,
                                               tokenize=False, add_generation_prompt=True)
        x = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**x, max_new_tokens=min(max_tokens, 512), do_sample=False)
        answer = tokenizer.decode(out[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
        return NS(content=parse(answer, len(messages)))
