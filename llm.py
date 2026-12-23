"""One place that talks to the language model, so every other file stays simple.

This runs a free local model through Ollama (no account, no API key):
  brew install ollama && ollama serve && ollama pull qwen3:4b-instruct
To use Claude instead, set LLM_PROVIDER=anthropic and ANTHROPIC_API_KEY in .env.
"""
import json
import os

import config  # noqa: F401  (loads .env)
from config import MODEL

PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
# The instruct variant answers directly. Plain qwen3:4b is a "thinking" model
# that writes its reasoning into the answer even when told not to.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct")


def ask(system, user, schema=None, effort="medium", max_tokens=16000):
    """Send one request. Returns a dict if `schema` is given, otherwise text.

    `schema` is a JSON schema. Both Ollama and Claude can force the reply to
    match it (structured output), so the router never parses free text.
    """
    if PROVIDER == "anthropic":
        return _ask_claude(system, user, schema, effort, max_tokens)
    return _ask_ollama(system, user, schema, max_tokens)


def _ask_ollama(system, user, schema, max_tokens):
    import ollama

    resp = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        format=schema,           # constrain output to the JSON schema
        # num_predict caps output length: a small local model generates ~20
        # tokens/s, and left alone it can ramble for 2,000+ tokens.
        options={"temperature": 0, "num_ctx": 8192, "num_predict": min(max_tokens, 1024)},
    )
    text = resp.message.content
    # Some Ollama/Qwen3 versions still emit reasoning ending in </think>,
    # sometimes without the opening tag. Keep only what comes after it.
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return json.loads(text) if schema else text.strip()


def _ask_claude(system, user, schema, effort, max_tokens):
    import anthropic

    output_config = {"effort": effort}
    if schema:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    resp = anthropic.Anthropic().beta.messages.create(
        model=MODEL, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}],
        output_config=output_config,
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("The model declined this request.")
    text = "".join(b.text for b in resp.content if b.type == "text")
    return json.loads(text) if schema else text
