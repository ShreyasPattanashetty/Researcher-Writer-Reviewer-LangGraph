"""Local Ollama client wrapper with optional deterministic mock mode."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Optional


DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"


class OllamaClient:
    """Minimal client for calling a local Ollama model over HTTP."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 60,
        json_mode: bool = False,
    ) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        self.base_url = base_url or os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL)
        self.timeout = timeout
        self.json_mode = json_mode

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Send a chat completion request to Ollama and return the text content."""
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.2},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.json_mode:
            payload["format"] = "json"

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to reach Ollama at {self.base_url} "
                f"(is 'ollama serve' running and '{self.model}' pulled?): {exc}"
            ) from exc

        message = body.get("message") or {}
        content = message.get("content", "").strip()
        if not content:
            raise RuntimeError("Ollama returned an empty response.")
        return content


def parse_json_safely(raw_text: str) -> Optional[dict]:
    """Parse JSON from an LLM response, stripping optional markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None
