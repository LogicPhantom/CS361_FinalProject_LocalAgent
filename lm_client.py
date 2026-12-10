"""Zero-dependency HTTP client for LM Studio's local OpenAI-compatible API."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


class LMStudioError(RuntimeError):
    """Raised when communicating with LM Studio fails."""


class LMStudioClient:
    """Client for LM Studio's local REST API (default: http://localhost:1234/v1)."""

    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",
        model: str | None = None,
        api_key: str = "lm-studio",
        temperature: float = 0.2,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise LMStudioError(f"LM Studio HTTP {exc.code} from {url}: {body}") from exc
        except urllib.error.URLError as exc:
            raise LMStudioError(
                f"Could not connect to LM Studio at {self.base_url}. "
                "Make sure LM Studio is running and its local server is started."
            ) from exc
        except TimeoutError as exc:
            raise LMStudioError(f"Request to LM Studio timed out after {self.timeout}s.") from exc

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LMStudioError(f"Invalid JSON response from LM Studio: {raw[:200]}") from exc

        if not isinstance(parsed, dict):
            raise LMStudioError("Unexpected non-object JSON response from LM Studio.")
        return parsed

    def list_models(self) -> list[str]:
        """Return model IDs currently served by LM Studio."""
        response = self._request("GET", "/models")
        items = response.get("data", [])
        models: list[str] = []
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    models.append(item["id"])
        return models

    def resolve_model(self) -> str:
        """Return configured model ID or auto-detect the first loaded model."""
        if self.model:
            return self.model
        models = self.list_models()
        if not models:
            raise LMStudioError(
                "No models are currently loaded in LM Studio. "
                "Load a model in LM Studio or pass --model explicitly."
            )
        self.model = models[0]
        return self.model

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Send a chat completion request and return the assistant message object."""
        model = self.resolve_model()
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        response = self._request("POST", "/chat/completions", payload)
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LMStudioError(f"LM Studio response missing choices: {response}")

        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise LMStudioError(f"LM Studio response missing message object: {choices[0]}")
        return message
