"""Client LLM unifie (OpenAI-compatible ou Anthropic) + suivi latence / tokens / cout."""
from __future__ import annotations

import json
import re
import os
import time

from .config import settings
from .tools.profiling import PROFILE


class Usage:
    """Compteur global : appels, tokens, latence, cout estime."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.latency = 0.0

    def snapshot(self) -> dict:
        return {
            "llm_calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "llm_latency_s": round(self.latency, 3),
            "cost_usd": round(
                self.prompt_tokens * settings.price_in / 1e6 + self.completion_tokens * settings.price_out / 1e6, 6
            ),
        }


USAGE = Usage()


def parse_json(text: str) -> dict:
    """Extrait un objet JSON d'une reponse LLM (tolere les blocs ```json)."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError(f"Reponse non JSON: {text[:200]!r}")
        return json.loads(m.group(0))


class LLM:
    def __init__(self, model: str | None = None, provider: str | None = None):
        self.model = model or settings.llm_model
        self.provider = provider or settings.llm_provider
        self._client = None

    def _get_client(self):
        if self._client is None:
            if self.provider == "anthropic":
                import anthropic

                self._client = anthropic.Anthropic(api_key=settings.llm_api_key)
            else:
                from openai import OpenAI

                self._client = OpenAI(api_key=settings.llm_api_key or "none", base_url=settings.llm_base_url)
        return self._client

    def complete(self, system: str, user: str, *, json_mode: bool = False, max_tokens: int = 1500,
                 temperature: float = 0.0, tag: str = "") -> str:
        client = self._get_client()
        t0 = time.perf_counter()
        if self.provider == "anthropic":
            resp = client.messages.create(
                model=self.model, system=system, max_tokens=max_tokens, temperature=temperature,
                messages=[{"role": "user", "content": user}],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            pt, ct = resp.usage.input_tokens, resp.usage.output_tokens
        else:
            kwargs = dict(
                model=self.model, temperature=temperature, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            effort = os.environ.get("FINRESEARCH_REASONING_EFFORT")   # optionnel (ex. low) ; non defini = comportement inchange
            if effort:
                kwargs["extra_body"] = {"reasoning_effort": effort}
            try:
                resp = client.chat.completions.create(**kwargs)
            except Exception:
                if not json_mode:
                    raise
                kwargs.pop("response_format")  # serveur compatible sans mode JSON
                resp = client.chat.completions.create(**kwargs)
            text = resp.choices[0].message.content or ""
            pt = getattr(resp.usage, "prompt_tokens", 0) if resp.usage else 0
            ct = getattr(resp.usage, "completion_tokens", 0) if resp.usage else 0
        USAGE.calls += 1
        USAGE.prompt_tokens += pt
        USAGE.completion_tokens += ct
        dt = time.perf_counter() - t0
        USAGE.latency += dt
        PROFILE.add(f"llm.{tag or 'other'}", dt, prompt_tokens=pt, completion_tokens=ct)
        return text

    def complete_json(self, system: str, user: str, **kw) -> dict:
        text = self.complete(system, user, json_mode=True, **kw)
        try:
            return parse_json(text)
        except ValueError:
            text = self.complete(system + "\nReturn ONLY one valid JSON object, no prose.", user, json_mode=True, **kw)
            return parse_json(text)
