"""Provider-agnostic structured LLM calls with a spend cap, cache and mock.

The LLM is only ever asked for *structure* (a JSON object matching a schema).
It never chooses songs: identifiers always come from the catalogue.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx


class LLMError(RuntimeError):
    pass


class BudgetExceeded(LLMError):
    pass


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    cost_usd: float = 0.0
    cached: bool = False


@dataclass
class BudgetGuard:
    """Estimated daily spend cap (UTC day). Exceeding it disables LLM calls until tomorrow."""
    daily_usd: float = 1.0
    price_in_per_mtok: float = 1.0
    price_out_per_mtok: float = 5.0
    spent: float = 0.0
    day: str = field(default_factory=lambda: dt.datetime.now(dt.UTC).date().isoformat())
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _roll(self):
        today = dt.datetime.now(dt.UTC).date().isoformat()
        if today != self.day:
            self.day, self.spent = today, 0.0

    def check(self):
        with self.lock:
            self._roll()
            if self.spent >= self.daily_usd:
                raise BudgetExceeded(f'Daily LLM budget of ${self.daily_usd:.2f} reached')

    def charge(self, usage: Usage) -> float:
        cost = usage.input_tokens / 1e6 * self.price_in_per_mtok + usage.output_tokens / 1e6 * self.price_out_per_mtok
        with self.lock:
            self._roll()
            self.spent += cost
        return cost


class LLMClient:
    provider = 'base'

    def __init__(self, budget: BudgetGuard | None = None, cache_size: int = 512):
        self.budget = budget or BudgetGuard()
        self.cache: OrderedDict[str, tuple[dict, Usage]] = OrderedDict()
        self.cache_size = cache_size
        self.calls = 0

    def complete_json(self, system: str, user: str, schema: dict, name: str) -> tuple[dict, Usage]:
        key = hashlib.sha256(json.dumps([self.provider, system, user, schema, name]).encode()).hexdigest()
        if key in self.cache:
            self.cache.move_to_end(key)
            data, usage = self.cache[key]
            return data, Usage(usage.input_tokens, usage.output_tokens, 0.0, 0.0, cached=True)
        self.budget.check()
        started = time.perf_counter()
        data, usage = self._call(system, user, schema, name)
        usage.seconds = time.perf_counter() - started
        usage.cost_usd = self.budget.charge(usage)
        self.calls += 1
        self.cache[key] = (data, usage)
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        try:
            from music.api.observability import LLM_CALLS, LLM_SPEND
            LLM_CALLS.labels(self.provider, 'ok').inc(); LLM_SPEND.labels(self.provider).inc(usage.cost_usd)
        except Exception:  # noqa: BLE001,S110 - metrics are optional outside the API
            pass
        return data, usage

    def _call(self, system: str, user: str, schema: dict, name: str) -> tuple[dict, Usage]:
        raise NotImplementedError


class AnthropicClient(LLMClient):
    """Anthropic Messages API with a forced tool call for structured output."""
    provider = 'anthropic'

    def __init__(self, api_key: str, model: str = 'claude-haiku-5-5', base_url: str | None = None, timeout: float = 20, **kw):
        super().__init__(**kw)
        self.api_key, self.model = api_key, model or 'claude-haiku-5-5'
        self.url = (base_url or 'https://api.anthropic.com').rstrip('/') + '/v1/messages'
        self.timeout = timeout

    def _call(self, system, user, schema, name):
        body = {'model': self.model, 'max_tokens': 800, 'system': system, 'messages': [{'role': 'user', 'content': user}],
                'tools': [{'name': name, 'description': 'Return the structured result.', 'input_schema': schema}],
                'tool_choice': {'type': 'tool', 'name': name}}
        response = httpx.post(self.url, json=body, timeout=self.timeout,
                              headers={'x-api-key': self.api_key, 'anthropic-version': '2023-06-01'})
        if response.status_code != 200:
            raise LLMError(f'Anthropic API {response.status_code}: {response.text[:200]}')
        payload = response.json()
        blocks = [b for b in payload.get('content', []) if b.get('type') == 'tool_use']
        if not blocks:
            raise LLMError('No structured output returned')
        usage = payload.get('usage', {})
        return blocks[0]['input'], Usage(usage.get('input_tokens', 0), usage.get('output_tokens', 0))


class OpenAICompatibleClient(LLMClient):
    """Any /chat/completions endpoint with JSON-schema output (OpenAI, Groq, OpenRouter, Ollama…)."""
    provider = 'openai'

    def __init__(self, api_key: str | None, model: str, base_url: str | None = None, timeout: float = 20, **kw):
        super().__init__(**kw)
        if not model:
            raise LLMError('LLM_MODEL is required for the openai provider')
        self.api_key, self.model = api_key, model
        self.url = (base_url or 'https://api.openai.com/v1').rstrip('/') + '/chat/completions'
        self.timeout = timeout

    def _call(self, system, user, schema, name):
        body = {'model': self.model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                'response_format': {'type': 'json_schema', 'json_schema': {'name': name, 'schema': schema, 'strict': False}},
                'temperature': 0}
        headers = {'authorization': f'Bearer {self.api_key}'} if self.api_key else {}
        response = httpx.post(self.url, json=body, timeout=self.timeout, headers=headers)
        if response.status_code != 200:
            raise LLMError(f'LLM API {response.status_code}: {response.text[:200]}')
        payload = response.json()
        try:
            data = json.loads(payload['choices'][0]['message']['content'])
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            raise LLMError(f'Unparseable structured output: {exc}') from exc
        usage = payload.get('usage', {})
        return data, Usage(usage.get('prompt_tokens', 0), usage.get('completion_tokens', 0))


class MockClient(LLMClient):
    """Deterministic stand-in for tests and CI: a function of (name, user) → dict, or raise."""
    provider = 'mock'

    def __init__(self, responder: Callable[[str, str], dict] | None = None, **kw):
        super().__init__(**kw)
        self.responder = responder or (lambda name, user: {})

    def _call(self, system, user, schema, name):
        result = self.responder(name, user)
        if isinstance(result, Exception):
            raise result
        return result, Usage(len(system + user) // 4, len(json.dumps(result)) // 4)


def client_from_settings(settings) -> LLMClient | None:
    budget = BudgetGuard(daily_usd=settings.llm_daily_budget_usd)
    if settings.llm_provider == 'anthropic' and settings.llm_api_key:
        return AnthropicClient(settings.llm_api_key, settings.llm_model, settings.llm_base_url, budget=budget)
    if settings.llm_provider == 'openai' and (settings.llm_api_key or settings.llm_base_url):
        return OpenAICompatibleClient(settings.llm_api_key, settings.llm_model, settings.llm_base_url, budget=budget)
    if settings.llm_provider == 'mock':
        return MockClient(budget=budget)
    return None
