"""LLM client abstraction for CogMem operations."""

from __future__ import annotations

from typing import Any

from cogmem.core.config import LLMConfig


class LLMClient:
    """Abstract LLM client interface.

    Provides a unified interface for LLM calls used by CogMem operations.
    Supports OpenAI, Anthropic, and local model providers.
    """

    def __init__(self, config: LLMConfig) -> None:
        self._config = config
        self._client: Any = None
        self._init_client()

    def _init_client(self) -> None:
        """Initialize the underlying LLM client."""
        if self._config.provider == "openai":
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(
                    api_key=self._config.api_key,
                    base_url=self._config.base_url,
                )
            except ImportError:
                self._client = None
        elif self._config.provider == "anthropic":
            try:
                from anthropic import AsyncAnthropic
                self._client = AsyncAnthropic(api_key=self._config.api_key)
            except ImportError:
                self._client = None

    async def generate(self, prompt: str, model: str | None = None) -> str:
        """Generate a text response from the LLM.

        Args:
            prompt: The input prompt.
            model: Model to use (overrides config default).

        Returns:
            Generated text response.
        """
        model = model or self._config.model

        # Map 'fast' and 'reasoning' aliases
        if model == "fast":
            model = self._config.fast_model
        elif model == "reasoning":
            model = self._config.reasoning_model

        if self._client is None:
            return self._fallback_generate(prompt)

        if self._config.provider == "openai":
            return await self._openai_generate(prompt, model)
        elif self._config.provider == "anthropic":
            return await self._anthropic_generate(prompt, model)

        return self._fallback_generate(prompt)

    async def _openai_generate(self, prompt: str, model: str) -> str:
        """Generate using OpenAI API."""
        response = await self._client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1000,
        )
        return response.choices[0].message.content or ""

    async def _anthropic_generate(self, prompt: str, model: str) -> str:
        """Generate using Anthropic API."""
        response = await self._client.messages.create(
            model=model,
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text if response.content else ""

    @staticmethod
    def _fallback_generate(prompt: str) -> str:
        """Fallback generation when no LLM client is available.

        Returns a minimal JSON response that allows the system to function
        with degraded capability.
        """
        return '{"type": "context", "tags": [], "importance_hint": 0.5}'


def get_llm_client(config: LLMConfig) -> LLMClient:
    """Factory function to create an LLM client."""
    return LLMClient(config)
