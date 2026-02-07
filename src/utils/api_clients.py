"""
API client wrappers for LLM judge calls.

Provides retry-capable wrappers around OpenAI and Anthropic APIs
used for generating LLM-as-a-judge evaluations.
"""

import logging
import os
import time
from typing import Optional

logger = logging.getLogger(__name__)

# API retry configuration
API_MAX_RETRY = 16
API_RETRY_SLEEP = 10
API_ERROR_OUTPUT = "$ERROR$"


def chat_completion_openai(
    model: str,
    messages: list,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
) -> str:
    """Send a chat completion request to the OpenAI API with retry logic.

    Args:
        model: OpenAI model name (e.g., "gpt-4").
        messages: List of message dicts in OpenAI chat format.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens in the response.
        api_key: Optional API key override (uses OPENAI_API_KEY env var if None).
        api_base: Optional API base URL override.

    Returns:
        The assistant's response text, or API_ERROR_OUTPUT on failure.
    """
    import openai

    client_kwargs = {}
    if api_key:
        client_kwargs["api_key"] = api_key
    elif os.environ.get("OPENAI_API_KEY"):
        client_kwargs["api_key"] = os.environ["OPENAI_API_KEY"]
    if api_base:
        client_kwargs["base_url"] = api_base

    client = openai.OpenAI(**client_kwargs)

    output = API_ERROR_OUTPUT
    for attempt in range(API_MAX_RETRY):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                n=1,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            output = response.choices[0].message.content
            break
        except openai.APIError as e:
            logger.warning(
                "OpenAI API error (attempt %d/%d): %s",
                attempt + 1,
                API_MAX_RETRY,
                e,
            )
            time.sleep(API_RETRY_SLEEP)

    return output


def chat_completion_anthropic(
    model: str,
    messages: list,
    system_prompt: str = "",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    api_key: Optional[str] = None,
) -> str:
    """Send a message to the Anthropic API with retry logic.

    Args:
        model: Anthropic model name (e.g., "claude-3-opus-20240229").
        messages: List of message dicts in Anthropic format.
        system_prompt: System prompt string.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens in the response.
        api_key: Optional API key override (uses ANTHROPIC_API_KEY env var if None).

    Returns:
        The assistant's response text, or API_ERROR_OUTPUT on failure.
    """
    import anthropic

    if api_key is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")

    client = anthropic.Anthropic(api_key=api_key)

    output = API_ERROR_OUTPUT
    for attempt in range(API_MAX_RETRY):
        try:
            response = client.messages.create(
                model=model,
                system=system_prompt,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            output = response.content[0].text
            break
        except anthropic.APIError as e:
            logger.warning(
                "Anthropic API error (attempt %d/%d): %s",
                attempt + 1,
                API_MAX_RETRY,
                e,
            )
            time.sleep(API_RETRY_SLEEP)

    return output.strip()
