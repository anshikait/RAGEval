import os
import re
import json
import time

from groq import Groq, RateLimitError, BadRequestError
from deepeval.models import DeepEvalBaseLLM


def _get_json_schema(schema) -> dict:
    """Return a JSON schema dict compatible with both Pydantic v2 and v1."""
    if hasattr(schema, "model_json_schema"):
        return schema.model_json_schema()
    return schema.schema()


def _normalize_strict_schema(node):
    """Normalize a Pydantic JSON schema for Groq strict json_schema mode.

    Groq strict mode requires:
    - Every object with `properties` sets `additionalProperties: False`
    - Every key in `properties` is listed in `required`
    - `$ref` objects do not carry sibling keywords (e.g. `title`, `default`)
    """
    if isinstance(node, list):
        return [_normalize_strict_schema(item) for item in node]

    if not isinstance(node, dict):
        return node

    if "$ref" in node:
        return {"$ref": node["$ref"]}

    cleaned = {}
    for key, value in node.items():
        if key in ("default", "examples"):
            continue
        if key in ("$defs", "definitions") and isinstance(value, dict):
            cleaned[key] = {
                k: _normalize_strict_schema(v) for k, v in value.items()
            }
        elif key == "properties" and isinstance(value, dict):
            cleaned[key] = {
                k: _normalize_strict_schema(v) for k, v in value.items()
            }
        elif key in ("items", "additionalProperties") and isinstance(value, dict):
            cleaned[key] = _normalize_strict_schema(value)
        elif key in ("anyOf", "oneOf", "allOf", "prefixItems") and isinstance(value, list):
            cleaned[key] = [_normalize_strict_schema(item) for item in value]
        else:
            cleaned[key] = value

    if "properties" in cleaned and isinstance(cleaned["properties"], dict):
        cleaned.setdefault("type", "object")
        cleaned["additionalProperties"] = False
        cleaned["required"] = list(cleaned["properties"].keys())
    elif cleaned.get("type") == "object" and "additionalProperties" not in cleaned:
        cleaned["additionalProperties"] = False

    return cleaned


def _extract_json(text: str) -> str:
    """Strip markdown code fences and isolate the JSON object if needed."""
    stripped = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", stripped, re.IGNORECASE)
    if fence_match:
        stripped = fence_match.group(1).strip()
    if not stripped.startswith("{"):
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end > start:
            stripped = stripped[start : end + 1]
    return stripped


def _validate_schema(schema, output: str):
    cleaned = _extract_json(output)
    if hasattr(schema, "model_validate_json"):
        return schema.model_validate_json(cleaned)
    return schema.parse_raw(cleaned)


def _schema_name(schema) -> str:
    raw = getattr(schema, "__name__", None) or schema.__class__.__name__
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", raw)[:64]
    return sanitized or "response"


class GroqJudge(DeepEvalBaseLLM):

    def __init__(
        self,
        model="openai/gpt-oss-20b",
        max_completion_tokens: int = 4096,
        reasoning_effort: str = "low",
    ):
        self.model = model
        self.max_completion_tokens = max_completion_tokens
        self.reasoning_effort = reasoning_effort
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model

    def _call_with_retry(self, kwargs: dict, max_attempts: int = 5):
        for attempt in range(max_attempts):
            try:
                return self.client.chat.completions.create(**kwargs)
            except RateLimitError:
                if attempt == max_attempts - 1:
                    raise
                wait_time = 2 ** attempt
                print(f"Rate limit reached. Retrying in {wait_time}s...")
                time.sleep(wait_time)

    def generate(self, prompt: str, schema=None):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an evaluation judge. "
                    "Return only a valid JSON object. "
                    "Follow the provided output schema exactly. "
                    "Do not include markdown or explanations."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]

        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_completion_tokens": self.max_completion_tokens,
        }

        # Reasoning models (e.g. openai/gpt-oss-20b) can spend the entire default
        # completion budget thinking and emit empty content, causing json_validate_failed.
        if "gpt-oss" in self.model.lower() and self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort

        if schema is None:
            response = self._call_with_retry(kwargs)
            output = response.choices[0].message.content
            if not output:
                raise ValueError("Groq returned an empty response.")
            return output

        raw_schema = _get_json_schema(schema)
        strict_schema = _normalize_strict_schema(raw_schema)

        # Primary attempt: Groq Structured Outputs (strict json_schema)
        strict_kwargs = {
            **kwargs,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": _schema_name(schema),
                    "strict": True,
                    "schema": strict_schema,
                },
            },
        }

        try:
            response = self._call_with_retry(strict_kwargs)
            output = response.choices[0].message.content
            if not output:
                raise ValueError("Groq returned an empty response.")
            return _validate_schema(schema, output)
        except (BadRequestError, ValueError) as strict_err:
            print(
                f"Groq strict json_schema failed ({type(strict_err).__name__}: {strict_err}). "
                "Falling back to json_object mode..."
            )

        # Fallback: JSON Object Mode with schema embedded in system prompt
        fallback_messages = [
            {
                "role": "system",
                "content": (
                    messages[0]["content"]
                    + "\nYour output must be an instance matching this JSON schema "
                    "(do not return the schema itself):\n"
                    + json.dumps(raw_schema)
                ),
            },
            messages[1],
        ]
        fallback_kwargs = {
            **kwargs,
            "messages": fallback_messages,
            "response_format": {"type": "json_object"},
        }

        last_err = None
        for attempt in range(2):
            try:
                response = self._call_with_retry(fallback_kwargs)
                output = response.choices[0].message.content
                if not output:
                    raise ValueError("Groq returned an empty response.")
                return _validate_schema(schema, output)
            except (BadRequestError, ValueError) as err:
                last_err = err
                if attempt == 0:
                    print(f"JSON validation retry ({type(err).__name__})...")
                    time.sleep(1)

        # Fallback 2: No response_format (extract JSON from completion text)
        plain_kwargs = {
            **kwargs,
            "messages": fallback_messages,
        }
        try:
            response = self._call_with_retry(plain_kwargs)
            output = response.choices[0].message.content
            if not output:
                raise ValueError("Groq returned an empty response.")
            return _validate_schema(schema, output)
        except (BadRequestError, ValueError) as plain_err:
            last_err = plain_err

        raise last_err

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)

