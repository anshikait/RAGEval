
import os
import json
import time

from groq import Groq, RateLimitError
from deepeval.models import DeepEvalBaseLLM


class GroqJudge(DeepEvalBaseLLM):

    def __init__(self, model="openai/gpt-oss-20b"):
        self.model = model
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model

    def generate(self, prompt: str, schema=None):

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an evaluation judge. "
                    "Return only a valid JSON object. "
                    "Follow the provided output schema exactly. "
                    "Do not include markdown or explanations."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
        }

        if schema is not None:
            json_schema = schema.model_json_schema()

            messages[0]["content"] += (
                "\nYour output must follow this JSON schema:\n"
                + json.dumps(json_schema)
            )

            # JSON Object Mode
            kwargs["response_format"] = {
                "type": "json_object"
            }

        max_attempts = 5

        for attempt in range(max_attempts):
            try:
                response = self.client.chat.completions.create(**kwargs)
                break

            except RateLimitError:
                if attempt == max_attempts - 1:
                    raise

                wait_time = 2 ** attempt
                print(f"Rate limit reached. Retrying in {wait_time}s...")
                time.sleep(wait_time)

        output = response.choices[0].message.content

        if not output:
            raise ValueError("Groq returned an empty response.")

        if schema is None:
            return output

        # Validate JSON against DeepEval's expected Pydantic model
        if hasattr(schema, "model_validate_json"):
            return schema.model_validate_json(output)

        return schema.parse_raw(output)

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)
