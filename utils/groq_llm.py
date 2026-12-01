
import os
import json

from groq import Groq
from dotenv import load_dotenv


# Load local environment variables
load_dotenv()


class GroqChatLLM:
    """
    Groq LLM wrapper for Manufacturing Asset Intelligence.

    Supports:
        - Configurable Groq models
        - System and user prompts
        - JSON structured responses
        - Configurable temperature and token limits
        - Streamlit Cloud Secrets
        - Local .env configuration
    """

    def __init__(
        self,
        model=None,
        temperature=0.2,
        max_completion_tokens=1800,
        response_format="json_object"
    ):

        # Resolve credentials
        self.api_key = self._get_secret("GROQ_API_KEY")

        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. "
                "Configure it in Streamlit Secrets or your .env file."
            )

        # Resolve model
        self.model = (
            model
            or self._get_secret("GROQ_MODEL")
            or "openai/gpt-oss-120b"
        )

        self.temperature = temperature
        self.max_completion_tokens = max_completion_tokens
        self.response_format = response_format

        # Initialize Groq client
        self.client = Groq(
            api_key=self.api_key,
            timeout=60.0,
            max_retries=2
        )

    @staticmethod
    def _get_secret(key):
        """
        Read configuration from:
        1. Environment variables
        2. Streamlit Secrets
        """

        value = os.getenv(key)

        if value:
            return value

        try:
            import streamlit as st

            value = st.secrets.get(key)

            if value:
                return value

        except Exception:
            pass

        return None

    def invoke(
        self,
        system_prompt,
        user_prompt
    ):
        """
        Send prompts to Groq and return the model response.

        Returns:
            str: Model-generated JSON response.
        """

        if not system_prompt or not user_prompt:
            raise ValueError(
                "Both system_prompt and user_prompt are required."
            )

        try:

            completion = self.client.chat.completions.create(
                model=self.model,

                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],

                temperature=self.temperature,

                max_completion_tokens=self.max_completion_tokens,

                response_format={
                    "type": self.response_format
                }
            )

            content = completion.choices[0].message.content

            if not content:
                raise ValueError(
                    "Groq returned an empty response."
                )

            # Validate JSON when JSON mode is enabled
            if self.response_format == "json_object":
                parsed_response = json.loads(content)

                if not isinstance(parsed_response, dict):
                    raise ValueError(
                        "Expected a JSON object from Groq."
                    )

            return content

        except Exception:
            # Preserve detailed exception in server logs.
            import logging

            logging.exception(
                "Groq LLM request failed. Model: %s",
                self.model
            )

            raise
