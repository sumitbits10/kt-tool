"""LLM clients for the KT & Debug Assistant.

Supports both local Ollama and Google Gemini API.
"""

import logging
import httpx

logger = logging.getLogger(__name__)


class OllamaClient:
    """Interface with the local Ollama server for text generation."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "mistral"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        payload: dict = {"model": self.model, "prompt": prompt, "stream": False}
        if system_prompt:
            payload["system"] = system_prompt
        response = httpx.post(
            f"{self.base_url}/api/generate", json=payload, timeout=1800.0
        )
        response.raise_for_status()
        return response.json().get("response", "")

    def is_available(self) -> bool:
        try:
            response = httpx.get(f"{self.base_url}/api/tags", timeout=5.0)
            if response.status_code != 200:
                return False
            models = [m["name"] for m in response.json().get("models", [])]
            return any(self.model in m for m in models)
        except (httpx.RequestError, Exception):
            return False

    def list_models(self) -> list[str]:
        try:
            response = httpx.get(f"{self.base_url}/api/tags", timeout=5.0)
            response.raise_for_status()
            return [m["name"] for m in response.json().get("models", [])]
        except (httpx.RequestError, Exception):
            return []


class GeminiClient:
    """Interface with Google Gemini API for text generation."""

    API_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash"):
        self.api_key = api_key
        self.model = model

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        import time
        url = f"{self.API_URL}/{self.model}:generateContent?key={self.api_key}"
        contents = []
        if system_prompt:
            contents.append({"role": "user", "parts": [{"text": system_prompt}]})
            contents.append({"role": "model", "parts": [{"text": "Understood. I will follow these instructions."}]})
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        payload = {"contents": contents}

        for attempt in range(3):
            response = httpx.post(url, json=payload, timeout=120.0)
            if response.status_code == 429:
                wait = 2 ** attempt * 10  # 10s, 20s, 40s
                logger.warning("Gemini rate limited (429). Retrying in %ds...", wait)
                time.sleep(wait)
                continue
            response.raise_for_status()
            data = response.json()
            try:
                return data["candidates"][0]["content"]["parts"][0]["text"]
            except (KeyError, IndexError):
                logger.error("Unexpected Gemini response: %s", data)
                return "Error: Could not parse Gemini response."

        return "Error: Gemini rate limit exceeded. Please wait a minute and try again."

    def is_available(self) -> bool:
        """Gemini is considered available if we have an API key.
        The actual connectivity is verified on first generate() call."""
        return bool(self.api_key)

    def list_models(self) -> list[str]:
        return [self.model]


class GroqClient:
    """Interface with Groq API for fast LLM inference."""

    API_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile"):
        self.api_key = api_key
        self.model = model

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        import time
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {"model": self.model, "messages": messages, "temperature": 0.3}

        for attempt in range(3):
            response = httpx.post(self.API_URL, headers=headers, json=payload, timeout=120.0)
            if response.status_code == 429:
                wait = 2 ** attempt * 10
                logger.warning("Groq rate limited (429). Retrying in %ds...", wait)
                time.sleep(wait)
                continue
            response.raise_for_status()
            data = response.json()
            try:
                return data["choices"][0]["message"]["content"]
            except (KeyError, IndexError):
                logger.error("Unexpected Groq response: %s", data)
                return "Error: Could not parse Groq response."

        return "Error: Groq rate limit exceeded. Please wait and try again."

    def is_available(self) -> bool:
        return bool(self.api_key)

    def list_models(self) -> list[str]:
        return [self.model]


class AccentureGenAIClient:
    """Interface with Accenture's internal GenAI API.

    Authenticates via Azure AD OAuth2 (client_credentials), then calls
    the Accenture GenAI gateway for chat completions.

    Required environment variables:
      ACCENTURE_TENANT_ID     - Azure AD tenant ID
      ACCENTURE_CLIENT_ID     - OAuth2 client ID
      ACCENTURE_CLIENT_SECRET - OAuth2 client secret
      ACCENTURE_SCOPE         - OAuth2 scope (api://.../.default)
      ACCENTURE_LLM_URL       - Full GenAI ChatCompletion endpoint URL
      ACCENTURE_X_AUTHCODE    - X-AuthCode header value
      ACCENTURE_X_USERID      - X-UserId header value
    """

    def __init__(self) -> None:
        import os
        self.tenant_id = os.environ.get("ACCENTURE_TENANT_ID", "")
        self.client_id = os.environ.get("ACCENTURE_CLIENT_ID", "")
        self.client_secret = os.environ.get("ACCENTURE_CLIENT_SECRET", "")
        self.scope = os.environ.get("ACCENTURE_SCOPE", "")
        self.llm_url = os.environ.get("ACCENTURE_LLM_URL", "")
        self.x_authcode = os.environ.get("ACCENTURE_X_AUTHCODE", "")
        self.x_userid = os.environ.get("ACCENTURE_X_USERID", "")
        self.model = "accenture-genai"
        self._token: str = ""
        self._token_expiry: float = 0

    def _get_token(self) -> str:
        """Obtain or refresh the OAuth2 bearer token."""
        import time
        if self._token and time.time() < self._token_expiry - 60:
            return self._token

        token_url = (
            f"https://login.microsoftonline.com/{self.tenant_id}/oauth2/v2.0/token"
        )
        data = {
            "grant_type": "client_credentials",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "scope": self.scope,
        }
        response = httpx.post(token_url, data=data, timeout=30.0)
        response.raise_for_status()
        token_data = response.json()
        self._token = token_data["access_token"]
        self._token_expiry = time.time() + token_data.get("expires_in", 3600)
        logger.info("Accenture GenAI token refreshed, expires in %ds", token_data.get("expires_in", 3600))
        return self._token

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        import time
        token = self._get_token()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "X-AuthCode": self.x_authcode,
            "X-UserId": self.x_userid,
        }

        # Use the context field for system instructions + retrieved code chunks
        # and multicontent text for the user's actual question
        context_text = ""
        if system_prompt:
            context_text = system_prompt

        # The prompt contains context blocks + user query
        # Split them: everything before "User Query:" is context, after is the question
        user_question = prompt
        extra_context = ""
        if "User Query:" in prompt:
            parts = prompt.split("User Query:", 1)
            extra_context = parts[0].strip()
            user_question = parts[1].strip()

        if extra_context:
            context_text += "\n\nRELEVANT CODE CONTEXT:\n" + extra_context

        payload = {
            "callbackurl": "",
            "context": context_text,
            "example": [
                {
                    "user_input": "What is this application?",
                    "ai_output": "Based on the code context provided, I will analyze the application architecture and explain its purpose, components, and how they interact."
                }
            ],
            "question": user_question,
        }

        logger.info("Accenture GenAI request: context=%d chars, question=%d chars",
                     len(context_text), len(user_question))

        for attempt in range(3):
            response = httpx.post(
                self.llm_url, headers=headers, json=payload, timeout=120.0
            )
            if response.status_code == 429:
                wait = 2 ** attempt * 10
                logger.warning("Accenture GenAI rate limited. Retrying in %ds...", wait)
                time.sleep(wait)
                continue
            if response.status_code == 401:
                logger.warning("Token expired, refreshing...")
                self._token = ""
                token = self._get_token()
                headers["Authorization"] = f"Bearer {token}"
                continue
            response.raise_for_status()
            data = response.json()
            logger.info("Accenture GenAI response keys: %s", list(data.keys()) if isinstance(data, dict) else type(data))

            # Try to extract the response text
            if isinstance(data, str):
                return data
            if isinstance(data, dict):
                # Common response patterns
                for key in ("response", "output", "text", "content", "result", "message", "answer"):
                    if key in data:
                        val = data[key]
                        if isinstance(val, str) and len(val) > 5:
                            return val
                        if isinstance(val, list) and val:
                            return str(val[0])
                        if isinstance(val, dict) and "text" in val:
                            return val["text"]
                # Nested patterns
                if "choices" in data:
                    try:
                        return data["choices"][0]["message"]["content"]
                    except (KeyError, IndexError):
                        pass
                if "candidates" in data:
                    try:
                        return data["candidates"][0]["content"]["parts"][0]["text"]
                    except (KeyError, IndexError):
                        pass
                if "multicontent" in data:
                    try:
                        for item in data["multicontent"]:
                            if item.get("type") == "text" and item.get("text"):
                                return item["text"]
                    except (KeyError, TypeError):
                        pass
                # Fallback: return the whole response as string for debugging
                logger.warning("Unknown response format, returning raw: %s", str(data)[:500])
                return str(data)

            return str(data)

        return "Error: Accenture GenAI request failed after retries."

    def is_available(self) -> bool:
        return bool(self.llm_url and self.client_id and self.client_secret)

    def list_models(self) -> list[str]:
        return [self.model]
