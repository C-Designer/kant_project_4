"""HF 엔드포인트의 /v1/chat/completions 호출."""
import httpx

from ..settings import get_settings


class ChatClient:
    def __init__(self, model, config):
        self.model = model
        self.config = config

    def check(self):
        """엔드포인트 설정이 없으면 검색·span 전에 RuntimeError를 낸다."""
        settings = get_settings()
        if not settings.endpoint_configured:
            raise RuntimeError("Endpoint configuration missing")
        return settings.hf_endpoint_url, settings.hf_token

    def complete(self, messages, *, temperature=None, top_p=None, max_tokens=None):
        url, token = self.check()
        payload = {
            "model": self.model, "messages": messages, "chat_template_kwargs": {"enable_thinking": False},
            "temperature": self.config["temperature"] if temperature is None else temperature,
            "top_p": self.config["top_p"] if top_p is None else top_p,
            "max_tokens": self.config["service_context"]["max_new_tokens"] if max_tokens is None else max_tokens,
        }
        if temperature is None and top_p is None:
            payload["seed"] = self.config["seed"]
        response = httpx.post(url.rstrip("/") + "/v1/chat/completions",
            headers={"Authorization": "Bearer " + token}, timeout=120, json=payload)
        response.raise_for_status()
        answer = response.json()["choices"][0]["message"]["content"].strip()
        if not answer:
            raise ValueError("Empty model reply")
        return answer
