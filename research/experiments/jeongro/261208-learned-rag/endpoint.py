"""OpenAI 호환 채팅 엔드포인트(수업 Endpoint 또는 Colab vLLM)를 부르는 작은 도우미. 토큰은 환경변수에서만 읽는다.
일시 오류(429·5xx·연결 끊김)는 팀 실행기와 같게 5분까지 다시 시도하고, 그래도 안 되면 EndpointError를 낸다."""

import os
import time

import httpx

RETRYABLE_STATUS_CODES = (429, 500, 502, 503, 504)
MAX_RETRY_SECONDS = 300
REQUEST_TIMEOUT_SECONDS = 120
FIRST_WAIT_SECONDS = 2.0
MAX_WAIT_SECONDS = 30.0


# 엔드포인트 호출이 끝내 실패했다. 부르는 쪽은 이 예외 하나만 잡는다.
# 예: 맥락 만들기에서 실패한 조각을 세고 다음 실행에서 다시 만든다.
class EndpointError(RuntimeError):
    pass


# 채팅 모델 하나. ask(messages)가 답 문자열을 돌려준다.
# 예: EndpointChatModel(url, "qwen3-14b-base", {"temperature": 0.0, ...}).ask(메시지)
class EndpointChatModel:
    # 주소·호출명·생성 값을 받아 둔다. 주소가 없으면 .env의 HF_ENDPOINT_URL을 쓴다.
    # 예: 맥락 만들기·질의 재작성이 하나씩 만든다.
    def __init__(
        self,
        base_url: str | None,
        model: str,
        generation: dict,
        client: httpx.Client | None = None,
    ):
        resolved_url = base_url or os.getenv("HF_ENDPOINT_URL")
        if not resolved_url:
            raise EndpointError(
                "엔드포인트 주소가 없다(--endpoint-url 또는 .env의 HF_ENDPOINT_URL)"
            )
        self.chat_url = build_chat_url(resolved_url)
        self.model = model
        self.generation = generation
        self.token = os.getenv("HF_TOKEN")
        self.client = client or httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS)

    # 메시지를 보내고 답을 돌려준다. 일시 오류는 기다렸다 다시 보낸다.
    # 예: 조각 하나의 맥락 문장을 받을 때.
    def ask(self, messages: list[dict]) -> str:
        deadline_at = time.monotonic() + MAX_RETRY_SECONDS
        wait_seconds = FIRST_WAIT_SECONDS
        while True:
            response = self._post_or_none(messages)
            if (
                response is not None
                and response.status_code not in RETRYABLE_STATUS_CODES
            ):
                return _read_answer(response)
            if time.monotonic() + wait_seconds > deadline_at:
                raise EndpointError(
                    f"{self.chat_url}가 {MAX_RETRY_SECONDS}초 동안 답하지 않았다"
                )
            time.sleep(wait_seconds)
            wait_seconds = min(wait_seconds * 2, MAX_WAIT_SECONDS)

    # 요청 한 번을 보낸다. 연결이 끊기거나 시간이 넘으면 None(다시 시도할 대상).
    # 예: ask가 반복마다 부른다.
    def _post_or_none(self, messages: list[dict]) -> httpx.Response | None:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            return self.client.post(
                self.chat_url, headers=headers, json=self._to_payload(messages)
            )
        except httpx.TransportError:
            return None

    # 팀 서비스와 같은 모양의 요청 본문을 만든다(thinking 끔).
    # 예: _post_or_none이 부른다.
    def _to_payload(self, messages: list[dict]) -> dict:
        return {
            "model": self.model,
            "messages": messages,
            "temperature": self.generation["temperature"],
            "top_p": self.generation["top_p"],
            "seed": self.generation["seed"],
            "max_tokens": self.generation["max_new_tokens"],
            "chat_template_kwargs": {"enable_thinking": False},
        }


# 채팅 요청 주소를 만든다. 기본 주소, /v1, /v1/chat/completions 어느 것을 줘도 같은 주소가 된다.
# 예: 팀 서비스는 /v1 없는 주소를, 예전 실험은 /v1까지 넣은 주소를 썼다.
def build_chat_url(base_url: str) -> str:
    trimmed_url = base_url.rstrip("/")
    if trimmed_url.endswith("/chat/completions"):
        return trimmed_url
    if trimmed_url.endswith("/v1"):
        return trimmed_url + "/chat/completions"
    return trimmed_url + "/v1/chat/completions"


# 응답에서 답 문자열을 꺼낸다. 4xx 같은 고칠 수 없는 오류는 EndpointError로 바꾼다.
# 예: ask가 성공 응답을 받았을 때.
def _read_answer(response: httpx.Response) -> str:
    if response.status_code >= 400:
        raise EndpointError(f"HTTP {response.status_code}: {response.text[:300]}")
    try:
        return response.json()["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, ValueError) as error:
        raise EndpointError(f"응답 모양이 다르다: {response.text[:300]}") from error
