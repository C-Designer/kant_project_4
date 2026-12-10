"""환경변수를 한 곳에서 읽는다. .env는 app.py의 load_dotenv()가 os.environ에 채운다."""
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # 빈 값은 설정하지 않은 것으로 본다(예전 `os.getenv(X) or 기본값`과 같다).
    model_config = SettingsConfigDict(env_ignore_empty=True, extra="ignore")

    hf_endpoint_url: str | None = None
    hf_token: str | None = Field(default=None, repr=False)
    service_model: str = "qwen3-14b-base"
    # bm25 또는 learned. 값 검사는 rag/pipeline.py의 build_retriever가 한다.
    rag_retriever: str = "bm25"
    rag_min_reranker_score: float = Field(0.4, ge=0, le=1)
    # 접속 문자열에 비밀번호가 들어 있어 repr에서 뺀다.
    database_url: str | None = Field(default=None, repr=False)
    postgres_url: str | None = Field(default=None, repr=False)
    board_db: str | None = None
    vercel: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = Field(default=None, repr=False)
    langfuse_host: str | None = None

    @property
    def endpoint_configured(self):
        return bool(self.hf_endpoint_url and self.hf_token)

    @property
    def langfuse_configured(self):
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def board_database_url(self):
        return self.database_url or self.postgres_url


def get_settings():
    # 캐시하지 않는다. 호출 시점의 환경변수를 읽어야 테스트의 monkeypatch.setenv가 먹는다.
    return Settings()
