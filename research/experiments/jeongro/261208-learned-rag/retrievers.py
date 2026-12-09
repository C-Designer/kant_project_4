"""조각 검색기(BM25·임베딩), 두 순위를 합치는 RRF, Qwen3 리랭커. 기본값은 공통 설정(config/rag-research.yaml)이다.
검색 결과는 모두 조각 번호(SearchCorpus.chunks 안 위치)와 점수의 목록이다. torch는 Colab·점검 환경에서만 부른다."""

from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from research.evaluation.run_dev import terms

# Qwen3-Reranker 모델 카드의 형식 그대로다. 마지막 자리의 yes/no 확률로 점수를 낸다
RERANK_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    'the Query and the Instruct provided. Note that the answer can only be "yes" or '
    '"no".<|im_end|>\n<|im_start|>user\n'
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RERANK_PAIR_TEMPLATE = (
    "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"
)


# 조각 번호와 그 검색 점수.
# 예: 검색기·RRF·리랭커가 모두 이 모양으로 순위를 돌려준다.
@dataclass(frozen=True)
class ScoredChunk:
    index: int
    score: float


# 팀 기준선과 같은 BM25(어절 + 한글 음절 bigram). 점수가 0보다 큰 조각만 남긴다.
# 예: Bm25Retriever(index_texts).search(질문, 20)
class Bm25Retriever:
    # 색인용 글 목록으로 BM25 색인을 만든다. k1·b·epsilon 기본값은 공통 설정과 같다.
    # 예: 기본 색인과 맥락 보강 색인을 따로 만들 때.
    def __init__(
        self,
        index_texts: list[str],
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ):
        tokenized_texts = [terms(text) for text in index_texts]
        self.bm25 = BM25Okapi(tokenized_texts, k1=k1, b=b, epsilon=epsilon)

    # 점수 높은 순으로 top_k개 돌려준다. 같은 점수는 말뭉치 조각 순서를 따른다.
    # 예: 하이브리드의 BM25 쪽 후보 20개를 뽑을 때.
    def search(self, query: str, top_k: int) -> list[ScoredChunk]:
        scores = self.bm25.get_scores(terms(query))
        positive_indices = np.flatnonzero(scores > 0)
        order = np.argsort(-scores[positive_indices], kind="stable")[:top_k]
        return [ScoredChunk(int(i), float(scores[i])) for i in positive_indices[order]]


# 문장 임베딩 검색기. 조각을 한 번 임베딩해 두고 질문과의 내적(정규화했으니 코사인)으로 찾는다.
# 예: DenseRetriever(model, index_texts, query_instruction).search(질문, 20)
class DenseRetriever:
    # 조각 글을 모두 임베딩해 둔다. 조각 쪽에는 지시문을 붙이지 않는다(모델 카드, 공통 설정).
    # 예: 기성 모델과 학습한 모델로 색인을 따로 만들 때.
    def __init__(
        self,
        model,
        index_texts: list[str],
        query_instruction: str,
        batch_size: int = 32,
    ):
        self.model = model
        self.query_prompt = to_query_prompt(query_instruction)
        self.batch_size = batch_size
        self.chunk_vectors = self._encode(index_texts, prompt=None)

    # 질문 하나를 임베딩해 top_k 조각을 돌려준다. 같은 점수는 말뭉치 조각 순서를 따른다.
    # 예: 지연(ms)을 질문 하나씩 잴 때.
    def search(self, query: str, top_k: int) -> list[ScoredChunk]:
        query_vector = self._encode([query], prompt=self.query_prompt)[0]
        similarities = self.chunk_vectors @ query_vector
        order = np.argsort(-similarities, kind="stable")[:top_k]
        return [ScoredChunk(int(i), float(similarities[i])) for i in order]

    # 글 목록을 L2 정규화된 float32 벡터로 바꾼다.
    # 예: 조각 색인(prompt 없음)과 질문(지시문 붙임) 모두에 쓴다.
    def _encode(self, texts: list[str], prompt: str | None) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            prompt=prompt,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 1000,
        )
        return vectors.astype(np.float32)


# 임베딩 지시문을 모델 카드 형식의 질문 앞머리로 만든다.
# 예: 검색과 학습(train_embedding.py)이 같은 앞머리를 쓰게 할 때.
def to_query_prompt(query_instruction: str) -> str:
    return f"Instruct: {query_instruction}\nQuery:"


# 여러 순위를 RRF로 합친다. 점수는 순위마다 가중치/(k+등수)의 합이고, 같으면 말뭉치 조각 순서다.
# 예: fuse_by_rrf([bm25_후보, 임베딩_후보], top_k=20, rrf_k=60). 가중치를 안 주면 모두 1이다
def fuse_by_rrf(
    rankings: list[list[ScoredChunk]],
    top_k: int,
    rrf_k: int = 60,
    weights: list[float] | None = None,
) -> list[ScoredChunk]:
    ranking_weights = weights or [1.0] * len(rankings)
    fused_scores: dict[int, float] = {}
    for ranking, weight in zip(rankings, ranking_weights):
        for rank, scored_chunk in enumerate(ranking, start=1):
            previous_score = fused_scores.get(scored_chunk.index, 0.0)
            fused_scores[scored_chunk.index] = previous_score + weight / (rrf_k + rank)
    ordered = sorted(fused_scores.items(), key=lambda item: (-item[1], item[0]))
    return [ScoredChunk(index, score) for index, score in ordered[:top_k]]


# 문장 임베딩 모델을 불러온다. 마지막 토큰 풀링이라 왼쪽 패딩으로 맞추고 입력 길이를 자른다.
# 예: 기성 Qwen3-Embedding이나 train_embedding.py가 저장한 폴더를 불러올 때.
def load_embedding_model(
    name_or_path: str,
    revision: str | None = None,
    is_bfloat16: bool = False,
    max_input_tokens: int = 512,
):
    import torch  # 무거운 패키지라 Colab·점검 환경에서만 설치한다
    from sentence_transformers import SentenceTransformer

    model_kwargs = {"dtype": torch.bfloat16 if is_bfloat16 else torch.float32}
    model = SentenceTransformer(
        name_or_path,
        revision=revision,
        model_kwargs=model_kwargs,
        tokenizer_kwargs={"padding_side": "left"},
    )
    model.max_seq_length = max_input_tokens
    return model


# Qwen3-Reranker. 질문·조각 쌍마다 '근거가 맞다(yes)' 확률을 0~1 점수로 낸다.
# 예: Qwen3Reranker("Qwen/Qwen3-Reranker-0.6B", instruction=지시문).rerank(...)
class Qwen3Reranker:
    # 모델·토크나이저를 왼쪽 패딩으로 불러오고 yes/no 토큰 번호를 찾아 둔다.
    # 예: 평가에서 한 번만 만든다.
    def __init__(
        self,
        name_or_path: str,
        instruction: str,
        revision: str | None = None,
        settings: dict | None = None,
    ):
        import torch  # 무거운 패키지라 Colab·점검 환경에서만 설치한다
        from transformers import AutoTokenizer

        reranker_settings = {
            "max_input_tokens": 1024,
            "batch_size": 8,
            "is_bfloat16": False,
        }
        reranker_settings.update(settings or {})
        self.torch = torch
        self.instruction = instruction
        self.tokenizer = AutoTokenizer.from_pretrained(
            name_or_path,
            revision=revision,
            padding_side="left",
            truncation_side="right",
        )
        self.model = _load_reranker_model(name_or_path, revision, reranker_settings)
        self.yes_token_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.no_token_id = self.tokenizer.convert_tokens_to_ids("no")
        self.prefix_ids = self.tokenizer.encode(RERANK_PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(RERANK_SUFFIX, add_special_tokens=False)
        self.max_input_tokens = reranker_settings["max_input_tokens"]
        self.batch_size = reranker_settings["batch_size"]

    # 후보 조각을 리랭커 점수 순으로 다시 세운다. 같은 점수는 말뭉치 조각 순서를 따른다.
    # 예: 하이브리드 후보 20개의 순서만 바꿔 앞 5개를 입력 후보로 넘길 때.
    def rerank(
        self, query: str, candidates: list[ScoredChunk], index_texts: list[str]
    ) -> list[ScoredChunk]:
        documents = [index_texts[candidate.index] for candidate in candidates]
        scores = self.score(query, documents)
        rescored = [ScoredChunk(c.index, s) for c, s in zip(candidates, scores)]
        return sorted(rescored, key=lambda chunk: (-chunk.score, chunk.index))

    # 질문 하나와 조각 글 여러 개의 점수를 batch_size씩 나눠 계산한다.
    # 예: rerank가 부른다.
    def score(self, query: str, documents: list[str]) -> list[float]:
        scores = []
        for start in range(0, len(documents), self.batch_size):
            batch_documents = documents[start : start + self.batch_size]
            scores.extend(self._score_batch(query, batch_documents))
        return scores

    # 한 묶음의 쌍을 모델 카드 형식으로 만들어 마지막 자리 yes 확률을 돌려준다.
    # 예: score가 묶음마다 부른다.
    def _score_batch(self, query: str, documents: list[str]) -> list[float]:
        input_ids = [self.to_input_ids(query, document) for document in documents]
        padded = self.tokenizer.pad(
            {"input_ids": input_ids}, padding=True, return_tensors="pt"
        )
        padded = padded.to(self.model.device)
        with self.torch.no_grad():
            # 마지막 자리 점수만 계산한다. 전체 자리×15만 어휘를 만들지 않아 같은 점수로 메모리·시간을 줄인다
            last_logits = self.model(**padded, logits_to_keep=1).logits[:, -1, :]
        no_and_yes = last_logits[:, [self.no_token_id, self.yes_token_id]].float()
        return self.torch.log_softmax(no_and_yes, dim=1)[:, 1].exp().tolist()

    # 쌍 하나를 지시문·질문·조각 순으로 토큰화하고 앞뒤 고정 토큰을 붙인다. 넘치면 조각 끝을 자른다.
    # 예: _score_batch가 쌍마다 부르고, 테스트가 형식을 확인할 때도 부른다.
    def to_input_ids(self, query: str, document: str) -> list[int]:
        pair_text = RERANK_PAIR_TEMPLATE.format(
            instruction=self.instruction, query=query, document=document
        )
        room = self.max_input_tokens - len(self.prefix_ids) - len(self.suffix_ids)
        pair_ids = self.tokenizer.encode(
            pair_text, add_special_tokens=False, truncation=True, max_length=room
        )
        return self.prefix_ids + pair_ids + self.suffix_ids


# 리랭커 모델을 정해진 dtype으로 올리고 GPU가 있으면 GPU에 둔다.
# 예: Qwen3Reranker가 만들어질 때 한 번 부른다.
def _load_reranker_model(name_or_path: str, revision: str | None, settings: dict):
    import torch  # 무거운 패키지라 Colab·점검 환경에서만 설치한다
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if settings["is_bfloat16"] else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        name_or_path, revision=revision, dtype=dtype
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval()
