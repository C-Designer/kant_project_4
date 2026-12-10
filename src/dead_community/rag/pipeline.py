"""설정에 맞는 검색기 하나만 만든다."""
from .bm25_retriever import build_bm25_retriever


def build_retriever(settings, tokenizer):
    """(검색기 이름, 검색기)를 돌려준다. bm25면 색인을 만들고, learned면 만들지 않는다."""
    name = settings.rag_retriever
    if name not in ("bm25", "learned"):
        raise ValueError("RAG_RETRIEVER must be bm25 or learned")
    if name == "learned":
        from .learned import load_learned_retriever
        return name, load_learned_retriever(tokenizer, min_reranker_score=settings.rag_min_reranker_score)
    return name, build_bm25_retriever(tokenizer)
