"""말뭉치 모듈 이동(#52) 뒤에도 값이 한 곳에서 나오는지 확인한다."""
import importlib.util
from pathlib import Path

import pytest
import yaml
from tokenizers import Tokenizer

import research.evaluation.run_dev as run_dev
import scripts.freeze_splits as freeze_splits
from src.dead_community.corpus import chunking, loading
from src.dead_community.corpus.tokenizer import TOKENIZER_DIR, TOKENIZER_SHA256, ServiceTokenizer
from src.dead_community.rag import bm25


def _load_prepare_vercel_assets():
    # Vercel 빌드에서 단독 스크립트로 실행되므로 패키지가 아니라 파일 경로로 불러온다.
    spec = importlib.util.spec_from_file_location(
        "prepare_vercel_assets", Path("scripts/prepare_vercel_assets.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_vercel_asset_checksums_match_service_tokenizer():
    assert _load_prepare_vercel_assets().CHECKSUMS == TOKENIZER_SHA256


def test_old_import_paths_reexport_the_moved_objects():
    assert freeze_splits.read_rows is loading.read_rows
    assert freeze_splits.DATA is loading.DATA
    assert run_dev.terms is bm25.terms
    assert run_dev.TERM is bm25.TERM
    assert run_dev.chunks is chunking.chunks
    assert issubclass(run_dev.Inputs, ServiceTokenizer)


def test_service_tokenizer_rejects_unexpected_file(monkeypatch):
    wrong = {file: "0" * 64 for file in TOKENIZER_SHA256}
    monkeypatch.setattr("src.dead_community.corpus.tokenizer.TOKENIZER_SHA256", wrong)
    with pytest.raises(ValueError, match="Unexpected"):
        ServiceTokenizer()


def test_corpus_chunk_count_matches_research_config():
    config = yaml.safe_load(Path("config/rag-research.yaml").read_text())
    expected = config["chunking"]["expected_chunk_count"]
    tokenizer = Tokenizer.from_file(str(TOKENIZER_DIR / "tokenizer.json"))
    rows = loading.read_rows(loading.DATA / "corpus.jsonl")
    count = sum(1 for row in rows for text in chunking.chunks(row["context"], tokenizer) if text.strip())
    assert count == expected == 6204
