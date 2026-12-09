"""리팩터링 전 dev 315문항의 검색과 입력 조립을 고정한다.

이슈 #49의 messages에 더해 저장되는 출처의 바탕인 evidence도 해시한다.
dev 골든은 입력이 잘리지 않는 경우를 고정하고, 길이 제한은 합성 입력으로 확인한다.
골든 파일은 의도적으로 갱신할 때만, 수정하지 않은 main에서 재생성한다.
저장소 루트에서 `.venv/bin/python -m tests.test_refactor_baseline`을 실행한다.
"""

import ast
import hashlib
import json
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from langchain_core.documents import Document

from research.evaluation.questions import evaluation_questions
from scripts.freeze_splits import read_rows
from src.dead_community.prompting.packer import ContextPacker
from src.dead_community.rag.service import ReplyModel

DEV = Path("research/evaluation/dev")
PACK_GOLDEN = Path("tests/fixtures/pack-golden.json")
DEV_COUNT = 315
IMPORT_ROOTS = ("research", "scripts")
IMPORT_PREFIXES = ("research.", "scripts.")

# #54에서 learned.py 항목을 삭제한다.
ALLOWED = frozenset({
    ("src/dead_community/rag/learned.py", "research.experiments.jeongro.261208-learned-rag"),
})


def _retrieve_dev():
    prompt = yaml.safe_load(Path("prompts/community.yaml").read_text(encoding="utf-8"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RAG_RETRIEVER", "bm25")
        mp.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
        mp.delenv("LANGFUSE_SECRET_KEY", raising=False)
        model = ReplyModel(prompt)

    results = [(row, model.retrieve(row["question"])) for row in evaluation_questions("dev")]
    return model, results


@pytest.fixture(scope="module")
def dev_retrievals():
    return _retrieve_dev()


def test_bm25_ranking_matches_published_baseline(dev_retrievals):
    _, results = dev_retrievals
    actual = [(row["id"], [doc.metadata["id"] for doc in docs]) for row, docs in results]
    published = read_rows(DEV / "bm25-per-query.jsonl")
    expected = [(row["id"], row["ranked_contexts"]) for row in published]
    mismatches = [
        (observed, baseline)
        for observed, baseline in zip_longest(actual, expected, fillvalue=(None, []))
        if observed != baseline
    ]
    if mismatches:
        question_ids = [
            actual_id if actual_id == expected_id else f"{actual_id} (expected {expected_id})"
            for (actual_id, _), (expected_id, _) in mismatches[:5]
        ]
        (_, actual_contexts), (_, expected_contexts) = mismatches[0]
        pytest.fail(
            f"{len(mismatches)} BM25 ranking mismatches. First question IDs: {question_ids}\n"
            f"First mismatch context IDs: actual={actual_contexts}, expected={expected_contexts}"
        )
    assert len(actual) == DEV_COUNT


def _pack_digests(model, results):
    assignments = read_rows(DEV / "community-personas.jsonl")
    personas = {row["question_id"]: row["persona"] for row in assignments}
    digests = {}
    for row, docs in results:
        question_id, question = row["id"], row["question"]
        thread = {"post": question, "target": question, "parent": None, "recent": []}
        messages, evidence = model.pack(personas[question_id], thread, docs)
        payload = json.dumps(
            {"messages": messages, "evidence": evidence}, ensure_ascii=False, sort_keys=True
        )
        digests[question_id] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return digests


def test_pack_output_matches_golden(dev_retrievals):
    actual = _pack_digests(*dev_retrievals)
    expected = json.loads(PACK_GOLDEN.read_text(encoding="utf-8"))
    mismatches = sorted(
        qid for qid in actual.keys() | expected.keys() if actual.get(qid) != expected.get(qid)
    )
    assert not mismatches, f"Pack mismatches (question IDs): {mismatches[:5]}"
    assert len(actual) == DEV_COUNT


def test_pack_trims_thread_and_evidence_to_fit_budget():
    prompt = yaml.safe_load(Path("prompts/community.yaml").read_text(encoding="utf-8"))
    # 토크나이저 대신 사용자 메시지의 글자 수로 길이 제한을 재현한다.
    packer = ContextPacker(prompt, lambda messages: len(messages[1]["content"]), 800)
    head, middle, tail = "a" * 100, "b" * 100, "c" * 100
    thread = {
        "post": head + middle + tail,
        "target": "질문",
        "parent": None,
        "recent": ["이전 댓글" * 100, "최근 댓글" * 100],
    }
    chunk = "0123456789" * 100
    doc = Document(page_content=chunk, metadata={"id": "doc", "title": "문서"})

    messages, evidence = packer.pack("dry_joker", thread, [doc])

    assert json.loads(messages[1]["content"]) == dict(
        thread, post=head + "…" + tail, recent=[], evidence=evidence
    )
    snippet, = evidence
    assert 0 < len(snippet["text"]) < len(chunk)
    assert snippet["text"] == chunk[:len(snippet["text"])]
    assert packer.length(messages) == packer.cap


def test_reply_model_pack_delegates_to_context_packer():
    # 동결 실험은 self.prompt와 self.inputs만 가진 객체로 ReplyModel.pack을 부른다.
    prompt = yaml.safe_load(Path("prompts/community.yaml").read_text(encoding="utf-8"))

    def length(messages):
        return len(messages[1]["content"])

    def double_length(messages):
        return 2 * length(messages)

    def stand_in(length, cap):
        return SimpleNamespace(prompt=prompt, inputs=SimpleNamespace(length=length, cap=cap))

    thread = {"post": "글", "target": "질문", "parent": None, "recent": ["댓글"]}
    # 근거가 길어서 (length, 800)에서는 실제로 잘리고, (length, 1500)에서는 그대로 들어간다.
    doc = Document(page_content="근거" * 500, metadata={"id": "doc", "title": "문서"})

    result = {}
    for name, fn, cap in (("small", length, 800), ("large", length, 1500), ("double", double_length, 1500)):
        result[name] = ReplyModel.pack(stand_in(fn, cap), "dry_joker", thread, [doc])
        # 위임 결과가 ContextPacker를 직접 부른 결과와 같다.
        assert result[name] == ContextPacker(prompt, fn, cap).pack("dry_joker", thread, [doc])

    assert len(result["small"][1][0]["text"]) < len(doc.page_content)  # 한도 800: 잘림
    assert result["large"][1][0]["text"] == doc.page_content  # 한도 1500: 안 잘림
    # cap이 다르면 결과가 다르다: self.inputs.cap이 그대로 전달된다.
    assert result["small"] != result["large"]
    # length가 다르면 같은 cap에서도 결과가 다르다: self.inputs.length가 그대로 전달된다.
    assert result["double"] != result["large"]


def write_golden():
    digests = _pack_digests(*_retrieve_dev())
    assert len(digests) == DEV_COUNT
    PACK_GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    PACK_GOLDEN.write_text(
        json.dumps(digests, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def _src_import_violations():
    violations = set()
    for path in Path("src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_bytes(), filename=path.as_posix())):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                modules = [node.value] if node.value.startswith(IMPORT_PREFIXES) else []
            else:
                continue
            for module in modules:
                if module in IMPORT_ROOTS or module.startswith(IMPORT_PREFIXES):
                    violations.add((path.as_posix(), module))
    return violations


def test_src_does_not_import_research_or_scripts():
    violations = _src_import_violations()
    unexpected = sorted(violations - ALLOWED)
    stale = sorted(ALLOWED - violations)
    assert not (unexpected or stale), (
        f"Unexpected imports or literals: {unexpected}\n"
        f"Delete these entries from ALLOWED: {stale}"
    )


if __name__ == "__main__":
    write_golden()
