from types import SimpleNamespace

from langchain_core.documents import Document

from research.evaluation.community_inputs import ASSIGNMENTS, UNSCORED, assign, load_prompt, messages
from research.evaluation.questions import evaluation_questions
from scripts.freeze_splits import read_rows
from src.dead_community.rag.service import ReplyModel


def test_frozen_persona_assignment():
    roles = list(load_prompt()["personas"])
    for split, scored in (("dev", 237), ("final", 75)):
        rows = read_rows(ASSIGNMENTS[split])
        assert rows == assign([q["id"] for q in evaluation_questions(split)], roles)
        assert sum(r["scored"] for r in rows) == scored
        assert all(r["scored"] == (r["persona"] not in UNSCORED) for r in rows)
        counts = [sum(r["persona"] == role for r in rows) for role in roles]
        assert max(counts) - min(counts) <= 1


def test_messages_match_service_assembly():
    prompt = load_prompt()
    model = object.__new__(ReplyModel)
    model.prompt = prompt
    model.inputs = SimpleNamespace(length=lambda _: 1, cap=3584)
    question = evaluation_questions("dev")[0]["question"]
    context = {"post": question, "target": question, "parent": None, "recent": []}
    passage = Document(page_content="정답 지문", metadata={"title": "문서 제목", "id": "doc"})
    for role in prompt["personas"]:
        expected, _ = model.pack(role, context, [passage])
        assert messages(prompt, role, question, [("문서 제목", "정답 지문")]) == expected
