"""jeongro/261208-learned-rag 검색 실험 코드 테스트. 모델을 받지 않고 돌아간다(임베딩·리랭커는 점검 스크립트로 따로 본다).
Windows에서는 python -X utf8 -m pytest로 돌린다(팀 데이터 파일을 UTF-8로 읽는다)."""

import importlib
import itertools
import json
import os
import subprocess

import httpx
import pytest

from research.evaluation import community_inputs
from research.evaluation.run_dev import Inputs
from scripts.freeze_splits import read_rows

EXPERIMENT = "research.experiments.jeongro.261208-learned-rag"
rag_data = importlib.import_module(f"{EXPERIMENT}.rag_data")
retrievers = importlib.import_module(f"{EXPERIMENT}.retrievers")
service_packing = importlib.import_module(f"{EXPERIMENT}.service_packing")
endpoint = importlib.import_module(f"{EXPERIMENT}.endpoint")
contextualize = importlib.import_module(f"{EXPERIMENT}.contextualize_chunks")
rewrite = importlib.import_module(f"{EXPERIMENT}.rewrite_query")
run_rag = importlib.import_module(f"{EXPERIMENT}.run_rag")
settings_module = importlib.import_module(f"{EXPERIMENT}.settings")


# 팀 말뭉치 전체를 한 번만 조각으로 자른다.
# 예: 조각·분할·입력 테스트가 같이 쓴다.
@pytest.fixture(scope="module")
def search_corpus():
    return rag_data.build_search_corpus(rag_data.load_corpus(), Inputs().tokenizer)


# 팀 기준선과 같은 BM25 색인을 한 번만 만든다.
# 예: 순위 비교와 학습 묶음 테스트가 같이 쓴다.
@pytest.fixture(scope="module")
def bm25(search_corpus):
    return retrievers.Bm25Retriever(rag_data.build_index_texts(search_corpus))


# 줄 끝이 LF인 community.yaml v5를 git 기록에서 읽어 올린다. Windows 작업 트리는 CRLF라 sha가 다르다.
# 예: 서비스 입력 조립 테스트가 쓴다.
@pytest.fixture(scope="module")
def prompt(tmp_path_factory) -> dict:
    prompt_path = tmp_path_factory.mktemp("prompt") / "community-v5.yaml"
    prompt_path.write_bytes(
        subprocess.check_output(["git", "show", "HEAD:prompts/community.yaml"])
    )
    return community_inputs.load_prompt(prompt_path)


# 정해 둔 답을 돌려주는 가짜 채팅 모델. 받은 메시지를 기록한다.
# 예: 엔드포인트 없이 맥락 만들기·질의 재작성을 확인할 때.
class FakeChatModel:
    # 돌려줄 답과 호출명을 정해 둔다.
    # 예: FakeChatModel("이 조각은 …")
    def __init__(self, answer: str, model: str = "fake-model"):
        self.answer = answer
        self.model = model
        self.asked_messages = []

    # 메시지를 기록하고 정해 둔 답을 돌려준다.
    # 예: contextualize·rewrite 코드가 부른다.
    def ask(self, messages: list[dict]) -> str:
        self.asked_messages.append(messages)
        return self.answer


# 늘 실패하는 가짜 채팅 모델.
# 예: 엔드포인트가 죽었을 때 규칙으로 돌아가는지 볼 때.
class FailingChatModel:
    model = "failing-model"

    # 항상 EndpointError를 낸다.
    # 예: rewrite_query가 부른다.
    def ask(self, messages: list[dict]) -> str:
        raise endpoint.EndpointError("테스트용 실패")


# ---------------------------------------------------------------- 조각과 분할


def test_chunks_match_team_count_and_point_to_their_context_text(search_corpus):
    chunks = search_corpus.chunks

    sliced_texts = [
        search_corpus.context_texts[c.context_id][c.start : c.end] for c in chunks
    ]

    assert len(chunks) == 6204
    assert sliced_texts == [chunk.text for chunk in chunks]


def test_holdout_split_is_by_document_and_never_touches_dev_documents():
    train_questions = rag_data.load_questions("train")
    dev_doc_ids = {question.doc_id for question in rag_data.load_questions("dev")}

    fit_questions, holdout_questions = rag_data.split_train_documents(
        train_questions, 0.2
    )

    fit_doc_ids = {question.doc_id for question in fit_questions}
    holdout_doc_ids = {question.doc_id for question in holdout_questions}
    assert fit_doc_ids.isdisjoint(holdout_doc_ids)
    assert not (fit_doc_ids | holdout_doc_ids) & dev_doc_ids
    assert len(fit_questions) + len(holdout_questions) == len(train_questions)
    assert (fit_questions, holdout_questions) == rag_data.split_train_documents(
        train_questions, 0.2
    )


def test_final_questions_cannot_be_opened():
    with pytest.raises(ValueError):
        rag_data.load_questions("final")


def test_answer_chunk_holds_the_start_of_the_answer(search_corpus):
    questions = rag_data.load_questions("dev")[:50]

    answer_chunks = [rag_data.find_answer_chunk(q, search_corpus) for q in questions]

    for question, chunk in zip(questions, answer_chunks):
        context_text = search_corpus.context_texts[question.context_id]
        answer_start = context_text.find(question.answer_text)
        assert chunk.context_id == question.context_id
        assert chunk.start <= answer_start < chunk.end


def test_index_text_puts_context_sentence_between_title_and_body(search_corpus):
    chunk = search_corpus.chunks[0]

    plain_text = rag_data.to_index_text(chunk)
    contextual_text = rag_data.to_index_text(chunk, "맥락 문장")

    assert plain_text == f"{chunk.title} {chunk.text}"
    assert contextual_text == f"{chunk.title} 맥락 문장 {chunk.text}"


def test_training_negatives_stay_in_fit_documents_and_never_hold_the_answer(
    search_corpus, bm25
):
    fit_questions, _ = rag_data.split_train_documents(
        rag_data.load_questions("train"), 0.2
    )
    fit_doc_ids = {question.doc_id for question in fit_questions}
    chunks_by_id = {chunk.chunk_id: chunk for chunk in search_corpus.chunks}

    triplets = rag_data.build_training_triplets(
        fit_questions[:60], search_corpus, bm25, 30
    )

    questions_by_id = {question.question_id: question for question in fit_questions}
    for triplet in triplets:
        question = questions_by_id[triplet["question_id"]]
        negative_chunk = chunks_by_id[triplet["negative_chunk_id"]]
        positive_chunk = chunks_by_id[triplet["positive_chunk_id"]]
        assert positive_chunk.context_id == question.context_id
        assert negative_chunk.doc_id in fit_doc_ids
        assert negative_chunk.context_id != question.context_id
        assert question.answer_text not in negative_chunk.text


# ---------------------------------------------------------------- 검색기


def test_bm25_ranks_contexts_like_the_team_baseline_file(search_corpus, bm25):
    team_rows = read_rows(
        rag_data.Path("research/evaluation/dev/bm25-per-query.jsonl")
    )[:30]
    questions_by_id = {q.question_id: q for q in rag_data.load_questions("dev")}

    ranked_context_ids = [
        [
            search_corpus.chunks[s.index].context_id
            for s in bm25.search(questions_by_id[row["id"]].question, 20)
        ][:5]
        for row in team_rows
    ]

    assert ranked_context_ids == [row["ranked_contexts"] for row in team_rows]


def test_rrf_adds_reciprocal_ranks_and_breaks_ties_by_corpus_order():
    first_ranking = [retrievers.ScoredChunk(7, 9.0), retrievers.ScoredChunk(3, 8.0)]
    second_ranking = [retrievers.ScoredChunk(5, 0.9), retrievers.ScoredChunk(3, 0.8)]

    fused = retrievers.fuse_by_rrf([first_ranking, second_ranking], top_k=20, rrf_k=60)

    assert [chunk.index for chunk in fused] == [3, 5, 7]
    assert fused[0].score == pytest.approx(2 / 62)
    assert fused[1].score == pytest.approx(fused[2].score)


def test_query_prompt_follows_the_model_card_format():
    query_prompt = retrievers.to_query_prompt("Given a question, retrieve passages")

    assert query_prompt == "Instruct: Given a question, retrieve passages\nQuery:"


def test_run_list_keeps_common_order_then_adds_experiment_runs():
    settings = settings_module.load_settings()

    run_names = [run_spec.name for run_spec in settings_module.list_run_specs(settings)]

    assert run_names[:5] == ["bm25", "dense", "hybrid", "dense_rerank", "hybrid_rerank"]
    assert "tuned_hybrid_rerank" in run_names


# ---------------------------------------------------------------- 서비스 입력 조립


def test_service_packer_puts_top_five_chunks_within_the_service_budget(
    search_corpus, bm25, prompt
):
    packer = service_packing.ServicePacker(prompt, 3584)
    question = rag_data.load_questions("dev")[0]
    top_chunks = [
        search_corpus.chunks[s.index] for s in bm25.search(question.question, 5)
    ]

    packed_input = packer.pack("short_anon", question.question, top_chunks)

    assert [p.evidence_id for p in packed_input.packed_chunks] == [
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
    ]
    assert packed_input.input_tokens <= 3584
    assert not any(packed.is_truncated for packed in packed_input.packed_chunks)


def test_answer_split_across_two_chunks_counts_only_when_both_are_kept(search_corpus):
    context_chunks = next(
        c for c in search_corpus.chunks_by_context.values() if len(c) >= 2
    )
    first_chunk, second_chunk = context_chunks[0], context_chunks[1]
    answer_text = first_chunk.text[-3:] + second_chunk.text[:3]
    question = rag_data.Question(
        "q", "질문", answer_text, first_chunk.context_id, first_chunk.doc_id
    )
    both_kept = service_packing.PackedInput(
        [],
        [
            service_packing.PackedChunk("S1", first_chunk, len(first_chunk.text)),
            service_packing.PackedChunk("S2", second_chunk, len(second_chunk.text)),
        ],
        0,
    )
    second_cut = service_packing.PackedInput(
        [],
        [
            service_packing.PackedChunk("S1", first_chunk, len(first_chunk.text)),
            service_packing.PackedChunk("S2", second_chunk, 1),
        ],
        0,
    )

    is_packed_when_both_kept = service_packing.is_answer_packed(
        question, both_kept, search_corpus
    )
    is_packed_when_cut = service_packing.is_answer_packed(
        question, second_cut, search_corpus
    )

    assert is_packed_when_both_kept
    assert not is_packed_when_cut


def test_holdout_personas_use_the_same_assignment_as_the_team_dev_file(prompt):
    dev_rows = read_rows(
        rag_data.Path("research/evaluation/dev/community-personas.jsonl")
    )

    assigned_rows = community_inputs.assign(
        [row["question_id"] for row in dev_rows], list(prompt["personas"])
    )

    assert assigned_rows == dev_rows


# ---------------------------------------------------------------- 엔드포인트·맥락·재작성


def test_chat_url_accepts_base_v1_or_full_address():
    addresses = [
        "https://x.test",
        "https://x.test/v1/",
        "https://x.test/v1/chat/completions",
    ]

    chat_urls = [endpoint.build_chat_url(address) for address in addresses]

    assert chat_urls == ["https://x.test/v1/chat/completions"] * 3


def test_chat_model_retries_after_503_then_returns_the_answer(monkeypatch):
    responses = iter(
        [
            httpx.Response(503, text="warming up"),
            httpx.Response(200, json={"choices": [{"message": {"content": " 답 "}}]}),
        ]
    )
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: next(responses))
    )
    monkeypatch.setattr(endpoint.time, "sleep", lambda seconds: None)
    generation = {"temperature": 0.0, "top_p": 1.0, "seed": 42, "max_new_tokens": 8}
    chat_model = endpoint.EndpointChatModel(
        "https://x.test", "m", generation, client=client
    )

    answer = chat_model.ask([{"role": "user", "content": "질문"}])

    assert answer == "답"


def test_context_writer_skips_done_chunks_and_keeps_one_line_sentences(
    search_corpus, tmp_path
):
    contexts_path = tmp_path / "chunk-contexts.jsonl"
    done_chunk = search_corpus.chunks[0]
    contexts_path.write_text(
        json.dumps({"chunk_id": done_chunk.chunk_id, "context_sentence": "끝"}) + "\n",
        encoding="utf-8",
    )
    done_chunk_ids = contextualize.load_done_chunk_ids(contexts_path)
    pending_chunks = [
        c for c in search_corpus.chunks[:3] if c.chunk_id not in done_chunk_ids
    ]

    counts = contextualize.write_chunk_contexts(
        search_corpus,
        pending_chunks,
        FakeChatModel("이 조각은\n국회 절차를 다룬다."),
        contexts_path,
        workers=2,
    )

    rows = read_rows(contexts_path)
    assert counts == {"written": 2, "failed": 0}
    assert [row["chunk_id"] for row in rows] == [
        c.chunk_id for c in search_corpus.chunks[:3]
    ]
    assert rows[1]["context_sentence"] == "이 조각은 국회 절차를 다룬다."


def test_context_messages_hold_only_the_title_and_three_neighbor_chunks(search_corpus):
    chunk = search_corpus.chunks_by_context[search_corpus.chunks[0].context_id][0]
    previous_chunk, next_chunk = contextualize.find_neighbor_chunks(
        search_corpus, chunk
    )

    messages = contextualize.build_context_messages(search_corpus, chunk)

    expected_message = contextualize.USER_TEMPLATE.format(
        title=chunk.title,
        previous_text=contextualize.NO_NEIGHBOR,
        chunk_text=chunk.text,
        next_text=next_chunk.text if next_chunk else contextualize.NO_NEIGHBOR,
    )
    assert previous_chunk is None
    assert messages[1]["content"] == expected_message


def test_rewrite_returns_none_when_model_says_no_search():
    thread = {
        "post": "표 보다가 길 잃음ㅋㅋ",
        "parent": None,
        "target": "나만 그런 거 아니지?",
    }

    rewritten = rewrite.rewrite_query(thread, FakeChatModel("검색 안 함"))

    assert rewritten == rewrite.RewrittenQuery(None, "model")


def test_rewrite_falls_back_to_the_service_rule_when_endpoint_fails():
    thread = {
        "post": "총선 SNS 여론 조사한 사례",
        "parent": "코난테크놀로지가 분석한 대목",
        "target": "거기서 쓴 도구가 뭐였는데?",
    }

    rewritten = rewrite.rewrite_query(thread, FailingChatModel())

    assert rewritten.source == "rule"
    assert (
        rewritten.query
        == "거기서 쓴 도구가 뭐였는데? 코난테크놀로지가 분석한 대목 총선 SNS 여론 조사한 사례"
    )


# ---------------------------------------------------------------- 요약


def test_summary_counts_errors_as_failures_and_compares_with_bm25():
    rows = [
        {
            "id": "a",
            "error": None,
            "answer_packed": True,
            "answer_text_anywhere": True,
            "hit_at_5": True,
            "packed_context_id_hit": True,
            "context_rank": 1,
            "input_tokens": 100,
            "retrieval_ms": 10.0,
            "packed": [],
        },
        {"id": "b", "error": "RuntimeError: x"},
    ]
    baseline_rows = [
        {"id": "a", "answer_packed": False},
        {"id": "b", "answer_packed": True},
    ]

    summary = run_rag.summarize_rows(rows)
    changes = run_rag.compare_with_baseline(rows, baseline_rows)

    assert (
        summary["questions"] == 2
        and summary["errors"] == 1
        and summary["answer_packed"] == 1
    )
    assert changes == {"x_to_o": 1, "o_to_x": 1, "same": 0}


# ---------------------------------------------------------------- 리랭커 순위와 1단계 순위 섞기


def test_weighted_rrf_lets_the_first_stage_pull_a_chunk_back_up():
    reranked = [retrievers.ScoredChunk(4, 0.9), retrievers.ScoredChunk(8, 0.8)]
    first_stage = [retrievers.ScoredChunk(8, 0.05), retrievers.ScoredChunk(4, 0.04)]

    equal_weights = retrievers.fuse_by_rrf([reranked, first_stage], 20, 10, [1.0, 1.0])
    first_stage_heavy = retrievers.fuse_by_rrf(
        [reranked, first_stage], 20, 10, [1.0, 2.0]
    )

    assert [chunk.index for chunk in equal_weights] == [4, 8]
    assert [chunk.index for chunk in first_stage_heavy] == [8, 4]


def test_fusion_runs_read_k_and_weight_and_plain_runs_keep_reranker_order():
    settings = settings_module.load_settings()
    run_specs = {spec.name: spec for spec in settings_module.list_run_specs(settings)}
    reranked = [retrievers.ScoredChunk(4, 0.9), retrievers.ScoredChunk(8, 0.8)]
    first_stage = [retrievers.ScoredChunk(8, 0.05), retrievers.ScoredChunk(4, 0.04)]

    plain = run_rag.fuse_with_first_stage(
        run_specs["tuned_hybrid_rerank"], reranked, first_stage
    )
    fused = run_rag.fuse_with_first_stage(
        run_specs["tuned_hybrid_rerank_rrf_k10_w2"], reranked, first_stage
    )

    assert run_specs["tuned_hybrid_rerank_rrf"].first_stage_fusion == (60, 1.0)
    assert plain == reranked
    assert [chunk.index for chunk in fused] == [8, 4]


# ---------------------------------------------------------------- 근거 충분 판정기

judge_module = importlib.import_module(f"{EXPERIMENT}.judge_sufficiency")


# 늘 O를 돌려주고 호출 수를 세는 가짜 판정기.
# 예: API 키 없이 캐시·빈 근거 규칙을 확인할 때.
class FakeJudge:
    model = "fake-judge"

    # 호출 수를 0으로 시작한다.
    # 예: FakeJudge()
    def __init__(self):
        self.calls = 0

    # 호출 수를 세고 O를 돌려준다.
    # 예: judge_question이 캐시에 없는 문항마다 부른다.
    def judge(self, messages: list[dict]):
        self.calls += 1
        return judge_module.Verdict("O", ["S1"], "인용", "", "근거 있음")


# 판정기 테스트용 실행기 결과 한 줄을 만든다.
# 예: build_result_row("bm25")
def build_result_row(run: str, packed_text: str = "본문") -> dict:
    return {
        "id": "train:1",
        "run": run,
        "set": "dev",
        "question": "법안은 어떻게 통과돼?",
        "reference": "본회의 의결",
        "context_id": "gold-context",
        "packed_context_id_hit": True,
        "packed": [
            {
                "evidence_id": "S1",
                "chunk_id": "c#0",
                "context_id": "gold-context",
                "title": "제목",
                "text": packed_text,
                "is_truncated": False,
            }
        ],
        "error": None,
    }


def test_judge_messages_hide_run_name_and_gold_context_id():
    result_row = build_result_row("tuned_hybrid")

    messages = judge_module.build_judge_messages(result_row)

    all_text = json.dumps(messages, ensure_ascii=False)
    assert "tuned_hybrid" not in all_text
    assert "gold-context" not in all_text
    assert "[S1] 제목\n본문" in messages[1]["content"]


def test_judge_reuses_identical_inputs_and_marks_empty_evidence_as_x():
    judge = FakeJudge()
    cache = {}
    empty_row = {**build_result_row("bm25"), "packed": []}

    first = judge_module.judge_question(build_result_row("bm25"), judge, cache)
    second = judge_module.judge_question(build_result_row("tuned_hybrid"), judge, cache)
    empty = judge_module.judge_question(empty_row, judge, cache)

    assert judge.calls == 1
    assert (first["verdict"], second["judged_by"], empty["verdict"]) == (
        "O",
        "캐시",
        "X",
    )


luna_module = importlib.import_module(f"{EXPERIMENT}.luna_fallback")


# 정해 둔 판별을 차례로 돌려주는 가짜 Luna. 받은 메시지를 기록한다.
# 예: API 없이 폴백 1회의 순서 바꾸기를 확인할 때.
class FakeLuna:
    # 호출마다 돌려줄 판별(P1… → 답 있음)을 정해 둔다.
    # 예: FakeLuna([{"P1": True, …}])
    def __init__(self, answers: list[dict[str, bool]]):
        self.answers = list(answers)
        self.asked_messages = []

    # 메시지를 기록하고 다음 판별을 돌려준다.
    # 예: check_question이 1차·2차 판별마다 부른다.
    def check(self, messages: list[dict]):
        self.asked_messages.append(messages)
        return luna_module.LunaCall(self.answers.pop(0), 10.0, 100, 20, "api")


def test_luna_order_puts_checked_answers_first_and_unchecked_last():
    first = {0: True, 1: False, 2: False, 3: True, 4: False}
    second = {5: False, 6: True, 7: False, 8: False, 9: True}
    order = luna_module.decide_order(list(range(12)), first, second)
    assert order == [0, 3, 6, 9, 1, 2, 4, 5, 7, 8, 10, 11]


def test_luna_stops_after_first_round_when_all_five_have_answers(search_corpus):
    luna = FakeLuna([{f"P{number}": True for number in range(1, 6)}])
    ranking = list(range(20))
    new_ranking, record = luna_module.check_question(
        "질문", ranking, luna, search_corpus, 5, 5
    )
    assert new_ranking == ranking
    assert record["rounds"] == 1 and not record["top5_changed"]


def test_luna_refetches_once_and_moves_the_answer_chunk_into_top5(search_corpus):
    nothing = {f"P{number}": False for number in range(1, 6)}
    luna = FakeLuna([nothing, {**nothing, "P2": True}])
    new_ranking, record = luna_module.check_question(
        "질문", list(range(20)), luna, search_corpus, 5, 5
    )
    assert new_ranking[0] == 6  # 다음 5개 중 두 번째(원래 7위)
    assert record["rounds"] == 2 and len(luna.asked_messages) == 2


def test_luna_messages_hold_only_the_question_and_passages(search_corpus):
    messages = luna_module.build_check_messages(
        "국회 생산성을 높이려면", search_corpus.chunks[:2], search_corpus
    )
    text = json.dumps(messages, ensure_ascii=False)
    assert "[P1]" in text and "[P2]" in text
    assert "기준 정답" not in text and search_corpus.chunks[0].context_id not in text


def test_luna_reads_the_key_from_a_parent_env_without_printing_it(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    (tmp_path / ".env").write_text("OTHER=1\nOPENAI_API_KEY=sk-test-123\n", "utf-8")
    start_dir = tmp_path / "jr_temp" / "rag-run"
    start_dir.mkdir(parents=True)
    assert luna_module.load_api_key(None, start_dir) == tmp_path / ".env"
    assert os.environ["OPENAI_API_KEY"] == "sk-test-123"
    assert "sk-test" not in capsys.readouterr().out


def test_overlap_32_keeps_256_tokens_and_repeats_the_last_32_tokens():
    tokenizer = Inputs().tokenizer
    context_row = max(rag_data.load_corpus(), key=lambda row: len(row["context"]))
    chunks = rag_data._cut_context(context_row, tokenizer, overlap_tokens=32)
    assert len(chunks) >= 3
    for chunk, next_chunk in itertools.pairwise(chunks):
        assert context_row["context"][chunk.start : chunk.end] == chunk.text
        assert len(tokenizer.encode(chunk.text, add_special_tokens=False).ids) <= 256
        shared = context_row["context"][next_chunk.start : chunk.end]
        assert 28 <= len(tokenizer.encode(shared, add_special_tokens=False).ids) <= 36
    assert chunks[-1].end == len(context_row["context"].rstrip()) or chunks[
        -1
    ].end == len(context_row["context"])


train_reranker_module = importlib.import_module(f"{EXPERIMENT}.train_reranker")


def test_reranker_negatives_skip_gold_context_answer_text_and_other_docs():
    def make_chunk(chunk_id, context_id, doc_id, text):
        return rag_data.Chunk(chunk_id, context_id, doc_id, "제목", text, 0)

    question = rag_data.Question("q1", "질문", "인력 재배치", "gold", "fit-doc")
    candidates = [
        make_chunk("gold#0", "gold", "fit-doc", "정답 지문의 다른 조각"),
        make_chunk("a#0", "a", "fit-doc", "여기에도 인력 재배치가 나온다"),
        make_chunk("b#0", "b", "holdout-doc", "홀드아웃 문서 조각"),
        make_chunk("c#0", "c", "fit-doc", "헷갈리는 오답 1"),
        make_chunk("d#0", "d", "fit-doc", "헷갈리는 오답 2"),
    ]
    negatives = train_reranker_module.choose_negatives(
        candidates, question, {"fit-doc"}, 3
    )
    assert [chunk.chunk_id for chunk in negatives] == ["c#0", "d#0"]
