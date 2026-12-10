"""RFT r2 후보 답의 말투·페르소나 행동 검사. 표준 라이브러리와 r1 rft_filter만 쓴다.

말투 기준은 261206-prompt-v6 시험의 Opus 판정 기준과 같다(커뮤니티 말투·페르소나 행동·1~3문장).
규칙 값은 calibrate.py로 그 시험의 판정 답 240개에 맞췄다.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "261204-rft"))
from rft_filter import bigrams, norm, repeated, scores  # noqa: E402

CITE = re.compile(r"\s*\[S\d+\]")
QUOTED = re.compile(r"‘[^’]*’|'[^']*'|\"[^\"]*\"|“[^”]*”|「[^」]*」")  # 지문 단어·제목 인용은 말투 검사에서 뺀다
TAIL = re.compile(r"[\s.!?~…ㅋㅎㅠㅜ^)\]\"'”’]+$")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|(?<=[ㅋㅎ]{2})\s+")
HONORIFIC_END = re.compile(r"(니다|세요|에요|예요|해요|어요|아요|여요|죠|네요|군요|래요|대요|지요|까요|나요|가요|데요)$")
HONORIFIC_ANY = re.compile(r"습니다|십시오|드립니다|드려요")
REPORT_END = re.compile(r"다$")
SUMMARY_END = re.compile(r"(함|임|됨|음|짐|봄|옴|감|줌|있음|없음)$")
LIST_LINE = re.compile(r"^\s*([-*•]|\d+[.)])\s|\*\*", re.M)
# 판정에서 요약체·보고서투로만 나온 문어 표현 (시험 판정 답에서 X에만, 또는 거의 X에만 나왔다)
WRITTEN = ("따르면", "점에서", "측면", "로 인해", "으로써", "하고 있", "있음", "했음", "이는 ", "방안")
# 지문에 없어도 되는 구어 연결어. 입력 근거 비율을 계산할 때 입력 쪽에 더한다.
CASUAL = "\n".join(
    "아 근데 그거 그건 거기 여기 이거 저거 거든 잖아 이야 이지 했어 됐어 있어 없어 하는 거 그럼 그냥 진짜 완전 일단 "
    "보면 읽어봐 봐봐 맞아 아님 같음 듯 나도 거야 거네 구나 라는 거지 거임 거래 한대 했대 됐대 이래 하던데 던데 ㅋㅋ "
    "결국 얘기 말이야 뜻이야 뜻임 구나 였구나 이었구나 거였 뜻이었 말하는 이란 라는 다는 한다는 된다는 했다는 거라 "
    "거니까 니까 거고 하고 해서 하면 되면 돼 해 했지 됐지 그래서 그러니까 이런 그런 이게 그게 쪽 데 때 뭐 왜 어떻게 누가 "
    "언제 어디 거잖아 했잖아 같아 같은데 거 아님 아니야 거였어 거였음 맞음".split())
LIMITS = {
    "reference_recall": 0.4,   # 참조 답 bigram 중 답에 있어야 하는 비율 (판정 정확성 O 정밀도 96%)
    "sentence_support": 0.6,   # 문장별 입력 근거 비율 최솟값 (r1과 같음)
    "max_sentences": 3,
    "max_chars": 220,
    "summary_copy": 14,        # "~함·~임" 문장이 지문을 이만큼(글자) 연속으로 옮기면 요약체
    "passage_copy": 18,        # 어떤 문장이든 지문을 이만큼 연속으로 옮기면 지문 옮겨 적기
    "echo_chars": 10,          # 답 첫머리가 질문 첫머리를 이만큼 그대로 따라 하면 질문 복창
    "question_copy": 15,       # 첫 문장이 질문을 이만큼 연속으로 옮기면 질문 복창
    "sentence_chars": 70,      # 한 문장이 이 글자 수 이상이면 보고서투 긴 문장
    "example_overlap": 0.6,    # 말투 예시와 bigram 겹침이 이 이상이면 예시 베끼기
    "joker_overlap": 0.3,      # 전항록 답 bigram 중 질문·지문에 있는 비율 상한
    "joker_chars": 90,
    "claim_recall": 0.5,       # 철민 답이 참조 답을 이만큼 담으면 정답을 말해 버린 것
}


def strip_cites(text):
    return CITE.sub("", text).strip()


def sentences(text):
    return [s for s in (p.strip() for p in SENT_SPLIT.split(text)) if norm(s)]


def ending(sentence):
    return TAIL.sub("", sentence)


def longest_copy(a, b):
    """a(답 문장)의 글자 중 b(지문)에 연속으로 있는 가장 긴 길이. 공백·문장부호는 뺀다."""
    a, b = norm(a), norm(b)
    best = 0
    for i in range(len(a)):
        j = i + best + 1
        while j <= len(a) and a[i:j] in b:
            best = j - i
            j += 1
    return best


def opener(text):
    words = strip_cites(text).split()
    return " ".join(w.strip(".,!?~") for w in words[:2])


def register_problems(text, question, context, examples, limits=LIMITS):
    """커뮤니티 말투·분량 문제 목록. 비어 있으면 통과."""
    clean = strip_cites(text)
    sents = sentences(clean)
    problems = []
    if not clean:
        return ["empty"]
    if HONORIFIC_ANY.search(clean) or any(HONORIFIC_END.search(ending(s)) for s in sents):
        problems.append("honorific")
    if any(REPORT_END.search(ending(s)) for s in sents):
        problems.append("report_style")
    if LIST_LINE.search(text):
        problems.append("list_or_bold")
    if len(sents) > limits["max_sentences"] or len(clean) > limits["max_chars"]:
        problems.append("too_long")
    if any(SUMMARY_END.search(ending(s)) and longest_copy(s, context) >= limits["summary_copy"] for s in sents):
        problems.append("summary_style")
    unquoted = [QUOTED.sub("", s) for s in sents]
    if any(longest_copy(s, context) >= limits["passage_copy"] for s in unquoted):
        problems.append("copies_passage")
    if any(len(s) >= limits["sentence_chars"] for s in unquoted):
        problems.append("long_sentence")
    if any(w in QUOTED.sub("", clean) for w in WRITTEN):
        problems.append("written_style")
    nq = norm(question)[:limits["echo_chars"]]
    if (len(nq) == limits["echo_chars"] and nq in norm(clean)[:limits["echo_chars"] + 6]) \
            or (sents and longest_copy(sents[0], question) >= limits["question_copy"]):
        problems.append("question_echo")
    ab = bigrams(clean)
    for ex in examples:
        eb = bigrams(ex)
        if ab and eb and len(ab & eb) / min(len(ab), len(eb)) >= limits["example_overlap"]:
            problems.append("copies_example")
            break
    if repeated(clean):
        problems.append("repetition")
    if "<think>" in text or re.search(r"[぀-ヿ一-鿿]", clean):
        problems.append("foreign_or_think")
    return problems


def grounding(text, source, reference):
    return scores(strip_cites(text), source + "\n" + CASUAL, reference)


def check(row, text, finish_reason, examples, limits=LIMITS):
    """(통과 여부, 문제 목록, 점수). row는 build_inputs.py의 한 줄."""
    problems = [] if finish_reason == "stop" else ["truncated"]
    problems += register_problems(text, row["question"], row["context"], examples, limits)
    source = f"{row['title']}\n{row['context']}\n{row['question']}"
    s = grounding(text, source, row["reference"])
    persona = row["persona"]
    if persona == "dry_joker":
        clean = strip_cites(text)
        ab = bigrams(clean)
        overlap = len(ab & bigrams(source)) / len(ab) if ab else 1.0
        s["topic_overlap"] = round(overlap, 3)
        if CITE.search(text):
            problems.append("joker_cites")
        if overlap > limits["joker_overlap"]:
            problems.append("joker_on_topic")
        if len(clean) > limits["joker_chars"]:
            problems.append("joker_too_long")
    else:
        if s["new_numbers"]:
            problems.append("number_not_in_input")
        if s["min_support"] < limits["sentence_support"]:
            problems.append("unsupported_sentence")
        if persona == "claim_checker":
            if not CITE.search(text):
                problems.append("claim_no_cite")
            if s["reference_recall"] >= limits["claim_recall"]:
                problems.append("claim_gives_answer")
            if s["not_found"]:
                problems.append("claim_says_not_found")
        else:
            if s["not_found"]:
                problems.append("says_not_found")
            if s["reference_recall"] < limits["reference_recall"]:
                problems.append("missing_reference")
    return not problems, problems, s


def rank(s, text):
    """통과 후보끼리 고르는 순서. 해석 표현 없음 → 인용 있음 → 입력 근거 높음 → 짧음."""
    return (len(s["interpret"]), 0 if CITE.search(text) else 1, -s["min_support"], len(strip_cites(text)))
