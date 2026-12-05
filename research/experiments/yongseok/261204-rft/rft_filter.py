"""Rejection Fine-Tuning 후보 답 검사. 표준 라이브러리만 쓴다.

check()는 후보 답 하나를 받아 (통과 여부, 탈락 이유 목록, 점수)를 돌려준다.
기준은 dev 315문항의 기본 모델·첫 SFT 답과 사람 판정으로 calibrate_filter.py에서 맞춘다.
"""
import re

KEEP = re.compile(r"[가-힣A-Za-z0-9]")
DIGITS = re.compile(r"\d+")
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
ENDS_CLEANLY = re.compile(r"(다|요|음|함|됨|임|[.!?])[\s\"'”’)\]]*$")
HAN_KANA = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")  # 한글 답에 섞여 나오는 한자·가나

# 지문에 답이 없다고 말하거나, 일부만 있다고 얼버무리는 표현
NOT_FOUND = ("찾을 수 없", "명시되어 있지 않", "명시하지 않", "명시적으로 설명하지 않", "언급되어 있지 않",
             "언급하지 않", "나와 있지 않", "알 수 없", "제공되지 않", "설명하지 않", "포함되어 있지 않",
             "확인할 수 없", "드러나 있지 않", "제시되어 있지 않", "제시하지 않")
# 지문 밖 해석·부연으로 넘어가는 표현
INTERPRET = ("즉,", "볼 수 있", "일환", "것으로 보", "추정", "아마", "일반적으로", "통상적으로", "예를 들어",
             "의미한다", "의미합니다", "해석할 수", "평가할 수", "짐작")

# 지문에 없어도 되는 연결어·어미. 입력 근거 비율을 계산할 때 입력 쪽에 더해 둔다.
META = ("지문에 따르면 지문에서는 지문에 의하면 입니다 습니다 있습니다 했습니다 하였습니다 되었습니다 합니다 "
        "됩니다 했다 하였다 되었다 이다 있다 해요 했어요 돼요 됐어요 있어요 이에요 예요 위해 통해 따라서 그리고 또한 이를")

# dev 315문항 기본 모델 답(팀 확정 판정)으로 정한 값. 통과 195/315, 그중 두 기준 동시 통과 187(95.9%).
# 필터 없이 기본 모델 답 전체의 동시 통과율은 85.7%다. 자세한 수치는 README.md.
LIMITS = {
    "reference_recall": 0.8,    # 참조 답 글자 bigram 중 후보 답에 있어야 하는 비율
    "sentence_support": 0.6,    # 문장마다 bigram 중 입력(지문+질문)에 있어야 하는 비율의 최솟값
    "max_chars": 300,
    "max_refusal_chars": 160,
}


def norm(text):
    return "".join(KEEP.findall(text)).lower()


def bigrams(text):
    n = norm(text)
    return {n[i:i + 2] for i in range(len(n) - 1)}


def sentences(text):
    return [s for s in (p.strip() for p in SENTENCE.split(text)) if s]


def repeated(text):
    parts = [norm(s) for s in sentences(text)]
    parts = [p for p in parts if len(p) >= 8]
    if len(parts) != len(set(parts)):
        return True
    n = norm(text)
    return any(n.count(n[i:i + 12]) >= 3 for i in range(0, max(0, len(n) - 12), 6))


def scores(answer, source, reference):
    """source는 모델이 실제로 받은 지문과 질문을 합친 문자열."""
    ref = bigrams(reference)
    ans = bigrams(answer)
    src = bigrams(source) | set().union(*(bigrams(w) for w in META.split()))
    recall = 1.0 if norm(reference) in norm(answer) else (len(ref & ans) / len(ref) if ref else 0.0)
    support = []
    for s in sentences(answer):
        if any(w in s for w in NOT_FOUND):
            continue
        b = bigrams(s)
        if len(b) >= 4:
            support.append(len(b & src) / len(b))
    source_digits = set(DIGITS.findall(source))
    return {
        "reference_recall": round(recall, 3),
        # 사실 문장이 하나도 없으면(답이 없다는 문장뿐이면) 근거를 따질 문장이 없다.
        "min_support": round(min(support), 3) if support else 1.0,
        "mean_support": round(sum(support) / len(support), 3) if support else 1.0,
        "new_numbers": sorted(set(DIGITS.findall(answer)) - source_digits),
        "not_found": [w for w in NOT_FOUND if w in answer],
        "interpret": [w for w in INTERPRET if w in answer],
        "chars": len(answer.strip()),
    }


def check(answer, source, reference, expect_not_found=False, finish_reason="stop", limits=LIMITS):
    """후보 답이 학습 정답으로 쓸 만한지 판단한다.

    expect_not_found: 입력에 참조 답이 없어서 "지문에서 찾을 수 없다"가 정답인 경우.
    """
    s = scores(answer, source, reference)
    reasons = []
    text = answer.strip()
    if not text:
        reasons.append("empty")
    if finish_reason != "stop" or not ENDS_CLEANLY.search(text):
        reasons.append("truncated")
    if repeated(text):
        reasons.append("repetition")
    if "<think>" in text or "</think>" in text:
        reasons.append("think_tag")
    if any(c not in source for c in HAN_KANA.findall(text)):
        reasons.append("foreign_script")
    if s["new_numbers"]:
        reasons.append("number_not_in_input")
    # 해석 표현은 사람 판정과 상관이 약해서 탈락시키지 않고, 통과 후보 중 고를 때 뒤로 미룬다(rank()).
    if s["min_support"] < limits["sentence_support"]:
        reasons.append("unsupported_sentence")
    if expect_not_found:
        if not s["not_found"]:
            reasons.append("should_say_not_found")
        if s["chars"] > limits["max_refusal_chars"]:
            reasons.append("too_long")
    else:
        if s["not_found"]:
            reasons.append("says_not_found")
        if s["reference_recall"] < limits["reference_recall"]:
            reasons.append("missing_reference")
        if s["chars"] > limits["max_chars"]:
            reasons.append("too_long")
    return not reasons, reasons, s


def rank(s):
    """통과한 후보끼리 고르는 순서. 해석 표현 없음 → 입력 근거 비율 높음 → 짧음."""
    return (len(s["interpret"]), -s["min_support"], -s["mean_support"], s["chars"])
