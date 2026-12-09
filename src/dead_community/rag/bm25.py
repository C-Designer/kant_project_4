"""BM25 단어 분석기. 평가 스크립트(Colab)도 쓰므로 표준 라이브러리만 import한다."""
import re

TERM = re.compile(r"[가-힣]+|[a-z]+|\d+", re.I)


def terms(text):
    result = []
    for word in TERM.findall(text.lower()):
        result.append(word)
        if "가" <= word[0] <= "힣":
            result.extend(word[i:i+2] for i in range(len(word)-1))
    return result
