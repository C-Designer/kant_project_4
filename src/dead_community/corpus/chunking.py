"""말뭉치 본문을 토큰 수 제한 조각으로 자른다."""
CHUNK_MAX_TOKENS = 256


def chunks(text, tokenizer):
    start = 0
    while start < len(text):
        offsets = tokenizer.encode(text[start:], add_special_tokens=False).offsets
        if not offsets:
            break
        end = start + offsets[min(CHUNK_MAX_TOKENS, len(offsets)) - 1][1]
        while len(tokenizer.encode(text[start:end], add_special_tokens=False).ids) > CHUNK_MAX_TOKENS:
            end -= 1
        if end <= start:
            raise ValueError("Invalid token offset")
        yield text[start:end]
        start = end
