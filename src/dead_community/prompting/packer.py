"""모델 입력 조립: 페르소나 지시문과 대화, 검색 근거를 입력 한도 안에 넣는다."""
import json


def build_system(prompt, role):
    """공통 지시 + (선택적) 가상 정치 성향 + 페르소나 지시 + 말투 예시 + output_check."""
    persona = prompt["personas"][role]
    parts = [prompt["system"]]
    if persona.get("orientation"):
        parts.append("가상 정치 성향: " + persona["orientation"])
    parts.extend((persona["instruction"],
                  "말투 예시(현재 대화와 무관): " + persona["example"],
                  prompt["output_check"]))
    return "\n".join(parts)


def build_messages(system, data):
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]


class ContextPacker:
    """length: messages -> 토큰 수를 돌려주는 함수(ServiceTokenizer.length). cap: 입력 한도(토큰).

    토크나이저 객체 대신 length 함수만 받아 모델 없이 테스트할 수 있다.
    pack(role, context, docs)의 context는 대화(thread), docs는 검색 근거(passages)다.
    """

    def __init__(self, prompt, length, cap):
        self.prompt = prompt
        self.length = length
        self.cap = cap

    def pack(self, role, context, docs):
        system = build_system(self.prompt, role)
        data = {k: v for k, v in context.items() if k != "self_recent"}
        data["recent"] = list(context["recent"])
        data["evidence"] = []

        def messages():
            return build_messages(system, data)

        def fits():
            return self.length(messages()) <= self.cap

        # Leave space for a retrieved passage; trim peripheral context first.
        while data["recent"] and self.length(messages()) > self.cap - 450:
            data["recent"].pop(0)
        for key in ("post", "parent", "target"):
            while data[key] and len(data[key]) > 120 and self.length(messages()) > self.cap - 450:
                text = data[key]
                keep = len(text) // 3
                data[key] = text[:keep] + "…" + text[-keep:]
        for doc in docs:
            snippet = dict(id=f"S{len(data['evidence']) + 1}", title=doc.metadata["title"], text=doc.page_content)
            data["evidence"].append(snippet)
            if fits():
                continue
            lo, hi = 0, len(doc.page_content)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                snippet["text"] = doc.page_content[:mid]
                if fits():
                    lo = mid
                else:
                    hi = mid - 1
            snippet["text"] = doc.page_content[:lo]
            if not snippet["text"].strip():
                data["evidence"].pop()
            break
        if not fits():
            raise ValueError("Input exceeds the model budget")
        return messages(), data["evidence"]
