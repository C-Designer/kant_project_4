"""말투 변환 묶음을 만든다. 저장소 루트에서 실행한다.

content(바꿔 쓸 RFT 정답): train은 r1 결과(outputs/rft/train.jsonl), dev는 같은 r1 코드로 dev에서 고른 결과
(outputs/rft-r2/content-dev/train.jsonl)의 assistant 답이다. 후보가 모두 떨어진 문항은 거기 들어 있는 기존 정답 구절이다.
페르소나·질문·지문은 build_inputs.py가 만든 outputs/rft-r2/<split>/inputs.jsonl(v5 배정)에서 가져온다.

  python -m research.experiments.yongseok.261206-rft-r2.make_batches --split train
"""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.freeze_splits import read_rows

OUT = Path("outputs/rft-r2/convert/batches")
CONTENT = {"train": Path("outputs/rft/train.jsonl"), "dev": Path("outputs/rft-r2/content-dev/train.jsonl")}
TOPICS = ["붕어빵", "날씨", "출근길 지하철", "점심 메뉴", "고양이", "강아지", "라면", "주말 계획", "커피", "게임", "잠",
          "버스", "비 오는 날", "운동", "편의점", "야식", "산책", "치킨", "겨울", "여름", "알람", "빨래", "택배", "노래", "영화"]
TASK = {"dry_joker": "smalltalk", "claim_checker": "mislead"}
BATCH = 100


def pick_topic(qid):
    return TOPICS[int.from_bytes(hashlib.sha256(("rft-r2-topic:" + qid).encode()).digest()[:4], "big") % len(TOPICS)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    split = parser.parse_args().split
    rows = read_rows(Path(f"outputs/rft-r2/{split}/inputs.jsonl"))
    content = {r["id"]: (r["messages"][-1]["content"], r["answer_source"]) for r in read_rows(CONTENT[split])}
    items = []
    for r in rows:
        task = TASK.get(r["persona"], "convert")
        item = {"id": r["id"], "persona": r["persona"], "task": task, "question": r["question"]}
        if task == "smalltalk":
            item["topic"] = pick_topic(r["id"])
        else:
            item.update(title=r["title"], passage=r["context"])
            if task == "convert":
                item["content"], item["content_source"] = content[r["id"]]
            else:
                item["forbidden"] = r["reference"]
        items.append(item)
    OUT.mkdir(parents=True, exist_ok=True)
    names = []
    for b in range(0, len(items), BATCH):
        name = f"{split}-{b // BATCH + 1:02d}"
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for n, item in enumerate(items[b:b + BATCH], 1):
                f.write(json.dumps({"n": n, **item}, ensure_ascii=False) + "\n")
        names.append(name)
    print(split, len(items), "items,", len(names), "batches:", names[0], "...", names[-1])


if __name__ == "__main__":
    main()
