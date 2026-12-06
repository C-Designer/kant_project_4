# 첫 도메인 SFT

고정한 first-sft-ids.jsonl에 포함된 학습 문서 128개의 질의응답을 사용한다. 문서 제목·원문·질문으로 공통 지시문을 조립하고 발췌 답의 토큰에 대해 학습한다. 모델과 토크나이저는 unsloth/Qwen3-14B-unsloth-bnb-4bit 리비전 46105e245750aad3be7fd1d81c21cb03a0e438ed를 쓴다.

팀원은 [공통 Colab 노트북](first_sft_colab.ipynb)을 개인 Colab Pro L4에서 위에서부터 실행한다. 노트북이 고정된 코드와 학습 환경을 준비하고 개인 Drive의 `dead-community/first-sft-v1`에 결과를 저장한다. 아래는 수업 환경에서 직접 실행할 때 사용하는 명령이다. Google Drive를 마운트하고 저장소를 클론한 뒤 저장소 루트에서 실행한다. 4비트 QLoRA, r=16, alpha=32, 배치 1, 누적 4, 학습률 1e-4, 1 epoch 설정이다. 영구 저장 위치에는 실험별로 다른 폴더를 사용한다. 중단되면 같은 경로의 최신 체크포인트부터 재개한다. [공식 노트북·설치 셀](https://www.notion.so/42416981183880fd9846e076e909019e)

```bash
python -m research.training.train_first_sft --run-dir /content/drive/MyDrive/dead-community/first-sft
```

학습 뒤 실제 train loss, GPU, 완료 스텝, 어댑터 경로와 버전을 개인 실험 기록에 남긴다. 지정 원문으로 기본 모델과 비교하고, 별도 Colab에서 어댑터를 복원한 뒤 답변을 대조한다. 모델 업로드 자격증명과 수업 Endpoint 호출 토큰은 용도가 다르다.

## 3인 비교 학습 문항의 페르소나 배정

[community-personas.jsonl](community-personas.jsonl)은 공용 학습 1,658문항([shared-sft-ids.jsonl](shared-sft-ids.jsonl)과 같은 순서)에 community.yaml v5 페르소나를 배정한 목록이다. dev·final 배정과 같은 `research.evaluation.community_inputs.assign()`으로 만들었고, 페르소나마다 207~208문항이다. 전항록(dry_joker)·철민(claim_checker) 414문항은 `scored`가 false다. 세 방법 모두 학습 정답의 messages를 이 배정으로 만든다.
