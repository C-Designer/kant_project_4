# 데드 커뮤니티 연구용 데이터 v1.0.0

국회·입법·선거·정당 주제의 한국어 절차·방법형 기계독해 자료다. 원본 제공자는 Hugging Face의 shchoice, 원본은 [finance-legal-mrc](https://huggingface.co/datasets/shchoice/finance-legal-mrc/tree/862644c8087f7a1971801df84cebb1144a422ac7) 중 span_extraction_how다. 데드 커뮤니티 프로젝트가 아래와 같이 선별·변환했다. 이 파생 데이터도 원본과 동일한 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)으로 배포한다.

- corpus.jsonl은 중복된 문서·지문 조합을 합친 검색용 본문이다. 검색에는 doc_title과 context를 쓰고, 검색 결과에는 context_id를 남긴다.
- train_candidates.jsonl과 test_candidates.jsonl은 원본 split·0 기반 행 번호·질문·기대 답·주제·근거 context_id를 담는다. context_id로 corpus를 연결하면 질문·지문·답이 한 건으로 복원된다. 같은 지문에 여러 질문이 있을 수 있다.
- 문항 선별은 질문에 주제 표현이 있거나 문서 제목과 본문에 같은 주제 표현이 있는 경우다. 주제는 복수 선택이며 정치적 의미가 명확한 정당 관련 어휘를 사용했다. 국내외 사례와 당시의 제도 논의도 포함한다. 키워드 선별의 특성상 관련 지문 누락이나 간접 관련 문항이 있을 수 있다.
- 원문 줄바꿈·유니코드·앞뒤 공백을 정리하고, 공백을 제외한 답이 지문에 포함되는지 확인했다. 빈 필드, 동일 문서·지문·질문·답 중복, 이메일·휴대전화·주민번호 형식에 해당하는 행을 제외했다. 연락처 형식 필터는 자동 규칙이다.
- 원본 validation은 test와 동일해 test만 사용했다. 원본 train 전체와 정규화 제목 또는 지문이 같은 test 행은 제외했다. train 후보를 학습·개발로 나눌 때도 제목 및 지문 중복을 확인한다. test 후보 498개 중 100개를 실제 최종 평가에 사용한다. 실제 실험에서는 [동결된 분할 목록](../../splits/)을 사용한다.
- report.json은 원본 파일 해시, 제외 사유별 건수, 주제별 문항 수를 담는다. 원본 두 파일을 같은 폴더에 두고 Python 3.12와 pyarrow 환경에서 `python build.py 원본폴더 출력폴더` 명령으로 JSONL 세 파일과 report.json을 재생성할 수 있다.
