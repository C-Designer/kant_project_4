"""공통 설정(config/rag-research.yaml)과 이 실험 설정(config.yaml)을 읽고, 실행 목록을 만든다.
공통 설정 sha256이 config.yaml에 적은 값과 다르면 멈춘다(공통값이 바뀌면 기준 실행부터 다시 돌린다)."""

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import yaml

EXPERIMENT_DIR = Path(__file__).resolve().parent
EXPERIMENT_CONFIG_PATH = EXPERIMENT_DIR / "config.yaml"


# 후보를 뽑는 방법. rrf는 BM25와 임베딩 후보를 RRF로 합친다.
# 예: RunSpec.retrieve
class RetrieveMethod(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    RRF = "rrf"


# 임베딩 모델 종류. base는 공통 기성 모델, tuned는 train_embedding.py로 학습한 모델이다.
# 예: RunSpec.embedding
class EmbeddingVariant(StrEnum):
    BASE = "base"
    TUNED = "tuned"
    TUNED_CONTEXTUAL = "tuned_contextual"


# 실행 하나의 검색 구조.
# 예: RunSpec("tuned_hybrid_rerank", RetrieveMethod.RRF, True, EmbeddingVariant.TUNED, False)
@dataclass(frozen=True)
class RunSpec:
    name: str
    retrieve: RetrieveMethod
    uses_reranker: bool
    embedding: EmbeddingVariant
    is_contextual: bool
    first_stage_fusion: tuple[int, float] | None = (
        None  # (k, 1단계 가중치). 리랭커 순위와 섞는다
    )


# 두 설정을 함께 들고 다닌다.
# 예: load_settings().common["retrieval"]["final_top_k"]
@dataclass(frozen=True)
class ExperimentSettings:
    common: dict
    experiment: dict

    # 결과를 쓸 폴더(저장소 기준)를 돌려준다.
    # 예: outputs/rag/jeongro-261208-learned-rag
    @property
    def output_dir(self) -> Path:
        return Path(self.experiment["output_dir"])


# 이 실험 설정과 공통 설정을 읽는다. 공통 설정 sha256이 다르면 ValueError.
# 예: 모든 실행 명령이 처음에 부른다.
def load_settings(
    experiment_config_path: Path = EXPERIMENT_CONFIG_PATH,
) -> ExperimentSettings:
    experiment = yaml.safe_load(
        Path(experiment_config_path).read_text(encoding="utf-8")
    )
    common_path = Path(experiment["common_config"])
    common_sha256 = hashlib.sha256(common_path.read_bytes()).hexdigest()
    if common_sha256 != experiment["common_config_sha256"]:
        raise ValueError(
            f"{common_path} sha256이 config.yaml 값과 다르다({common_sha256}). "
            "공통값이 바뀌었으면 기준 실행부터 다시 돌리고 config.yaml을 고친다."
        )
    common = yaml.safe_load(common_path.read_text(encoding="utf-8"))
    return ExperimentSettings(common, experiment)


# 공통 기준 실행(정해진 순서)과 이 실험의 실행을 이름 순서대로 돌려준다.
# 예: run_rag.py의 기본 실행 목록.
def list_run_specs(settings: ExperimentSettings) -> list[RunSpec]:
    common_runs = settings.common["runs"]
    run_order = settings.common["evaluation"]["predefined_run_order"]
    run_specs = [_to_run_spec(name, common_runs[name]) for name in run_order]
    for name, run_values in settings.experiment["runs"].items():
        run_specs.append(_to_run_spec(name, run_values))
    return run_specs


# 설정 파일의 실행 한 줄을 RunSpec으로 바꾼다. 공통 실행에는 없는 칸은 공통값(기성 임베딩, 제목 본문)이다.
# 예: list_run_specs가 실행마다 부른다.
def _to_run_spec(name: str, run_values: dict) -> RunSpec:
    search_text = run_values.get("search_text", "title_space_body")
    if search_text not in ("title_space_body", "contextual"):
        raise ValueError(f"{name}: search_text는 title_space_body·contextual 중 하나다")
    return RunSpec(
        name=name,
        retrieve=RetrieveMethod(run_values["retrieve"]),
        uses_reranker=bool(run_values["rerank"]),
        embedding=EmbeddingVariant(run_values.get("embedding", "base")),
        is_contextual=search_text == "contextual",
        first_stage_fusion=_to_first_stage_fusion(name, run_values),
    )


# 리랭커 순위와 1단계 순위를 섞는 값(k, 1단계 가중치)을 읽는다. 없으면 None(리랭커 순위 그대로).
# 예: first_stage_fusion: {k: 60, weight: 1.0}
def _to_first_stage_fusion(name: str, run_values: dict) -> tuple[int, float] | None:
    fusion_values = run_values.get("first_stage_fusion")
    if fusion_values is None:
        return None
    if not run_values["rerank"]:
        raise ValueError(f"{name}: first_stage_fusion은 리랭커 실행에만 쓴다")
    return int(fusion_values["k"]), float(fusion_values["weight"])
