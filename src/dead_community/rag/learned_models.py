"""게시판 학습 검색기(RAG_RETRIEVER=learned)가 쓰는 임베딩·리랭커 파일을 준비한다. 없으면 구글 드라이브 링크에서 받는다.
가중치 model.safetensors sha256이 test100 동결 값(test100-freeze.md)과 다르면 멈춘다. 위치는 저장소 루트 기준이다."""

import argparse
import hashlib
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import BinaryIO

import httpx

REPO_ROOT = Path(__file__).resolve().parents[3]
# 실험(run_test100.bat)과 같은 자리다. 저장소 루트 기준이라 어느 폴더에서 실행해도 같은 곳을 본다.
OUTPUTS_DIR = REPO_ROOT / "outputs/rag/jeongro-261208-learned-rag"
# 드라이브에 올린 zip의 공유 링크. 공유는 '링크가 있는 모든 사용자'로 한다.
MODELS_DRIVE_LINK = (
    "https://drive.google.com/file/d/1pF9EAdCI3E1jEcv0dBVWNmeXnicR8RRs/view?usp=sharing"
)
# zip도 outputs 폴더 안에 둔다. .gitignore 대상이라 4.8GB zip을 실수로 커밋할 일이 없다.
ZIP_FILE_NAME = "learned-rag-models.zip"
WEIGHTS_FILE_NAME = "model.safetensors"
# test100-freeze.md에 적은 값이다. 다른 가중치로는 test100 결과가 재현되지 않는다.
FROZEN_WEIGHTS_SHA256 = {
    "tuned/model": "83bee9a3662ff34fbd9c553be6e2e24fff60aa7b9a059439294a3cc45a684dda",
    "tuned-reranker/model": "18e9cbb2b74ddd6cd8ea8b0e398a4dbaa223054f51f1d93bbc654cfc61245182",
}
# 조각 임베딩과, 그 임베딩을 만든 조각 글·가중치의 해시 값. GPU 없이 새로 만들면 오래 걸려서 zip에 같이 넣는다.
CHUNK_VECTORS_NAMES = ("tuned/chunk-vectors.npy", "tuned/chunk-vectors.json")
MODEL_DIR_PREFIXES = tuple(f"{model_dir}/" for model_dir in FROZEN_WEIGHTS_SHA256)
DRIVE_DOWNLOAD_URL = "https://drive.google.com/uc"
# 공유 링크(/file/d/<ID>/view)와 예전 링크(open?id=<ID>, uc?id=<ID>) 둘 다 받는다.
DRIVE_FILE_ID_PATTERNS = (r"/file/d/([-\w]+)", r"[?&]id=([-\w]+)")
DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 60


# 가중치가 없거나 동결 값과 다르거나, zip이 깨졌거나, 드라이브에서 못 받았다.
# 예: 공유 설정이 '제한됨'인 링크로 받거나, 다른 학습 결과 폴더를 묶으려 할 때.
class ModelFileError(RuntimeError):
    pass


# 두 모델 폴더와 조각 임베딩을 zip 하나로 묶는다. 묶기 전에 가중치를 동결 값과 대조한다.
# 예: 구글 드라이브에 올리기 전에 내 컴퓨터에서.
def pack_models(outputs_dir: Path, zip_path: Path) -> None:
    check_frozen_weights(outputs_dir)
    _check_chunk_vectors_exist(outputs_dir)
    part_path = _to_part_path(zip_path)
    # 가중치는 압축해도 거의 안 줄어서 저장만 한다(묶는 시간이 짧다).
    with zipfile.ZipFile(part_path, "w", zipfile.ZIP_STORED) as archive:
        for file_path in _list_packed_files(outputs_dir):
            archive.write(file_path, file_path.relative_to(outputs_dir).as_posix())
    part_path.replace(zip_path)


# 받은 zip을 실험 결과 폴더에 푼다. 풀기 전에 zip 안의 이름과 가중치를 본다.
# 예: 자동 받기가 막혀 팀원이 브라우저로 받은 zip을 풀 때.
def unpack_models(zip_path: Path, outputs_dir: Path) -> None:
    try:
        with zipfile.ZipFile(zip_path) as archive:
            _check_zip_members(archive)  # 잘못된 zip이 기존 모델을 덮어쓰기 전에 멈춘다
            archive.extractall(outputs_dir)
    except zipfile.BadZipFile as error:
        raise ModelFileError(f"{zip_path}가 깨졌다(다시 받는다)") from error


# 드라이브 공유 링크의 zip을 받는다. 실패는 ModelFileError.
# 예: ensure_models가 부른다. 큰 파일은 '그래도 다운로드' 확인 페이지를 한 번 거친다.
def download_zip(drive_link: str, zip_path: Path, client: httpx.Client) -> None:
    file_id = parse_drive_file_id(drive_link)
    zip_path.parent.mkdir(parents=True, exist_ok=True)  # 처음 받는 저장소에는 없다
    try:
        download_url, download_params = _find_download_request(client, file_id)
        _save_drive_file(client, download_url, download_params, zip_path)
    except httpx.HTTPError as error:
        raise ModelFileError(
            f"드라이브에서 받다가 끊겼다(다시 실행): {error}"
        ) from error


# 두 모델이 없으면 드라이브에서 받아 풀고, 받은 zip은 지운다. 이미 있으면 아무것도 안 한다.
# 예: 학습 검색기를 처음 켤 때 게시판이 부른다. 실패는 ModelFileError.
def ensure_models(outputs_dir: Path = OUTPUTS_DIR) -> None:
    if _has_all_weights(outputs_dir):
        return
    if not MODELS_DRIVE_LINK:
        raise ModelFileError(
            f"{outputs_dir}에 모델이 없고 MODELS_DRIVE_LINK도 비어 있다"
        )
    zip_path = outputs_dir / ZIP_FILE_NAME
    print(f"학습 모델을 드라이브에서 받는다(약 4.8GB, 처음 한 번만): {outputs_dir}")
    with httpx.Client(
        follow_redirects=True, timeout=DOWNLOAD_TIMEOUT_SECONDS
    ) as client:
        download_zip(MODELS_DRIVE_LINK, zip_path, client)
    unpack_models(zip_path, outputs_dir)
    zip_path.unlink()  # 다 풀었으면 같은 4.8GB를 디스크에 두 번 둘 이유가 없다


# 두 가중치가 test100 동결 값과 같은지 본다. 없거나 다르면 ModelFileError.
# 예: 묶기 전에 내 폴더를 대조할 때.
def check_frozen_weights(outputs_dir: Path) -> None:
    for model_dir, frozen_sha256 in FROZEN_WEIGHTS_SHA256.items():
        weights_path = outputs_dir / model_dir / WEIGHTS_FILE_NAME
        if not weights_path.is_file():
            raise ModelFileError(f"{weights_path}가 없다")
        with weights_path.open("rb") as weights_file:
            _check_sha256(weights_file, frozen_sha256, str(weights_path))


# 드라이브 파일 링크에서 파일 ID를 꺼낸다. 폴더 링크처럼 ID가 없으면 ModelFileError.
# 예: parse_drive_file_id("https://drive.google.com/file/d/1AbC/view?usp=sharing") -> "1AbC"
def parse_drive_file_id(drive_link: str) -> str:
    for pattern in DRIVE_FILE_ID_PATTERNS:
        match = re.search(pattern, drive_link)
        if match:
            return match.group(1)
    raise ModelFileError(
        f"드라이브 파일 링크가 아니다(폴더 말고 zip 파일 링크): {drive_link}"
    )


# 명령줄에서 pack(묶기)·download(받고 풀기)·unpack(풀기)을 부른다.
# 예: python -X utf8 -m src.dead_community.rag.learned_models pack --outputs-dir …
def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    zip_path = args.zip or args.outputs_dir / ZIP_FILE_NAME
    drive_link = args.link or MODELS_DRIVE_LINK

    if args.command == "pack":
        pack_models(args.outputs_dir, zip_path)
        print(f"묶었다: {zip_path} (가중치 sha256 동결 값과 같음)")
        return
    if args.command == "download" and not drive_link:
        parser.error("download에는 --link(드라이브 zip 파일 공유 링크)가 필요하다")
    if args.command == "download":
        with httpx.Client(
            follow_redirects=True, timeout=DOWNLOAD_TIMEOUT_SECONDS
        ) as client:
            download_zip(drive_link, zip_path, client)
    unpack_models(zip_path, args.outputs_dir)
    print(f"풀었다: {args.outputs_dir} (가중치 sha256 동결 값과 같음)")


# 명령줄 인자. zip 기본 위치는 outputs 폴더 안이고, 링크 기본값은 MODELS_DRIVE_LINK다.
# 예: main이 처음에 부른다.
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="학습한 임베딩·리랭커 zip 묶기·받기·풀기"
    )
    parser.add_argument(
        "command",
        choices=["pack", "download", "unpack"],
        help="download는 받고 바로 푼다",
    )
    parser.add_argument("--link", help="드라이브 zip 파일 공유 링크(download)")
    parser.add_argument(
        "--zip", type=Path, help=f"기본: outputs 폴더의 {ZIP_FILE_NAME}"
    )
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    return parser


# 두 가중치 파일이 모두 있는지만 본다. 해시는 받을 때와 묶을 때 대조한다.
# 예: 게시판을 켤 때마다 4.8GB를 다시 읽지 않으려고.
def _has_all_weights(outputs_dir: Path) -> bool:
    weights_paths = [
        outputs_dir / model_dir / WEIGHTS_FILE_NAME
        for model_dir in FROZEN_WEIGHTS_SHA256
    ]
    return all(weights_path.is_file() for weights_path in weights_paths)


# 조각 임베딩 파일이 있는지 본다. 없으면 팀원이 GPU 없이 새로 만들게 되니 묶지 않는다.
# 예: pack_models가 묶기 전에.
def _check_chunk_vectors_exist(outputs_dir: Path) -> None:
    for vectors_name in CHUNK_VECTORS_NAMES:
        vectors_path = outputs_dir / vectors_name
        if not vectors_path.is_file():
            raise ModelFileError(
                f"{vectors_path}가 없다(학습 검색기로 게시판을 한 번 켜면 생긴다)"
            )


# 묶을 파일 목록. checkpoints 같은 학습 부산물은 빼고 model 폴더 안과 조각 임베딩만 담는다.
# 예: pack_models가 zip에 넣을 파일을 고를 때.
def _list_packed_files(outputs_dir: Path) -> list[Path]:
    packed_files = []
    for model_dir in FROZEN_WEIGHTS_SHA256:
        model_paths = sorted((outputs_dir / model_dir).rglob("*"))
        packed_files.extend(path for path in model_paths if path.is_file())
    vectors_paths = [outputs_dir / vectors_name for vectors_name in CHUNK_VECTORS_NAMES]
    packed_files.extend(vectors_paths)
    return packed_files


# zip 안의 파일 이름과 가중치를 풀지 않고 본다. 모르는 파일이 있어도 멈춘다.
# 예: unpack_models가 풀기 전에.
def _check_zip_members(archive: zipfile.ZipFile) -> None:
    member_names = archive.namelist()
    unknown_names = [name for name in member_names if not _is_known_member(name)]
    if unknown_names:
        raise ModelFileError(f"zip에 모르는 파일이 있다: {unknown_names[:3]}")
    for model_dir, frozen_sha256 in FROZEN_WEIGHTS_SHA256.items():
        weights_name = f"{model_dir}/{WEIGHTS_FILE_NAME}"
        if weights_name not in member_names:
            raise ModelFileError(f"zip에 {weights_name}가 없다")
        with archive.open(weights_name) as weights_file:
            _check_sha256(weights_file, frozen_sha256, weights_name)


# zip에 들어 있어도 되는 파일인지 본다. 모델 폴더 안이거나 조각 임베딩 파일이면 된다.
# 예: _check_zip_members가 이름마다 부른다.
def _is_known_member(name: str) -> bool:
    return name.startswith(MODEL_DIR_PREFIXES) or name in CHUNK_VECTORS_NAMES


# 열린 파일의 sha256을 동결 값과 대조한다. 2GB가 넘어도 나눠 읽는다.
# 예: 폴더의 가중치와 zip 안의 가중치를 같은 방법으로 볼 때.
def _check_sha256(binary_file: BinaryIO, frozen_sha256: str, label: str) -> None:
    if hashlib.file_digest(binary_file, "sha256").hexdigest() != frozen_sha256:
        raise ModelFileError(f"{label} sha256이 test100 동결 값과 다르다")


# 다 쓰기 전 이름. 다 쓴 뒤에만 원래 이름으로 바꿔, 덜 쓴 zip이 완성본처럼 남지 않게 한다.
# 예: 묶다가 디스크가 차거나 받다가 끊겼을 때.
def _to_part_path(zip_path: Path) -> Path:
    return zip_path.with_name(f"{zip_path.name}.part")


# 첫 요청으로 실제 다운로드 주소를 찾는다. 확인 페이지 없이 바로 파일이 오면 첫 주소를 그대로 쓴다.
# 예: 499MB 공개 파일은 download-form이 든 확인 페이지가 왔다(2026-12-09 확인).
def _find_download_request(
    client: httpx.Client, file_id: str
) -> tuple[str, dict[str, str]]:
    first_params = {"id": file_id}
    with client.stream("GET", DRIVE_DOWNLOAD_URL, params=first_params) as response:
        if "content-disposition" in response.headers:
            return DRIVE_DOWNLOAD_URL, first_params
        page = response.read().decode("utf-8", "replace")
        status_code = response.status_code
    return _parse_download_form(page, status_code)


# 확인 페이지의 download-form에서 주소와 숨은 입력값(id·confirm·uuid)을 꺼낸다. 폼이 없으면 오류 페이지다.
# 예: _find_download_request가 받은 페이지.
def _parse_download_form(page: str, status_code: int) -> tuple[str, dict[str, str]]:
    form_parser = _DownloadFormParser()
    form_parser.feed(page)
    if form_parser.action is None:
        raise _to_drive_page_error(page, status_code)
    return form_parser.action, form_parser.hidden_params


# 실제 파일을 .part로 받고, 다 받은 뒤에만 zip 이름으로 바꾼다.
# 예: 끊기면 처음부터 다시 받는다(이어받기 없음. 자주 끊기면 Range 이어받기를 붙인다).
def _save_drive_file(
    client: httpx.Client, url: str, params: dict[str, str], zip_path: Path
) -> None:
    part_path = _to_part_path(zip_path)
    with client.stream("GET", url, params=params) as response:
        if "content-disposition" not in response.headers:
            page = response.read().decode("utf-8", "replace")
            raise _to_drive_page_error(page, response.status_code)
        _write_stream(response, part_path)
    part_path.replace(zip_path)


# 응답 본문을 파일에 쓰며 진행 상황을 한 줄로 덮어 쓴다. 받은 크기가 Content-Length와 다르면 멈춘다.
# 예: 4.8GB를 받는 동안 멈춘 것처럼 보이지 않게.
def _write_stream(response: httpx.Response, part_path: Path) -> None:
    total_bytes = int(response.headers.get("content-length", 0))
    written_bytes = 0
    with part_path.open("wb") as part_file:
        for chunk in response.iter_bytes(DOWNLOAD_CHUNK_BYTES):
            part_file.write(chunk)
            written_bytes += len(chunk)
            progress = f"{written_bytes / 1e9:.2f} / {total_bytes / 1e9:.2f} GB"
            print(f"\r받는 중 {progress}", end="", flush=True)
    print()
    if total_bytes and written_bytes != total_bytes:
        raise ModelFileError(
            f"덜 받았다({written_bytes}/{total_bytes}바이트, 다시 실행)"
        )


# 드라이브가 파일 대신 준 페이지를 오류로 바꾼다. 구글 안내 문구(uc-error-subcaption)가 있으면 싣는다.
# 예: 공유가 '제한됨'이거나 다운로드 한도에 걸렸을 때.
def _to_drive_page_error(page: str, status_code: int) -> ModelFileError:
    reason = "공유 설정이 '링크가 있는 모든 사용자'인지 확인한다"
    caption = re.search(r'class="uc-error-subcaption">(.*?)</p>', page, re.DOTALL)
    if caption:
        reason = re.sub(r"<[^>]+>", "", caption.group(1)).strip()
    return ModelFileError(
        f"드라이브가 파일 대신 페이지를 줬다(HTTP {status_code}): {reason}"
    )


# 확인 페이지에서 id가 download-form인 폼의 action과 숨은 입력값만 모은다.
# 예: _parse_download_form이 쓴다. 속성 순서와 &amp; 같은 엔티티는 표준 파서가 처리한다.
class _DownloadFormParser(HTMLParser):
    # 아직 폼을 못 찾은 상태로 시작한다.
    # 예: 페이지마다 새로 만든다.
    def __init__(self) -> None:
        super().__init__()
        self.action: str | None = None
        self.hidden_params: dict[str, str] = {}
        self._is_in_form = False

    # 폼 시작 태그면 action을 적고, 폼 안의 숨은 입력값이면 이름·값을 모은다.
    # 예: <input type="hidden" name="confirm" value="t">
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "form" and attributes.get("id") == "download-form":
            self.action = attributes.get("action")
            self._is_in_form = True
            return
        is_hidden_input = tag == "input" and attributes.get("type") == "hidden"
        if self._is_in_form and is_hidden_input and attributes.get("name"):
            self.hidden_params[attributes["name"]] = attributes.get("value") or ""

    # 폼이 끝나면 뒤의 입력값은 모으지 않는다.
    # 예: </form>
    def handle_endtag(self, tag: str) -> None:
        if tag == "form":
            self._is_in_form = False


if __name__ == "__main__":
    main()
