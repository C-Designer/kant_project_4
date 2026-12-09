"""학습 검색기 모델 파일 준비(learned_models.py) 테스트. 가짜 가중치와 가짜 드라이브로 돌아 네트워크를 쓰지 않는다."""

import hashlib
import sys
import zipfile

import httpx
import pytest

from src.dead_community.rag import learned_models

DRIVE_LINK = "https://drive.google.com/file/d/FILEID/view?usp=sharing"
# 2026-12-09 실제 드라이브가 큰 파일에 준 '그래도 다운로드' 확인 페이지의 폼 모양이다.
CONFIRM_PAGE = (
    '<form id="download-form" action="https://drive.usercontent.google.com/download">'
    '<input type="submit" value="Download anyway"/>'
    '<input type="hidden" name="id" value="FILEID">'
    '<input type="hidden" name="confirm" value="t">'
    '<input type="hidden" name="uuid" value="u-1"></form>'
)
QUOTA_PAGE = (
    '<p class="uc-error-subcaption">'
    "Too many users have viewed or downloaded this file recently.</p>"
)
FILE_HEADERS = {"content-disposition": 'attachment; filename="models.zip"'}


# 모델 폴더마다 다른 가짜 가중치 내용. 동결 값도 이 내용의 sha256으로 바꿔 둔다.
# 예: build_fake_outputs와 풀린 파일 확인이 같이 쓴다.
def to_fake_weights(model_dir: str) -> bytes:
    return model_dir.encode() * 1000


# 동결 sha256을 가짜 가중치 값으로 바꾼다. 테스트가 끝나면 원래대로 돌아온다.
# 예: 실제 4.8GB 모델 없이 묶기·풀기를 시험할 때.
@pytest.fixture(autouse=True)
def frozen_fake_weights(monkeypatch):
    for model_dir in learned_models.FROZEN_WEIGHTS_SHA256:
        fake_sha256 = hashlib.sha256(to_fake_weights(model_dir)).hexdigest()
        monkeypatch.setitem(learned_models.FROZEN_WEIGHTS_SHA256, model_dir, fake_sha256)


# 실험 결과 폴더 모양을 가짜로 만든다. 학습 부산물(checkpoints)도 넣어 묶기에서 빠지는지 본다.
# 예: build_fake_outputs(tmp_path / "outputs", has_chunk_vectors=True)
def build_fake_outputs(outputs_dir, has_chunk_vectors: bool):
    for model_dir in learned_models.FROZEN_WEIGHTS_SHA256:
        (outputs_dir / model_dir / "1_Pooling").mkdir(parents=True)
        weights_path = outputs_dir / model_dir / learned_models.WEIGHTS_FILE_NAME
        weights_path.write_bytes(to_fake_weights(model_dir))
        (outputs_dir / model_dir / "1_Pooling" / "config.json").write_text("{}")
    (outputs_dir / "tuned" / "checkpoints").mkdir()
    (outputs_dir / "tuned" / "checkpoints" / "optimizer.pt").write_bytes(b"x")
    if has_chunk_vectors:
        for vectors_name in learned_models.CHUNK_VECTORS_NAMES:
            (outputs_dir / vectors_name).write_bytes(b"vectors")
    return outputs_dir


# 가짜 결과 폴더를 묶은 zip의 바이트.
# 예: 가짜 드라이브가 돌려줄 파일.
@pytest.fixture
def zip_bytes(tmp_path) -> bytes:
    outputs_dir = build_fake_outputs(tmp_path / "source", has_chunk_vectors=True)
    zip_path = tmp_path / learned_models.ZIP_FILE_NAME
    learned_models.pack_models(outputs_dir, zip_path)
    return zip_path.read_bytes()


# 첫 요청에는 확인 페이지를, 확인 뒤 요청에는 file_response를 주는 가짜 드라이브 클라이언트.
# 예: build_drive_client(httpx.Response(200, content=zip_bytes, headers=FILE_HEADERS))
def build_drive_client(file_response: httpx.Response) -> httpx.Client:
    # 드라이브 주소면 확인 페이지를, 확인을 누른 요청이면 정해 둔 응답을 준다.
    # 예: download_zip이 보내는 두 요청.
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.host == "drive.google.com":
            return httpx.Response(200, html=CONFIRM_PAGE)
        assert request.url.params["confirm"] == "t"
        assert request.url.params["uuid"] == "u-1"
        return file_response

    return httpx.Client(transport=httpx.MockTransport(answer), follow_redirects=True)


# 확인 페이지를 지나면 '다운로드 한도 초과' 페이지를 주는 가짜 드라이브.
# 예: 많은 사람이 하루에 같은 파일을 받았을 때.
def build_quota_client() -> httpx.Client:
    return build_drive_client(httpx.Response(200, html=QUOTA_PAGE))


# 무엇을 요청해도 로그인 페이지를 주는 가짜 드라이브.
# 예: 공유 설정이 '제한됨'인 파일 링크.
def build_login_client() -> httpx.Client:
    login_page = httpx.Response(200, html="<html>Sign in</html>")
    return httpx.Client(transport=httpx.MockTransport(lambda request: login_page))


# 요청을 보내자마자 연결이 끊기는 가짜 클라이언트.
# 예: 받는 도중 와이파이가 끊겼을 때.
def build_dropped_client() -> httpx.Client:
    # 요청마다 연결 오류를 낸다.
    # 예: httpx가 서버에 닿지 못했을 때와 같은 예외.
    def drop(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("끊김", request=request)

    return httpx.Client(transport=httpx.MockTransport(drop))


# 불리면 테스트를 실패시키는 httpx.Client 자리.
# 예: 모델이 이미 있으면 드라이브에 요청하지 않는지 볼 때.
def refuse_network(**client_options) -> httpx.Client:
    pytest.fail("모델이 있는데 드라이브에 요청했다")


# ---------------------------------------------------------------- 링크와 묶기


def test_drive_file_id_is_read_from_share_link_and_old_link():
    share_link_id = learned_models.parse_drive_file_id(DRIVE_LINK)
    old_link_id = learned_models.parse_drive_file_id(
        "https://drive.google.com/open?id=1AbC-_x9"
    )

    assert share_link_id == "FILEID"
    assert old_link_id == "1AbC-_x9"


def test_folder_link_is_refused_because_it_has_no_file_id():
    folder_link = "https://drive.google.com/drive/folders/1AbC?usp=sharing"

    with pytest.raises(learned_models.ModelFileError, match="폴더"):
        learned_models.parse_drive_file_id(folder_link)


def test_pack_stops_when_chunk_vectors_are_missing(tmp_path):
    outputs_dir = build_fake_outputs(tmp_path / "outputs", has_chunk_vectors=False)

    with pytest.raises(learned_models.ModelFileError, match="한 번 켜면 생긴다"):
        learned_models.pack_models(outputs_dir, tmp_path / "models.zip")


def test_pack_keeps_model_folders_and_chunk_vectors_but_not_checkpoints(tmp_path):
    outputs_dir = build_fake_outputs(tmp_path / "outputs", has_chunk_vectors=True)
    zip_path = tmp_path / "models.zip"

    learned_models.pack_models(outputs_dir, zip_path)

    member_names = zipfile.ZipFile(zip_path).namelist()
    assert "tuned/model/model.safetensors" in member_names
    assert "tuned-reranker/model/1_Pooling/config.json" in member_names
    assert all(name in member_names for name in learned_models.CHUNK_VECTORS_NAMES)
    assert not any("checkpoints" in name for name in member_names)
    assert not (tmp_path / "models.zip.part").exists()


# ---------------------------------------------------------------- 자동 받기


def test_ensure_models_does_not_touch_network_when_weights_exist(
    tmp_path, monkeypatch
):
    outputs_dir = build_fake_outputs(tmp_path / "outputs", has_chunk_vectors=True)
    monkeypatch.setattr(learned_models.httpx, "Client", refuse_network)

    learned_models.ensure_models(outputs_dir)


def test_ensure_models_stops_when_models_and_link_are_both_missing(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(learned_models, "MODELS_DRIVE_LINK", "")

    with pytest.raises(learned_models.ModelFileError, match="MODELS_DRIVE_LINK"):
        learned_models.ensure_models(tmp_path / "empty")


def test_ensure_models_downloads_unpacks_and_deletes_zip_in_fresh_clone(
    tmp_path, monkeypatch, zip_bytes
):
    outputs_dir = tmp_path / "fresh-clone" / "outputs" / "rag" / "learned"
    file_response = httpx.Response(200, content=zip_bytes, headers=FILE_HEADERS)
    drive_client = build_drive_client(file_response)
    monkeypatch.setattr(learned_models, "MODELS_DRIVE_LINK", DRIVE_LINK)
    monkeypatch.setattr(
        learned_models.httpx, "Client", lambda **client_options: drive_client
    )

    learned_models.ensure_models(outputs_dir)

    weights_path = outputs_dir / "tuned" / "model" / "model.safetensors"
    assert weights_path.read_bytes() == to_fake_weights("tuned/model")
    assert (outputs_dir / "tuned" / "chunk-vectors.npy").read_bytes() == b"vectors"
    assert not (outputs_dir / learned_models.ZIP_FILE_NAME).exists()


@pytest.mark.parametrize(
    ("build_client", "expected_message"),
    [
        (build_quota_client, "Too many users"),
        (build_login_client, "링크가 있는 모든 사용자"),
        (build_dropped_client, "끊겼다"),
    ],
    ids=["quota-page", "login-page", "connection-dropped"],
)
def test_download_turns_drive_failures_into_model_file_error(
    tmp_path, build_client, expected_message
):
    zip_path = tmp_path / "download" / "models.zip"

    with pytest.raises(learned_models.ModelFileError, match=expected_message):
        learned_models.download_zip(DRIVE_LINK, zip_path, build_client())

    assert not zip_path.exists()


def test_download_stops_and_leaves_no_zip_when_file_is_cut_short(tmp_path):
    short_headers = {**FILE_HEADERS, "content-length": "10"}
    file_response = httpx.Response(200, content=b"abc", headers=short_headers)
    zip_path = tmp_path / "download" / "models.zip"

    with pytest.raises(learned_models.ModelFileError, match="덜 받았다"):
        learned_models.download_zip(
            DRIVE_LINK, zip_path, build_drive_client(file_response)
        )

    assert not zip_path.exists()


def test_download_command_without_link_is_an_argument_error(tmp_path, monkeypatch):
    monkeypatch.setattr(learned_models, "MODELS_DRIVE_LINK", "")
    command_line = ["learned_models", "download", "--outputs-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", command_line)

    with pytest.raises(SystemExit):
        learned_models.main()


# ---------------------------------------------------------------- 풀기 전 확인


def test_unpack_stops_before_overwriting_when_weights_differ(tmp_path):
    outputs_dir = build_fake_outputs(tmp_path / "outputs", has_chunk_vectors=True)
    wrong_zip_path = tmp_path / "wrong.zip"
    with zipfile.ZipFile(wrong_zip_path, "w") as archive:
        archive.writestr("tuned/model/model.safetensors", b"other weights")
        archive.writestr(
            "tuned-reranker/model/model.safetensors",
            to_fake_weights("tuned-reranker/model"),
        )

    with pytest.raises(learned_models.ModelFileError, match="다르다"):
        learned_models.unpack_models(wrong_zip_path, outputs_dir)

    weights_path = outputs_dir / "tuned" / "model" / "model.safetensors"
    assert weights_path.read_bytes() == to_fake_weights("tuned/model")


def test_unpack_refuses_zip_with_unknown_file(tmp_path):
    unknown_zip_path = tmp_path / "unknown.zip"
    with zipfile.ZipFile(unknown_zip_path, "w") as archive:
        archive.writestr("run-me.bat", b"x")

    with pytest.raises(learned_models.ModelFileError, match="모르는 파일"):
        learned_models.unpack_models(unknown_zip_path, tmp_path / "outputs")


def test_unpack_reports_broken_zip_such_as_saved_html_page(tmp_path):
    html_zip_path = tmp_path / "html.zip"
    html_zip_path.write_bytes(b"<html>not a zip</html>")

    with pytest.raises(learned_models.ModelFileError, match="깨졌다"):
        learned_models.unpack_models(html_zip_path, tmp_path / "outputs")
