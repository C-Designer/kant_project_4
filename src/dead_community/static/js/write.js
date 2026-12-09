import { main, params, postId, selectedTags, categories } from "./state.js?v=26";
import { escapeText } from "./html.js?v=26";
import { listLocation, postUrl } from "./urls.js?v=26";
import { api, notice } from "./api.js?v=26";
import { setTarget, refresh, target } from "./detail.js?v=26";

export let dirty = false;
const nicknameKey = "dc-nickname-v1";
function rememberedName() {
  try {
    return localStorage.getItem(nicknameKey) || "";
  } catch {
    return "";
  }
}
function rememberName(name) {
  try {
    localStorage.setItem(nicknameKey, name);
  } catch {}
}

function randomNickname(previous = "") {
  const adjectives = [
    "느긋한",
    "호기심많은",
    "차분한",
    "씩씩한",
    "다정한",
    "산뜻한",
    "부지런한",
    "생각하는",
    "웃는",
    "반가운",
    "용감한",
    "포근한",
  ];
  const nouns = [
    "수달",
    "고래",
    "참새",
    "여우",
    "고양이",
    "펭귄",
    "다람쥐",
    "토끼",
    "문어",
    "판다",
    "부엉이",
    "강아지",
  ];
  const values = crypto.getRandomValues(new Uint32Array(3));
  const base =
    adjectives[values[0] % adjectives.length] + nouns[values[1] % nouns.length];
  let number = values[2] % 1000;
  if (base + String(number).padStart(3, "0") === previous)
    number = (number + 1) % 1000;
  return base + String(number).padStart(3, "0");
}

const draftKey = "dc-post-draft-v1";
const draftStorage = {
  get() {
    try {
      const value = JSON.parse(localStorage.getItem(draftKey) || "null");
      if (!value || typeof value !== "object") return null;
      const draft = {};
      for (const key of ["title", "body", "name", "category"])
        draft[key] = typeof value[key] === "string" ? value[key] : "";
      draft.tags = Array.isArray(value.tags)
        ? value.tags.filter((k) => categories[k])
        : [categories[value.category] ? value.category : "free"];
      return draft.title.trim() || draft.body.trim() ? draft : null;
    } catch {
      return null;
    }
  },
  set(value) {
    try {
      localStorage.setItem(draftKey, JSON.stringify(value));
      return true;
    } catch {
      return false;
    }
  },
  clear() {
    try {
      localStorage.removeItem(draftKey);
    } catch {}
  },
};
const hint =
  "로그인 없이 작성할 수 있어요. 삭제 비밀번호로 글을 지울 수 있어요. 게시 후에는 수정할 수 없습니다.";
export function fields(isPost) {
  return (
    (isPost
      ? '<fieldset class="topic-picker"><legend>해시태그 <span class="field-note">여러 개 선택 가능</span></legend><div class="topic-options">' +
        Object.entries(categories)
          .map(
            ([k, v]) =>
              '<label class="topic-option"><input type="checkbox" name="tags" value="' +
              k +
              '"><span>#' +
              v.replace(/\s/g, "") +
              "</span></label>",
          )
          .join("") +
        '</div></fieldset><label>제목<input name="title" maxlength="120" placeholder="제목을 입력해 주세요" required></label>'
      : "") +
    '<label>내용<textarea rows="' +
    (isPost ? 9 : 4) +
    '" maxlength="4000" name="body" placeholder="궁금한 점과 생각을 자유롭게 남겨 주세요." required></textarea></label><div class="form-head"><span>' +
    (isPost
      ? "질문에 배경을 더하면 대화를 이어가기 좋아요."
      : "서로 다른 생각을 존중해 주세요.") +
    '</span><span id="char-count">0 / 4,000</span></div><div class="fields"><div class="nickname-field"><label for="author-name">닉네임 <span class="field-required">필수</span></label><div class="nickname-control"><input id="author-name" name="name" maxlength="40" pattern=".*\\S.*" placeholder="닉네임을 입력해 주세요" autocomplete="nickname" required><button type="button" class="reroll-name" aria-label="랜덤 닉네임 생성" title="새 닉네임 뽑기"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="8" cy="8" r="1" fill="currentColor"/><circle cx="16" cy="8" r="1" fill="currentColor"/><circle cx="12" cy="12" r="1" fill="currentColor"/><circle cx="8" cy="16" r="1" fill="currentColor"/><circle cx="16" cy="16" r="1" fill="currentColor"/></svg></button></div><span class="sr-only" id="nickname-status" role="status" aria-live="polite"></span></div><label>삭제 비밀번호 <span class="field-required">필수</span><input type="password" name="password" maxlength="128" pattern=".*\\S.*" placeholder="글을 삭제할 때 필요해요" autocomplete="new-password" required></label></div><p class="hint">' +
    hint +
    '</p><p class="form-error" role="alert"></p><div class="form-footer"><small id="draft-status">' +
    (isPost
      ? "제목·내용·닉네임은 이 기기에 임시저장됩니다."
      : "닉네임과 삭제 비밀번호를 입력해 주세요.") +
    '</small><div class="submit-actions">' +
    (isPost
      ? '<a class="secondary" href="' +
        escapeText(listLocation()) +
        '">취소</a>'
      : "") +
    '<button class="primary">' +
    (isPost ? "등록" : "댓글 등록") +
    "</button></div></div>"
  );
}
export function bindForm(isPost) {
  const form = main.querySelector("form");
  const status = document.querySelector("#draft-status");
  const discard = document.querySelector("#discard-draft");
  const counter = () => {
    document.querySelector("#char-count").textContent =
      form.elements.body.value.length.toLocaleString() + " / 4,000";
  };
  form.elements.name.value = rememberedName() || randomNickname();
  let conflict = false;
  function saveDraft() {
    if (!isPost) {
      dirty = !!form.elements.body.value.trim();
      return;
    }
    if (conflict) return;
    const data = Object.fromEntries(new FormData(form));
    data.tags = new FormData(form).getAll("tags");
    delete data.password;
    const meaningful = !!(data.title.trim() || data.body.trim());
    if (!meaningful) {
      draftStorage.clear();
      dirty = false;
      status.textContent = "제목이나 내용을 쓰면 이 기기에 저장됩니다.";
    } else {
      const saved = draftStorage.set(data);
      dirty = !saved;
      status.textContent = saved
        ? "임시저장됨 · 취소해도 초안 유지 · 비밀번호는 저장하지 않아요"
        : "임시저장 불가 · 화면을 닫으면 내용이 사라질 수 있어요.";
    }
    discard.hidden = !meaningful;
  }
  function applyTags(tags) {
    form.querySelectorAll('[name="tags"]').forEach((input) => {
      input.checked = tags.includes(input.value);
    });
  }
  function applyDraft(data) {
    for (const key of ["title", "body", "name"])
      if (typeof data[key] === "string") form.elements[key].value = data[key];
    applyTags(data.tags || [data.category || "free"]);
    if (!form.elements.name.value.trim())
      form.elements.name.value = randomNickname();
    counter();
  }
  if (isPost) {
    const draft = draftStorage.get();
    const incoming = {
      title: params.get("title") || "",
      body: "",
      name: form.elements.name.value,
      tags: [...selectedTags],
    };
    const hasIncoming = params.has("title") || selectedTags.length > 0;
    conflict = !!(
      draft &&
      hasIncoming &&
      ((params.has("title") && draft.title !== incoming.title) ||
        selectedTags.some((k) => !draft.tags.includes(k)))
    );
    if (conflict) {
      applyDraft(draft);
      form.hidden = true;
      discard.hidden = true;
      const chooser = document.createElement("section");
      chooser.className = "guide-card draft-choice";
      chooser.innerHTML =
        "<h2>작성하던 글이 있어요</h2><p>“" +
        escapeText(draft.title || "제목 없는 글") +
        '”을 이어 쓰거나, 선택한 주제로 새 글을 시작할 수 있어요.</p><p class="hint">새로 시작하면 기존 임시저장 글은 대체됩니다.</p><div class="actions"><button id="resume-draft" class="primary">기존 초안 이어쓰기</button><button id="new-draft">새 글로 시작</button></div>';
      form.before(chooser);
      const choose = (data) => {
        conflict = false;
        applyDraft(data);
        form.hidden = false;
        chooser.remove();
        saveDraft();
        form.elements.title.focus();
      };
      chooser.querySelector("#resume-draft").onclick = () => choose(draft);
      chooser.querySelector("#new-draft").onclick = () => choose(incoming);
    } else if (draft) {
      applyDraft(draft);
      status.textContent =
        "임시저장 글을 복원했어요. 비밀번호는 다시 입력해 주세요.";
      discard.hidden = false;
    } else {
      applyDraft(incoming);
      saveDraft();
    }
    discard.onclick = () => {
      if (!confirm("작성 중인 임시저장 글을 비울까요?")) return;
      draftStorage.clear();
      form.reset();
      applyTags(selectedTags);
      form.elements.name.value = rememberedName() || randomNickname();
      dirty = false;
      counter();
      discard.hidden = true;
      status.textContent = "임시저장 글을 비웠어요.";
    };
  }
  counter();
  form.addEventListener("input", (e) => {
    counter();
    if (e.target.name === "name") rememberName(e.target.value);
    saveDraft();
  });
  form.querySelector(".reroll-name").onclick = () => {
    const input = form.elements.name;
    input.value = randomNickname(input.value);
    rememberName(input.value);
    document.querySelector("#nickname-status").textContent =
      "새 닉네임: " + input.value;
    saveDraft();
  };
  form.onsubmit = async (e) => {
    e.preventDefault();
    const btn = form.querySelector(".primary");
    btn.disabled = true;
    form.querySelector(".form-error").textContent = "";
    try {
      const data = Object.fromEntries(new FormData(form));
      if (isPost) data.tags = new FormData(form).getAll("tags");
      else data.parent = target;
      const r = await api(
        isPost ? "/api/posts" : "/api/posts/" + postId + "/comments",
        "POST",
        data,
      );
      rememberName(data.name);
      dirty = false;
      if (isPost) {
        draftStorage.clear();
        location.href = postUrl(r.id);
        return;
      }
      form.reset();
      form.elements.name.value = rememberedName() || randomNickname();
      counter();
      setTarget(null);
      await refresh();
      notice("댓글을 등록했습니다.");
    } catch (err) {
      form.querySelector(".form-error").textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  };
}
