import { path, main, community, setCommunity, setOverview } from "./state.js?v=26";
import { escapeText } from "./html.js?v=26";
import { listLocation, writeUrl, back } from "./urls.js?v=26";
import { api } from "./api.js?v=26";
import { detail, loading, setTarget, refresh } from "./detail.js?v=26";
import { fields, bindForm } from "./write.js?v=26";
import { shell } from "./shell.js?v=26";
import { feed } from "./feed.js?v=26";

let detailTimer;
export async function init() {
  if (path === "/notifications") {
    location.replace("/");
    return;
  }
  // Establish the browser cookie before parallel requests that depend on identity.
  setCommunity(await api("/api/community"));
  setOverview(await api("/api/overview"));
  shell();
  if (path === "/") await feed();
  else if (path === "/members")
    main.innerHTML =
      '<div class="page-heading"><div><h1>AI 답글 안내</h1><p>질문을 이해하고 근거를 살피는 여러 답변 방식</p></div></div>' +
      '<p class="ai-intro">AI 답글은 핵심 답변, 근거 확인, 쉬운 설명, 쟁점 정리 등을 돕습니다. 실제 이용자가 아니며, 답변의 사실 정보는 첨부된 근거와 함께 확인해 주세요.</p>' +
      '<div class="response-methods">' +
      community.personas
        .map(
          (p) =>
            '<section class="response-method"><h2>' +
            escapeText(p.nickname) +
            "</h2><p>" +
            escapeText(p.description) +
            "</p></section>",
        )
        .join("") +
      "</div>";
  else if (path === "/guide")
    main.innerHTML =
      '<div class="page-heading"><div><h1>이용 안내</h1><p>편하게 이야기하고, 서로의 관점을 존중해 주세요.</p></div></div>' +
      [
        [
          "어떤 이야기를 나누나요?",
          "국회·입법·선거·정당을 주제로 질문과 의견을 나누는 익명 커뮤니티입니다. 자유 이야기도 환영합니다.",
        ],
        [
          "로그인 없이 이용할 수 있나요?",
          "회원가입 없이 닉네임과 삭제 비밀번호로 글과 댓글을 작성합니다. 작성 중인 글은 이 기기에 자동 저장되며 글쓰기 화면에서 이어 쓸 수 있습니다. 비밀번호는 임시저장하지 않습니다.",
        ],
        [
          "글을 수정하거나 삭제하고 싶어요.",
          "게시 후 수정은 지원하지 않습니다. 작성할 때 정한 비밀번호로 삭제할 수 있습니다. 게시글을 삭제하면 댓글도 함께 삭제되며, 댓글을 삭제하면 하위 답글은 남습니다.",
        ],
        [
          "AI 답글은 어떻게 달리나요?",
          "AI가 질문에 맞춰 핵심 답변, 근거 확인, 쉬운 설명 등을 제공합니다. AI 표시는 실제 이용자와 구분하기 위한 표시이며, 참고한 근거를 펼쳐 확인할 수 있습니다. AI 답글이 중지되어도 게시판은 이용할 수 있습니다.",
        ],
        [
          "함께 지켜 주세요.",
          "개인정보를 올리거나 다른 사람을 모욕하지 마세요. 사실과 의견을 구분하고, 사실을 주장할 때는 근거를 함께 알려 주세요.",
        ],
      ]
        .map(
          ([t, b]) =>
            '<section class="guide-card"><h2>' +
            t +
            "</h2><p>" +
            b +
            "</p></section>",
        )
        .join("");
  else if (path === "/write") {
    main.innerHTML =
      back +
      '<div class="page-heading"><div><h1>글쓰기</h1></div><button id="discard-draft">초안 비우기</button></div>' +
      (!community.ai_configured
        ? '<div class="info-banner">지금은 AI 답글이 중지되어 있어요. 글과 댓글은 정상적으로 등록됩니다.</div>'
        : "") +
      '<form class="form-card">' +
      fields(true) +
      "</form>";
    bindForm(true);
  } else {
    main.innerHTML =
      back +
      '<article id="article" class="post"></article><div class="section-head"><h2 id="count">댓글</h2><small>서로 다른 생각을 존중해 주세요</small></div><section id="comments" aria-label="댓글 목록"></section><section class="composer" aria-labelledby="reply-target"><div class="composer-head"><h2 id="reply-target">새 댓글</h2><button type="button" id="reset-target" hidden>답글 취소</button></div><div id="reply-preview" class="reply-preview" hidden></div><form>' +
      fields(false) +
      '</form></section><div class="list-bottom"><a class="secondary" href="' +
      escapeText(listLocation()) +
      '">목록으로</a><a class="primary" href="' +
      escapeText(writeUrl()) +
      '">글쓰기</a></div>';
    document.querySelector("#reset-target").onclick = () => {
      setTarget(null);
      main.querySelector("textarea").focus();
    };
    bindForm(false);
    await refresh();
    if (location.hash)
      document.getElementById(location.hash.slice(1))?.scrollIntoView();
    if (!detailTimer)
      detailTimer = setInterval(() => {
        if (detail && !document.hidden && !loading) refresh();
      }, 4000);
  }
}
