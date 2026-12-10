import { path, main, setCommunity, setOverview } from "./state.js?v=32";
import { escapeText } from "./html.js?v=32";
import { listLocation, writeUrl, back } from "./urls.js?v=32";
import { api } from "./api.js?v=32";
import { detail, loading, setTarget, refresh } from "./detail.js?v=32";
import { fields, bindForm } from "./write.js?v=32";
import { shell } from "./shell.js?v=32";
import { feed } from "./feed.js?v=32";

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
          "답글 안내",
          "게시글과 댓글에는 AI가 작성한 답글이 달릴 수 있습니다.",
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
