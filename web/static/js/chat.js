// The chat: what was said, and the box to type in.

import { attempt, call, drawing, h, icon, many, skeleton, smallPlug } from "./tools.js";
import { isBusy, mine, onChange, picture, savedTurn } from "./live.js";
import { answerText, pullLine } from "./text.js";

const STARTERS = [
  "In a few sentences, why do we need sleep?",
  "Explain recursion to a ten-year-old",
  "Write a short poem about a power cut",
  "Give me three ideas for a weekend in Chennai",
];

let chat = null;        // the number of the chat on the screen, or null for a new one
let turns = [];         // its turns, oldest first
let page, thread;
const shown = new Map();        // turn number -> its <article>
let toCheck = null;     // a turn whose check begins when the new spare is ready
let refused = null;     // that check was refused: { number, why }

/** The page for one chat. `number` is null for a new one. */
export async function showChat(place, number) {
  page = place;
  stayAtTheEnd(page);
  chat = number;
  turns = [];
  shown.clear();
  drawComposer();
  if (!chat) return drawWelcome();
  page.replaceChildren(h("div", { class: "inner" }, skeleton()));
  const notice = h("p", { class: "notice", role: "alert" });
  let rows = null;
  const well = await attempt(notice, async () => { rows = await call("GET", `/chats/${number}`); });
  if (chat !== number || page !== place || !place.isConnected) return;  // somebody left in the meantime
  if (!well) return page.replaceChildren(h("div", { class: "inner" }, notice));
  if (!rows.length) return drawMissing();
  turns = rows.map(savedTurn);
  addNewTurns();                // one may have begun while we were loading
  drawThread();
  document.title = `${(turns[0].title ?? turns[0].question).slice(0, 60)} | Pull the Plug`;
}

/** The wall and a phone's keyboard make the page lower. The newest words must stay in sight. */
function stayAtTheEnd(place) {
  let atTheEnd = true, size = "";
  const sizeNow = () => `${place.clientWidth} x ${place.clientHeight}`;
  place.onscroll = () => {
    if (size !== sizeNow()) return;     // nobody scrolled, the text only moved because the page has a new size
    atTheEnd = place.scrollHeight - place.scrollTop - place.clientHeight < 120;
  };
  new ResizeObserver(() => {
    size = sizeNow();
    if (atTheEnd && chat) place.scrollTop = place.scrollHeight;
  }).observe(place);
}

export function leaveChat() {
  page = null;
  toCheck = refused = null;
}

function drawWelcome() {
  document.title = "Pull the Plug";
  page.replaceChildren(h("div", { class: "inner welcome" },
    h("h1", {}, "Ask me something. Then pull a plug ", smallPlug(), " while I answer."),
    h("p", { class: "lead" }, "One language model runs on this computer, split over three programs. " +
      "Kill one in the middle of a sentence, and the sentence still gets finished, with the same words."),
    h("div", { class: "starters" }, STARTERS.map((text) =>
      h("button", { type: "button", onclick: () => send(text) }, icon("chat"), text))),
    h("p", { class: "lead" }, "Or use it for a job: ", h("a", { href: "#/use" }, "see the use cases"))));
}

function drawMissing() {
  page.replaceChildren(h("div", { class: "inner" }, h("h1", {}, "This chat was deleted"),
    h("p", { class: "lead" }, "Your other chats are in the ", h("a", { href: "#/history" }, "history"), ".")));
}

function drawThread() {
  thread = h("div", { class: "inner thread" });
  page.replaceChildren(thread);
  for (const turn of turns) drawTurn(turn);
  page.scrollTop = page.scrollHeight;
}

// ---- One question with its answer

/** The live version of a turn knows more than the saved one, so it wins. */
function newest(turn) {
  const live = picture.turns.get(turn.number);
  if (!live) return turn;
  return live.question ? live : Object.assign(turn, live);
}

function drawTurn(saved) {
  const turn = newest(saved);
  const article = h("article", { class: "turn" },
    turn.dropped > 0 && h("p", { class: "dropped" },
      `This chat has become long. The model no longer sees the first ${many(turn.dropped, "question")}.`),
    asked(turn), h("div", { class: "answer" }), h("div", { class: "pulls" }), h("div", { class: "tools" }));
  shown.get(turn.number)?.replaceWith(article);
  if (!article.isConnected) thread.append(article);
  shown.set(turn.number, article);
  drawAnswer(turn);
}

/** The question. A use case shows its short title, and the whole prompt on request. */
function asked(turn) {
  if (!turn.title) return h("div", { class: "asked-text" }, turn.question);
  return h("div", { class: "asked-text" }, turn.title,
    h("details", {}, h("summary", {}, "What the model got to read"), h("p", { tabindex: "0" }, turn.question)));
}

const isLive = (turn) => picture.current.includes(turn.number) && !turn.done && !turn.failed;

function drawAnswer(turn) {
  const article = shown.get(turn.number);
  const live = isLive(turn);
  article.querySelector(".answer").replaceChildren(
    ...(turn.words || !live ? answerText(turn, live) : [h("p", { class: "waiting" }, readingText(turn))]));
  article.querySelector(".pulls").replaceChildren(...turn.marks.map((mark) => pullLine(mark, turn.done)).filter(Boolean));
  drawTools(turn, article.querySelector(".tools"), live);
}

function readingText(turn) {
  if (picture.phase === "loading") return "The model is still loading. Your answer comes right after that.";
  if (turn.known) return `Reading the ${turn.asked - turn.known} new tokens. The other ${turn.known} are still in memory.`;
  return turn.asked ? `Reading ${many(turn.asked, "token")}.` : "Connecting.";
}

function drawTools(turn, place, live) {
  if (live) return place.replaceChildren();
  const notice = h("span", { class: "notice", role: "status" }, refused?.number === turn.number ? refused.why : "");
  const copy = h("button", { class: "quiet", type: "button" }, icon("copy"), "Copy");
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(turn.words);
      copy.lastChild.textContent = "Copied";
    } catch {
      copy.lastChild.textContent = "Select the text to copy it";      // phones refuse without https
    }
    setTimeout(() => { copy.lastChild.textContent = "Copy"; }, 2000);
  };
  // After a pulled plug, "the same words" is a claim. This button is the proof, so it stands out.
  const prove = turn.marks.length > 0 && turn.same === null && !picture.check && toCheck !== turn.number;
  const check = h("button", { class: prove ? "button second" : "quiet", type: "button", title: "Writes the same answer again and compares every word" },
    icon("again"), "Check the words");
  check.onclick = () => {
    refused = null;
    if (picture.free || isBusy()) return attempt(notice, () => call("POST", `/check/${turn.number}`));
    toCheck = turn.number;      // a new spare is starting, which takes some seconds
    drawTools(turn, place, live);
  };
  const finish = h("button", { class: "button second", type: "button" }, "Finish this answer");
  finish.onclick = () => attempt(notice, () => call("POST", `/finish/${turn.number}`));
  place.replaceChildren(
    ...(turn.words ? [copy] : []),
    ...(turn.done ? [] : [finish]),
    ...(turn.done && turn.tokens ? [check] : []),
    ...(turn.done && turn.tokens && prove ? [h("span", { class: "why" }, "Writes the answer once more and compares every word.")] : []),
    ...[verdict(turn)].filter(Boolean), notice);
}

function verdict(turn) {
  const say = (kind, text, sign) => h("span", { class: `verdict ${kind}` }, sign && icon(sign), text);
  if (picture.check?.turn === turn.number) {
    return say("", `Writing it again, ${picture.check.tokens} of ${picture.check.of} tokens`);
  }
  if (toCheck === turn.number) return say("", "The check begins when the new spare is ready");
  if (turn.failed) return say("bad", `Broken off: ${picture.problem}`, "different");
  if (turn.same === true) {
    if (!turn.marks.length) return say("good", "Word for word the same", "same");
    return say("good", turn.clean ? "Word for word the same without a pulled plug"
      : "Word for word the same, but both answers were interrupted", "same");
  }
  if (turn.same === false) return say("bad", "The words differ, and that is a bug", "different");
  if (turn.stopped) return say("", "You stopped it here");
  if (!turn.done) return say("", "This answer was cut off");
  if (turn.tokens >= picture.longest) return say("", `Cut off at ${picture.longest} tokens, the limit`);
  return null;
}

// ---- When news comes in

onChange((events) => {
  if (!page) return;
  drawButton();
  if (toCheck && (picture.free || isBusy())) {
    const number = toCheck;
    toCheck = null;
    if (picture.free) call("POST", `/check/${number}`).catch((problem) => sayRefused(number, problem.message));
  }
  if (!chat) return;
  if (!thread?.isConnected || !turns.length) return;    // still loading
  if (events.some((event) => event.type === "deleted" && event.turns.includes(turns[0].number))) return drawMissing();
  addNewTurns();
  const atTheEnd = page.scrollHeight - page.scrollTop - page.clientHeight < 120;
  const touched = new Set([...picture.current, ...events.map((event) => event.turn), ...events.flatMap((event) => event.turns ?? [])]);
  for (const turn of turns) {
    if (!shown.has(turn.number) || events.some((event) => event.type === "asked")) drawTurn(turn);
    else if (touched.has(turn.number)) drawAnswer(newest(turn));
  }
  if (atTheEnd || events.some((event) => event.type === "asked")) page.scrollTop = page.scrollHeight;
});

function sayRefused(number, why) {
  const turn = turns.find((each) => each.number === number);
  if (!turn || !thread?.isConnected) return;      // another chat is open by now
  refused = { number, why };
  drawAnswer(newest(turn));
}

function addNewTurns() {
  for (const number of picture.current) {
    const turn = picture.turns.get(number);
    if (turn.chat === chat && !turns.some((each) => each.number === number)) turns.push(turn);
  }
}

// ---- The box to type in

const WAIT = "Stop this answer first, or wait until it is finished.";
let box, button, notice;
let typed = 0;          // grows with every change of the text in the box

function drawComposer() {
  const place = document.getElementById("composer-place");
  const draft = box?.value ?? "";
  box = h("textarea", { rows: "1", maxlength: "8000", "aria-label": "Your question",
    placeholder: chat ? "Ask something else" : "Ask anything", enterkeyhint: "send" });
  button = h("button", { class: "button", type: "submit" });
  notice = h("p", { class: "notice", role: "status" });
  const form = h("form", { class: "composer" }, box, button);
  box.value = draft;
  box.oninput = () => { typed += 1; grow(); };
  box.onkeydown = (event) => {
    // isComposing: Enter also ends a word in Hindi or Japanese keyboards.
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    if (canStop()) notice.textContent = WAIT;
    else form.requestSubmit();
  };
  form.onsubmit = (event) => {
    event.preventDefault();
    if (canStop()) attempt(notice, () => call("POST", "/stop"));
    else send(box.value, typed);
  };
  place.replaceChildren(notice, drawing(`<svg class="to-composer" aria-hidden="true">
    <line class="cable" x1="0" y1="6" x2="100%" y2="6"/><line class="flow" x1="100%" y1="6" x2="0" y2="6"/></svg>`), form);
  drawButton();
  grow();
  if (matchMedia("(pointer: fine)").matches) box.focus({ preventScroll: true });
}

function grow() {
  box.style.height = "auto";
  box.style.height = `${Math.min(box.scrollHeight, 208)}px`;
}

const canStop = () => isBusy();

function drawButton() {
  button.textContent = canStop() ? "Stop" : "Send";
  button.setAttribute("aria-disabled", String(!canStop() && !picture.free));
  if (!canStop() && notice.textContent === WAIT) notice.textContent = "";
}

/** `version` says which text in the box this is. A suggested question does not come from the box. */
async function send(question, version = null) {
  mine.asked = true;            // main.js goes to the new chat when it has a number
  const well = await attempt(notice, () => call("POST", "/ask", { question, chat }));
  if (!well) mine.asked = false;
  if (!well || version !== typed) return;       // never throw away words that were not sent
  box.value = "";
  grow();
}
