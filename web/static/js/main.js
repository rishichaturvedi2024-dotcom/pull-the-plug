// Shows the page that the address asks for, like #/chat/7 or #/use/summarise.
// The menu and the wall stay, so an answer goes on while you look at something else.

import { call, h, icon } from "./tools.js";
import { connect, currentTurns, isBusy, mine, onChange, picture } from "./live.js";
import { startWall } from "./wall.js";
import { leaveChat, showChat } from "./chat.js";
import { showUse, showUses } from "./use.js";
import { showHow } from "./how.js";
import { showPulls } from "./pulls.js";
import { showRecorder } from "./recorder.js";
import { showResults } from "./results.js";
import { showHistory } from "./history.js";

const byId = (id) => document.getElementById(id);
const PAGES = [["chat", "Chat"], ["use", "Use cases"], ["how", "How it works"], ["results", "Graphs"], ["history", "History"]];
const HIDDEN = [["recorder", "This answer", "results"], ["pulls", "Your plugs", "results"]];     // tabs of "Graphs"

const where = () => {
  const [name = "chat", detail] = location.hash.replace(/^#\/?/, "").split("/");
  return { name: [...PAGES, ...HIDDEN].some(([page]) => page === name) ? name : "chat", detail };
};

let openChat = null;    // the chat that was open last, so that "Chat" leads back to it

function show() {
  const { name, detail } = where();
  if (name === "chat") openChat = Number(detail) || null;
  const old = byId("page");
  const page = h("main", { class: "page", id: "page", tabindex: "-1" });       // a new one, so that nothing old is left in it
  old.replaceWith(page);
  leaveChat();
  if (name !== "chat") {
    byId("composer-place").replaceChildren();
    document.title = `${[...PAGES, ...HIDDEN].find(([each]) => each === name)[1]} | Pull the Plug`;
  }
  if (name === "chat") showChat(page, Number(detail) || null);
  if (name === "use") (detail ? showUse : showUses)(page, detail);
  if (name === "how") showHow(page);
  if (name === "recorder") showRecorder(page);
  if (name === "pulls") showPulls(page);
  if (name === "results") showResults(page);
  if (name === "history") showHistory(page);
  document.querySelector(".app").classList.toggle("in-chat", name === "chat");
  drawMenu();
  if (started && name !== "chat") page.focus({ preventScroll: true });
}

function drawMenu() {
  const { name: page, detail } = where();
  const name = HIDDEN.find(([each]) => each === page)?.[2] ?? page;
  byId("menu").replaceChildren(...PAGES.map(([page, title]) =>
    h("a", { href: page === "chat" && name !== "chat" && openChat ? `#/chat/${openChat}` : `#/${page}`, "aria-label": title, "aria-current": page === name && "page" }, icon(page), h("span", {}, title))));
  for (const link of byId("recent").querySelectorAll("a")) {
    link.toggleAttribute("aria-current", name === "chat" && link.hash === `#/chat/${detail}`);
  }
}

async function drawRecent() {
  const chats = await call("GET", "/chats").catch(() => []);
  if (!chats.some((chat) => chat.number === openChat)) openChat = null;         // it was deleted
  byId("recent").replaceChildren(...chats.slice(0, 12).map((chat) =>
    h("li", {}, h("a", { href: `#/chat/${chat.number}`, title: chat.title.slice(0, 200) }, chat.title.slice(0, 60)))));
  drawMenu();
}

let started = false;

onChange((events) => {
  document.querySelector(".app").classList.toggle("busy", isBusy() || ["broken", "failed"].includes(picture.phase));
  const asked = events.find((event) => event.type === "asked");
  if (!started) {
    started = true;
    drawRecent();
    // Somebody opened the app while an answer was being written: show that.
    const [turn] = currentTurns();
    if (!location.hash && turn && !turn.done) location.hash = `#/chat/${turn.chat}`;
  }
  // A new chat got its number. Whoever started it here goes there.
  const { name, detail } = where();
  if (asked && mine.asked && asked.turns.length === 1 && (name === "chat" ? !detail : name === "use")) {
    location.hash = `#/chat/${picture.turns.get(asked.turns[0]).chat}`;
  }
  if (asked) mine.asked = false;
  if (asked || events.some((event) => ["free", "deleted"].includes(event.type))) drawRecent();
  byId("model").textContent = picture.model ? `${picture.model}, running on this computer only` : "";
});
addEventListener("chats-changed", drawRecent);
addEventListener("hashchange", show);
addEventListener("back-again", () => {
  drawRecent();
  if (["chat", "history"].includes(where().name)) show();
});
// The address says which page is open, so this link must not change it.
document.querySelector(".skip").onclick = (event) => {
  event.preventDefault();
  byId("page").focus();
};
byId("new-chat").onclick = () => { if (["", "#/chat"].includes(location.hash)) show(); };

startWall();
show();
connect();
