// All chats, from the diary on this computer.

import { attempt, call, h, icon, many, skeleton } from "./tools.js";

let longest = 1;        // the tokens of the longest chat

/** The answers of a chat as one line, as long as they are, with a mark at each pulled plug. */
const strip = ({ tokens, marks }) => h("i", { class: "strip", "aria-hidden": "true", style: `width: ${100 * tokens / longest}%` },
  marks.map((at) => h("i", { style: `left: ${100 * Math.min(1, at / (tokens || 1))}%` })));

export async function showHistory(page) {
  const notice = h("p", { class: "notice", role: "alert", style: "margin-top: 12px" });
  const list = h("div", {}, skeleton());
  const search = h("input", { type: "search", placeholder: "Find a chat", "aria-label": "Find a chat", hidden: true });
  page.append(h("div", { class: "inner" }, h("h1", {}, "History"),
    h("p", { class: "lead" }, "Every chat is saved in one file on this computer, word by word. The lines show how long the answers are, and the orange marks are interruptions that they survived. Even if the whole program is killed, the answer goes on when it starts again."),
    h("div", { class: "field search" }, search), notice, list));
  let chats = [];
  const load = () => attempt(notice, async () => { chats = await call("GET", "/chats"); longest = Math.max(1, ...chats.map((chat) => chat.tokens)); });
  const draw = () => {
    const wanted = search.value.trim().toLowerCase();
    const found = chats.filter((chat) => chat.title.toLowerCase().includes(wanted));
    search.hidden = !chats.length;
    if (!chats.length) return list.replaceChildren(h("div", { class: "empty" }, h("h2", {}, "No chats yet"),
      h("p", {}, "Ask the model something, and it will be here, with a mark at every place where you pulled a plug."), h("a", { class: "button", href: "#/chat" }, "Start a chat")));
    if (!found.length) return list.replaceChildren(h("p", { class: "lead" }, `No chat has “${search.value.trim()}” in its name. Try another word from its first question.`));
    const days = Map.groupBy ? Map.groupBy(found, (chat) => day(chat.started)) : group(found);
    list.replaceChildren(...[...days].map(([name, some]) => h("section", { class: "day" }, h("h2", {}, name),
      h("ul", { class: "chats" }, some.map((chat) => row(chat, notice, async () => {
        await load();
        draw();
        dispatchEvent(new Event("chats-changed"));
      }))))));
  };
  search.oninput = draw;
  if (await load()) draw();
  else list.replaceChildren();
}

function row(chat, notice, changed) {
  const time = new Date(chat.started * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const item = h("li");
  const usual = () => item.replaceChildren(h("a", { href: `#/chat/${chat.number}` }, h("b", {}, chat.title),
    h("span", {}, `${time}, ${many(chat.turns, "question")}${chat.pulls ? `, ${many(chat.pulls, "interruption")} survived` : ""}`), strip(chat)),
    h("button", { class: "quiet", type: "button", "aria-label": `Delete ${chat.title.slice(0, 60)}`, onclick: ask }, icon("bin")));
  // Deleting cannot be undone, so it takes a second press. In the same place, without a window on top.
  function ask() {
    const no = h("button", { class: "button second", type: "button", onclick: () => { usual(); item.querySelector("button").focus(); } }, "Keep it");
    item.replaceChildren(h("div", { class: "name" }, h("b", {}, chat.title), h("span", {}, "This cannot be undone.")),
      // "Keep it" comes last, because it stands where the bin was. So a double click deletes nothing.
      h("div", { class: "sure" }, h("button", { class: "button danger", type: "button",
        onclick: () => attempt(notice, () => call("DELETE", `/chats/${chat.number}`)).then((well) => (well ? changed() : usual())) }, "Delete"), no));
    no.focus();
  }
  usual();
  return item;
}

function day(time) {
  const then = new Date(time * 1000), today = new Date();
  const days = Math.round((new Date(today.toDateString()) - new Date(then.toDateString())) / 86_400_000);
  if (days === 0) return "Today";
  if (days === 1) return "Yesterday";
  return then.toLocaleDateString([], { day: "numeric", month: "long", year: "numeric" });
}

function group(chats) {         // for browsers that are a few years old
  const days = new Map();
  for (const chat of chats) days.set(day(chat.started), [...(days.get(day(chat.started)) ?? []), chat]);
  return days;
}
