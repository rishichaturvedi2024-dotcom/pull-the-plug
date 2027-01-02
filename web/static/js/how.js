// How it works: a small film to click through, your own last pull in numbers, and the
// five ways to bring back what a dead worker knew.

import { attempt, call, drawing, h, workerName } from "./tools.js";
import { onChange, picture } from "./live.js";
import { explainPause } from "./text.js";

// What each step of the film shows. `on` lists the parts that are not faded. A phone shows only
// a part of the picture, and `from` is where that part begins.
const STEPS = [
  { title: "One model, cut into three", on: "w1 w2 w3",
    text: "A language model is a stack of layers. This one has 24. Each worker program loads eight of them from the disk, so no program needs room for the whole model." },
  { title: "Every word makes a round trip", on: "w1 w2 w3 wires packet c",
    text: "The coordinator turns your question into numbers and sends them through worker 1, 2 and 3. What comes out at the end is the next word. Then the round starts again with that word." },
  { title: "The workers remember, the coordinator keeps a log", on: "w1 w2 w3 wires c memory notes2 log",
    text: "A worker keeps notes about every word it has read. They are big, and they die with the program. So the coordinator writes down everything that it sends. That log is small, and the notes can be made again from it." },
  { title: "The spare reads along", on: "w1 w2 w3 wires c memory notes2 log spare read", from: 720,
    text: "A fourth program has the same layers as worker 2. It reads worker 2's part of the log in small batches, in the background. So it knows nearly everything that worker 2 knows." },
  { title: "Somebody pulls the plug", on: "w1 w3 c memory log spare read dead", from: 196,
    text: "Worker 2 is gone in the middle of a sentence. Its connection breaks, and the coordinator notices that at once. If a worker only freezes, it takes one second without an answer to a \"Are you there?\"." },
  { title: "The spare takes over", on: "w1 w3 wires2 c memory log spare read packet2", from: 196,
    text: "It reads the last few words that it has missed, and takes the empty place. The next word comes out as if nothing had happened. It is the same word, because the notes are the same." },
];

const METHODS = [
  ["follow", "Follow", "The spare reads along in small batches. Short pause, little traffic. My own method."],
  ["auto", "Auto", "Like Follow, but it only starts when a pause would get longer than half a second."],
  ["replay", "Replay", "The replacement reads everything that the dead worker had read. Nothing to do until then."],
  ["spare", "Warm spare", "The worker sends the spare a copy of its notes after every word. Shortest pause, most traffic."],
  ["restart", "Restart", "Everybody forgets everything and reads it all again. The simple way."],
];

let step = 0, film, last, radios = [];

export function showHow(page) {
  film = h("div", { class: "film" });
  last = h("div");
  const notice = h("p", { class: "notice", role: "alert", style: "margin-top: 12px" });
  const methods = h("div", { class: "methods", role: "radiogroup", "aria-label": "Method" }, METHODS.map(([value, name, text]) => h("label", {},
    h("input", { type: "radio", name: "method", value, onchange: () => attempt(notice, () => call("POST", "/method", { method: value })).then(drawMethods) }),
    h("b", {}, name), h("em", { "data-method": value }), h("span", {}, text), h("i", { class: "how-long", "aria-hidden": "true" }))));
  radios = [...methods.querySelectorAll("input")];
  page.append(h("div", { class: "inner" },
    h("h1", {}, "How it survives a pulled plug"),
    h("p", { class: "lead" }, "Six steps. Click through them, or use the arrow keys."), film,
    h("section", { class: "section" }, h("h2", {}, "Your last pull"), last,
      h("p", {}, h("a", { class: "alone", href: "#/recorder" }, "See the whole answer in graphs"))),
    h("section", { class: "section" }, h("h2", {}, "Choose the method"),
      h("p", {}, "All of them end with the same words. They differ in how long you wait, and in what being prepared costs. " +
        "The times are measured pauses, 300 tokens into an answer."), methods, notice)));
  page.onkeydown = (event) => {
    if (event.target.type === "radio") return;          // there, the arrows choose a method
    if (event.key === "ArrowRight") go(step + 1);
    if (event.key === "ArrowLeft") go(step - 1);
  };
  drawFilm();
  drawLast();
  drawMethods();
  call("GET", "/results").then(({ small }) => {
    const longest = Math.max(...small.pauses.map((each) => each.seconds.at(-1)));
    for (const { method, seconds } of small.pauses) {
      const place = methods.querySelector(`[data-method=${method}]`);
      if (!place) continue;
      place.textContent = `${seconds.at(-1).toFixed(2)} s`;
      place.parentElement.querySelector(".how-long").style.width = `${100 * seconds.at(-1) / longest}%`;
    }
  }).catch(() => {});           // the page is still useful without the times
}

function go(to) {
  step = Math.max(0, Math.min(STEPS.length - 1, to));
  drawFilm();
}

function drawFilm() {
  const { title, text, on, from = 0 } = STEPS[step];
  if (!film.firstChild) {
    const back = h("button", { class: "button second", type: "button", onclick: () => go(step - 1) }, "Back");
    const next = h("button", { class: "button", type: "button", onclick: () => go(step === STEPS.length - 1 ? 0 : step + 1) });
    film.append(scene(), h("div", { class: "caption" },
      h("div", { "aria-live": "polite" }, h("h3"), h("p")),
      h("div", { class: "moves" }, h("span", { class: "step-count" }), back, next)));
  }
  film.querySelector("h3").textContent = title;
  film.querySelector(".caption p").textContent = text;
  film.querySelector(".step-count").textContent = `${step + 1} of ${STEPS.length}`;
  const [back, next] = film.querySelectorAll(".button");
  back.setAttribute("aria-disabled", String(step === 0));
  next.textContent = step === STEPS.length - 1 ? "Start again" : "Next";
  film.scrollLeft = from / 720 * film.querySelector(".scene").clientWidth;
  const wanted = new Set(on.split(" "));
  for (const part of film.querySelectorAll("[data-part]")) {
    part.classList.toggle("later", ["w1", "w2", "w3", "c", "log", "spare"].includes(part.dataset.part));     // a faint outline is enough to see that more comes
    part.classList.toggle("hidden", !part.dataset.part.split(" ").some((name) => wanted.has(name)));
  }
}

// The picture of the film. Every part has a name, and a step lists the ones it needs.
function scene() {
  // Somebody who asked for less motion gets the same dot, standing still on the wire.
  const packet = (part, [x, y], path) => (matchMedia("(prefers-reduced-motion: reduce)").matches
    ? `<circle class="packet" data-part="${part}" r="8" cx="${x}" cy="${y}"/>`
    : `<circle class="packet" data-part="${part}" r="8"><animateMotion dur="3.2s" repeatCount="indefinite" path="${path}"/></circle>`);
  const worker = (x, n, first) => `
    <g data-part="w${n}"><rect class="box" x="${x}" y="40" width="132" height="120" rx="9"/>
      <text x="${x + 14}" y="66">Worker ${n}</text>
      ${[0, 1, 2, 3].map((i) => `<rect class="block" x="${x + 14}" y="${78 + i * 13}" width="62" height="9" rx="2"/>`).join("")}
      <text class="small" x="${x + 14}" y="149">layers ${first}–${first + 7}</text></g>
    <g data-part="${n === 2 ? "notes2" : "memory"}">${[0, 1, 2].map((i) => `<path class="wire" style="stroke-width:2" d="M${x + 90} ${84 + i * 14}h28"/>`).join("")}</g>`;
  return drawing(`<svg class="scene" viewBox="0 0 720 340" role="img" aria-label="Three workers in a row, the coordinator with its log below them, and a spare on the right">
    ${worker(30, 1, 1)}${worker(206, 2, 9)}${worker(382, 3, 17)}
    <g data-part="dead"><rect x="206" y="40" width="132" height="120" rx="9" fill="#eaf4ef" stroke="#142a21" stroke-width="2" stroke-dasharray="6 6"/>
      <text x="222" y="96">Worker 2</text><text class="small" x="222" y="116">unplugged</text></g>
    <g data-part="wires"><path class="wire" d="M164 100H204M340 100H380M516 100H540V200Q540 232 508 232H436M176 232H98Q80 232 80 214V164"/></g>
    <g data-part="c"><rect class="box" x="178" y="196" width="256" height="116" rx="9"/><text x="194" y="222">Coordinator</text>
      <text class="small" x="194" y="242">picks the next word</text></g>
    <g data-part="log"><rect class="block" x="194" y="256" width="224" height="42" rx="5"/>
      ${[0, 1, 2, 3, 4, 5, 6].map((i) => `<path d="M${226 + i * 27} 256v42" stroke="#142a21" stroke-width="1.5"/>`).join("")}
      <text class="small" x="330" y="248">the log</text></g>
    <g data-part="spare"><g class="spare"><rect class="box" x="574" y="40" width="126" height="120" rx="9"/><text x="588" y="66">Spare</text>
      ${[0, 1, 2, 3].map((i) => `<rect class="block" x="588" y="${78 + i * 13}" width="62" height="9" rx="2"/>`).join("")}
      <text class="small" x="588" y="149">layers 9–16</text>
      ${[0, 1].map((i) => `<path class="wire" style="stroke-width:2" d="M662 ${84 + i * 14}h26"/>`).join("")}</g></g>
    <g data-part="read"><path class="wire" stroke-dasharray="2 9" d="M418 284H612Q638 284 638 258V166"/><text class="small" x="470" y="304">reads the log</text></g>
    <g data-part="wires2"><path class="wire" d="M96 38V24Q96 12 110 12H622Q638 12 638 26V38M574 100H518M448 162V194M176 232H98Q80 232 80 214V164"/></g>
    ${packet("packet", [184, 100], "M164 100H540V200Q540 232 508 232H98Q80 232 80 214V164V100H164")}
    ${packet("packet2", [448, 178], "M80 232V100H96V12H638V100H448V232H80")}</svg>`);
}

function drawLast() {
  const pause = picture.pauses.at(-1);
  if (!pause) {
    return last.replaceChildren(h("p", {}, "Nobody has pulled a plug yet since this page was opened. ",
      h("a", { href: "#/chat" }, "Ask something"), ", pull one while the answer comes, and see here where the time went."));
  }
  const { notice, find, replay, total } = pause.seconds;
  const parts = [["t1", "To notice", notice], ["t2", "To get the spare ready", find], ["t3", "To read what it missed", replay]];
  last.replaceChildren(h("div", { class: "timeline" },
    h("p", {}, `${workerName(pause.stage)} was lost. The pause was `, h("strong", {}, `${total.toFixed(2)} s`), "."),
    // In milliseconds: parts that add up to less than 1 would leave the rest of the bar empty.
    h("div", { class: "bar", role: "img", "aria-label": explainPause(pause), style: "margin-top: 12px" }, parts.map(([kind, , time]) => h("i", { class: kind, style: `flex: ${time * 1000} 0 0` }))),
    h("dl", {}, parts.map(([kind, name, time]) => h("div", {}, h("dt", {}, h("i", { class: kind }), name), h("dd", {}, `${Math.round(time * 1000)} ms`))))));
}

function drawMethods() {
  for (const radio of radios) {
    radio.checked = radio.value === picture.method;
    // Not "disabled": it stays reachable, and the server's answer says why it can't be chosen now.
    radio.setAttribute("aria-disabled", String(!picture.free || (picture.several && !["follow", "auto", "replay"].includes(radio.value))));
  }
}

onChange(() => {
  if (!film?.isConnected) return;
  drawLast();
  drawMethods();
});
