// "This answer": the newest answer in graphs, while it is being written. The time for each word,
// the way of every word through the workers (the flight recorder), and how far the spares are.
//
// Each worker has a row, and time runs from left to right. A block is one visit: the time
// between sending something to a worker and getting its answer. The places come from two
// numbers in the style of a block, --at and --long, both in seconds. The style sheet multiplies
// them by --scale, so a closer look only changes that one number and draws nothing again.

import { h, many, workerName } from "./tools.js";
import { evenly, graphTabs, inMs, middle, plot, renew, roundTicks } from "./charts.js";
import { onChange, picture } from "./live.js";

const LOOKS = [["all", "Whole answer"], ["near", "Seconds"], ["close", "Single words"]];
const WIDTH = { near: 320, close: 1600 };       // how many pixels a second gets
const PAUSE = [["t1", "To notice", "notice"], ["t2", "To get the spare ready", "find"], ["t3", "To read what it missed", "replay"]];

let parts = null;       // the elements of the open page
let drawn = null;       // the flight on the screen, and how much of it
let look = "near", chosen = null;

export function showRecorder(page) {
  const choices = h("div", { class: "looks", role: "radiogroup", "aria-label": "How close to look" }, LOOKS.map(([value, name]) =>
    h("label", {}, h("input", { type: "radio", name: "look", value, checked: value === look, onchange: () => { look = value; setScale(); showChosen(); } }), h("span", {}, name))));
  parts = {
    empty: h("p", {}, "There is no answer to look at yet. ", h("a", { href: "#/chat" }, "Ask something"), ", and come back here while it is being written."),
    names: h("div", { class: "names", "aria-hidden": "true" }), rows: h("div", { class: "rows" }),
    word: h("div", { class: "one-word", "aria-live": "polite" }), sums: h("div", { class: "sums" }),
    speed: h("div"), behind: h("div"), which: [h("p", {}), h("p", {})], behindSection: h("section", { class: "section" }),
  };
  parts.scroller = h("div", { class: "scroller", tabindex: "0", role: "group", "aria-label": "The flight. Use the arrow keys to go from word to word." }, parts.rows);
  parts.behindSection.append(h("h2", {}, "How far behind the spare is"), h("p", {}, "A spare waits until there are enough new tokens, and then reads them in one go. So the line climbs and falls. " +
    "If a plug is pulled, only this much has to be read. The line has a gap while there is no spare."), parts.which[1], parts.behind);
  parts.full = h("div", {},
    h("section", { class: "section" }, h("h2", {}, "The time for each word"), parts.which[0], parts.speed),
    h("section", { class: "section" }, h("h2", {}, "Flight recorder"), h("p", {}, "Every word on its way through the workers. Time runs from left to right. Choose a block to see its word."), choices,
    h("div", { class: "flight" }, parts.names, parts.scroller),
    h("ul", { class: "legend" }, [["work", "computing"], ["way", "on the way"], ["spare", "a spare reading"], ["t1", "noticing a pulled plug"], ["t2", "getting the spare"]].map(([kind, name]) => h("li", {}, h("i", { class: kind }), name))),
    h("div", { class: "pick" }, parts.word, h("div", { class: "moves" },
      h("button", { class: "button second", type: "button", onclick: () => choose(chosen - 1) }, "Word before"),
      h("button", { class: "button second", type: "button", onclick: () => choose(chosen + 1) }, "Next word")))),
    parts.behindSection,
    h("section", { class: "section" }, h("h2", {}, "Where the time goes"), parts.sums));
  parts.scroller.onkeydown = (event) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (step) { event.preventDefault(); choose(chosen + step); }
  };
  page.append(h("div", { class: "inner recorder" }, graphTabs("recorder"), h("h1", {}, "This answer, word by word"),
    h("p", { class: "lead" }, "These graphs grow while the answer is being written. Pull a plug and watch what happens."),
    parts.empty, parts.full));
  drawn = null;
  draw();
}

onChange(() => { if (parts?.rows.isConnected) draw(); });

function draw() {
  const flight = picture.flight;
  parts.empty.hidden = flight.words.length > 0;
  parts.full.hidden = !flight.words.length;
  if (!flight.words.length) {           // nothing yet, or somebody deleted it. Then no word may stay
    for (const place of [parts.rows, parts.word, parts.speed, parts.behind]) place.replaceChildren();
    drawn = null;
    return;
  }
  const fresh = drawn?.flight !== flight;
  if (fresh) {
    drawn = { flight, rows: new Map(), words: 0, reads: 0, pauses: 0, seconds: 0, start: flight.words[0].hops[0].began };
    chosen = null;
    parts.rows.replaceChildren(h("div", { class: "axis" }));
    parts.speed.replaceChildren();          // nobody reads a value of the answer before
    parts.names.replaceChildren(h("div", { class: "axis" }));
    for (const word of flight.words) word.blocks = [];          // those of an earlier drawing
    sayWhich(flight);
    for (const hop of flight.words[0].hops) row(hop.stage);
  }
  for (const word of flight.words.slice(drawn.words)) word.hops.forEach((hop) => visit(word, hop));
  for (const pause of flight.pauses.slice(drawn.pauses)) lost(pause);
  for (const read of flight.reads.slice(drawn.reads)) {
    if (read.began < drawn.start) continue;     // still busy with the answer before this one
    block(row(read.stage, true), "spare", read.began, read.ms / 1000, `The spare reads ${many(read.tokens, "token")}`);
  }
  Object.assign(drawn, { words: flight.words.length, pauses: flight.pauses.length, reads: flight.reads.length });
  drawAxis();
  setScale();
  drawSums();
  drawSlowly();
  drawMoves();
  if (fresh) choose(flight.pauses.length ? flight.words.findIndex((word) => word.hops.some((hop) => hop.work === null)) : 0);
}

/** Two graphs have room for one answer only. */
function sayWhich({ turns, words }) {
  const number = (names, which) => names[which] ?? which + 1;
  for (const place of parts.which) {
    place.hidden = turns.length === 1;
    place.textContent = `${number(["One", "Two", "Three"], turns.length - 1)} questions were asked together. ` +
      `This is the ${number(["first", "second", "third"], words[0].talk)} answer.`;
  }
}

/** The row of a worker, or of the spare that reads along with it. Spares come below all workers. */
function row(stage, spare = false) {
  const key = (spare ? 100 : 0) + stage;
  if (!drawn.rows.has(key)) {
    const before = [...drawn.rows.keys()].filter((each) => each < key).length + 1;      // the axis is the first one
    const line = h("div", { class: "row" });
    parts.rows.insertBefore(line, parts.rows.children[before] ?? null);
    parts.names.insertBefore(h("div", { class: "row" }, spare ? `Spare of ${stage + 1}` : workerName(stage)), parts.names.children[before] ?? null);
    drawn.rows.set(key, line);
  }
  return drawn.rows.get(key);
}

function block(line, kind, began, long, title, more = {}) {
  const at = began - drawn.start;
  drawn.seconds = Math.max(drawn.seconds, at + long);
  const made = h("i", { class: `block ${kind}`, style: `--at:${at.toFixed(4)};--long:${long.toFixed(4)}`, title, ...more });
  line.append(made);
  return made;
}

function visit(word, hop) {
  if (hop.work === null) return;        // this worker died. lost() draws what happened then
  const made = block(row(hop.stage), `way talk${word.talk % 3}`, hop.began, hop.ms / 1000, `${shown(word)} at ${workerName(hop.stage).toLowerCase()}`,
    { onclick: () => choose(picture.flight.words.indexOf(word), false) });
  made.append(h("b", { style: `width:${Math.min(100, 100 * hop.work / hop.ms)}%` }));
  (word.blocks ??= []).push(made);
}

function lost(pause) {
  let began = pause.time - pause.seconds.total;
  for (const [kind, name, key] of PAUSE) {
    block(row(pause.stage), kind, began, pause.seconds[key], `${name}: ${inMs(1000 * pause.seconds[key])}`);
    began += pause.seconds[key];
  }
}

function drawAxis() {
  const axis = parts.rows.firstElementChild;
  for (let second = axis.children.length; second <= drawn.seconds; second++) axis.append(h("span", { style: `--at:${second}` }, `${second} s`));
  axis.dataset.every = drawn.seconds > 30 ? 10 : drawn.seconds > 10 ? 5 : 1;     // when everything has to fit
}

function setScale() {
  const room = parts.scroller.clientWidth - 24;
  parts.rows.dataset.look = look;
  parts.rows.style.setProperty("--scale", `${WIDTH[look] ?? room / drawn.seconds}px`);
  parts.rows.style.setProperty("--seconds", drawn.seconds);
}

// ---- The two graphs that are drawn again from the beginning each time. Twice a second is enough,
// because the processor is busy with the model.

let waiting = 0;
function drawSlowly() {
  if (drawn.words === 1 || picture.phase === "finished") return drawGraphs();
  waiting ||= setTimeout(drawGraphs, 500);
}

function drawGraphs() {
  clearTimeout(waiting);
  waiting = 0;
  if (!parts.rows.isConnected) return;
  const words = picture.flight.words.filter((word, _, all) => word.talk === all[0].talk);
  if (!words.length) return;
  renew(parts.speed, speedGraph(words));
  const stages = [...new Set(picture.flight.reads.map((read) => read.stage))].sort();
  parts.behindSection.hidden = !stages.length;
  if (drawn.stages !== String(stages)) {
    drawn.stages = String(stages);
    parts.behind.replaceChildren(...stages.flatMap((stage) => [h("h3", {}, `Spare of ${workerName(stage).toLowerCase()}`), h("div")]));
  }
  stages.forEach((stage, i) => renew(parts.behind.querySelectorAll(":scope > div")[i], behindGraph(words, stage)));
}

const died = (word) => word.hops.find((hop) => hop.work === null);
const wordAxis = (words) => ({ place: evenly(words[0].n - 0.5, Math.max(words[0].n + 19, words.at(-1).n) + 0.5),
  ticks: roundTicks(Math.max(20, words.at(-1).n)).filter((each) => each > words[0].n).map((each, i) => [each, i ? each : `word ${each}`]) });

/** One bar for each word. A bar that would be far too high is cut, and says how high it is. */
function speedGraph(words) {
  const top = 2.2 * middle(words.map((word) => word.ms));
  return plot({
    label: "How long each word took", height: 220, left: 62, across: wordAxis(words), up: { place: evenly(0, top), ticks: roundTicks(top).map((each) => [each, `${each} ms`]) },
    draw: (x, y) => {
      const thick = Math.max(1, Math.min(14, 0.64 * (x(2) - x(1))));
      let free = 0;             // a label needs room. The line below the graph tells the others
      return words.map((word) => {
        const high = word.ms > top, kind = died(word) ? "pulled" : word === words[0] ? "first" : "";
        const bar = `<path class="word-bar ${kind}" style="stroke-width:${kind === "pulled" ? Math.max(4, thick) : thick}" d="M${x(word.n)} ${y(0)}V${y(high ? top : word.ms)}"/>`;
        if (kind !== "pulled" || x(word.n) < free) return bar;
        free = x(word.n) + 66;
        return `${bar}<text class="bar-name" x="${x(word.n) + 6}" y="${y(top) + 11}">+${inMs(died(word).ms)}</text>`;
      }).join("");
    },
    points: words.map((word) => ({ x: word.n, text: `Word ${word.n}, ${shown(word)}: ${inMs(word.ms)}${died(word) ? `. ${workerName(died(word).stage)} was unplugged here` : word === words[0] ? ". The first one takes longer, because the question is read" : ""}` })),
    hint: `Point at a bar or tap it to see its word.${words.some(died) ? " The darkest bars are pulled plugs, with the pause above them." : ""}`,
  });
}

/** Tokens that the worker has read, and its spare has not. */
function behindGraph(words, stage) {
  const { talk } = words[0], asked = picture.flight.asked[talk];
  const reads = picture.flight.reads.filter((read) => read.stage === stage && read.talk === talk);
  const points = [];
  for (const word of words) {
    const end = word.hops.at(-1).began + word.hops.at(-1).ms / 1000;
    // Once a spare has taken a dead worker's place, there is none until the next one begins to read.
    const gone = picture.flight.pauses.findLast((pause) => pause.spareOf === stage && pause.time <= end);
    const known = reads.findLast((read) => read.began + read.ms / 1000 <= end && (!gone || read.began > gone.time));
    if (known) points.push({ x: word.n, behind: Math.max(0, asked + word.n - 1 - known.until) });
  }
  const most = Math.max(20, ...points.map((point) => point.behind));
  return plot({
    label: `How many tokens the spare of ${workerName(stage)} is behind`, height: 150, left: 62, across: wordAxis(words), up: { place: evenly(0, most), ticks: roundTicks(most).filter((each) => each % 1 === 0).map((each) => [each, each]) },
    draw: (x, y) => `<path class="behind" d="${points.map((point, i) => `${i && points[i - 1].x === point.x - 1 ? "L" : "M"}${x(point.x)} ${y(point.behind)}`).join("")}"/>`,
    points: points.map((point) => ({ x: point.x, text: `At word ${point.x}: ${many(point.behind, "token")} behind` })),
    hint: "Point at the line or tap it to see how many tokens.",
  });
}

// ---- One word

const shown = (word) => (word.text?.trim() ? `“${word.text.trim()}”` : "A token without letters");

function choose(number, scroll = true) {
  const words = picture.flight.words;
  for (const each of words[chosen]?.blocks ?? []) each.classList.remove("chosen");
  chosen = Math.max(0, Math.min(words.length - 1, number));
  const word = words[chosen], { hops } = word;
  for (const each of word.blocks ?? []) each.classList.add("chosen");
  const lost = died(word);
  parts.word.replaceChildren(h("h3", {}, shown(word)), h("p", {},
    `Word ${word.n}${picture.flight.turns.length > 1 ? ` of answer ${word.talk + 1}` : ""}. `,
    hops.map((hop) => `${workerName(hop.stage)}: ${hop.work === null ? "unplugged here" : inMs(hop.ms)}`).join(", "),
    lost ? `. Getting over it took ${(lost.ms / 1000).toFixed(2)} s.` : "."));
  drawMoves();
  if (scroll) showChosen();
}

function drawMoves() {          // also when new words come in
  const [back, next] = parts.full.querySelectorAll(".pick .button");
  back.setAttribute("aria-disabled", String(chosen === 0));
  next.setAttribute("aria-disabled", String(chosen === picture.flight.words.length - 1));
}

function showChosen() {
  const word = picture.flight.words[chosen];
  if (!word) return;
  const scale = parseFloat(parts.rows.style.getPropertyValue("--scale"));
  parts.scroller.scrollLeft = (word.hops[0].began - drawn.start) * scale - parts.scroller.clientWidth / 3;
}

// ---- All words together

function drawSums() {
  // The first word reads the whole question, and a word with a death in it waits. Neither is usual.
  const usual = picture.flight.words.filter((word) => word.n > 1 && word.hops.every((hop) => hop.work !== null));
  if (!usual.length) return parts.sums.replaceChildren(h("p", {}, "This needs a few words more."));
  const average = (value) => usual.reduce((sum, word) => sum + value(word), 0) / usual.length;
  const work = average((word) => word.hops.reduce((sum, hop) => sum + hop.work, 0));
  const visits = average((word) => word.hops.reduce((sum, hop) => sum + hop.ms, 0));
  const sums = [["work", "Workers computing", work], ["way", "On the way", visits - work]];
  // With several answers at once, a word also waits in line. That is not the coordinator's work.
  const rest = average((word) => word.ms) - visits;
  sums.push(["rest", picture.flight.turns.length > 1 ? "Waiting in line" : "Coordinator: picking and saving", Math.max(0, rest)]);
  parts.sums.replaceChildren(h("p", {}, `The average of ${many(usual.length, "ordinary word")}.`),
    h("div", { class: "timeline" }, h("div", { class: "bar", "aria-hidden": "true" }, sums.map(([kind, , ms]) => h("i", { class: kind, style: `flex: ${ms} 0 0` }))),
      h("dl", {}, sums.map(([kind, name, ms]) => h("div", {}, h("dt", {}, h("i", { class: kind }), name), h("dd", {}, inMs(ms)))))));
}
