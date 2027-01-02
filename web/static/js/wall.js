// The wall with the plugs. Each worker is a wall socket, and its cable runs into the long one
// on the left, which leads to the place where you type.

import { attempt, call, drawing, h, inWords, workerName } from "./tools.js";
import { currentTurns, isBusy, onChange, picture, unfinished, waited } from "./live.js";

const byId = (id) => document.getElementById(id);
const lessMotion = matchMedia("(prefers-reduced-motion: reduce)");

export function startWall() {
  onChange((events) => {
    drawNews();
    drawSockets();
    drawPulse();
    events.forEach(readOut);
  });
  addEventListener("hashchange", drawNews);
  setInterval(tick, 100);
}

export const METHOD_NAMES = { follow: "Follow", auto: "Auto", replay: "Replay", spare: "Warm spare", restart: "Restart" };

// ---- The news on top

const wasStopped = () => currentTurns().some((turn) => turn.stopped);
/** An empty chat invites you again. The pause of the last answer belongs to the chat before it. */
const isNewChat = () => picture.phase === "finished" && picture.free && ["", "#/", "#/chat"].includes(location.hash);

function drawNews() {
  byId("status").textContent = statusText();
  const last = picture.pauses.at(-1);
  const showPause = last && !isNewChat() && ["writing", "checking", "finished", "reading"].includes(picture.phase);
  byId("clock").textContent = showPause ? `${last.seconds.total.toFixed(2)} s` : "";
  byId("method-now").replaceChildren(
    ...(picture.sockets.length && picture.phase !== "loading"
      ? [`Method: ${METHOD_NAMES[picture.method]}. `, h("a", { href: "#/how" }, "Change it")] : []));
  if (picture.phase === "broken") {
    byId("wall-notice").textContent = `${picture.problem} Close the program in the terminal and start it again.`;
  }
  tick();
}

/** Ten times a second: move the clock that is running, if there is one. */
function tick() {
  if (document.body.classList.contains("page-is-lost")) return;
  if (picture.phase === "stopped") byId("clock").textContent = `${Math.max(0, waited()).toFixed(1)} s`;
  if (picture.phase === "loading") byId("status").textContent = `Loading the model, ${Math.floor(waited())} s so far`;
}

function statusText() {
  const lost = picture.losses.at(-1);
  if (picture.switching && !isBusy()) return "Connecting the workers in another way";
  switch (picture.phase) {
    case "loading": return "Loading the model";
    case "broken": return "The workers did not start";
    case "failed": return "Something went wrong. You can ask again.";
    case "stopped": return `${workerName(lost)} is unplugged. Its replacement is catching up.`;
    case "checking": return picture.pauses.length ? "pause, and the check goes on" : "Writing the same answer again";
  }
  if (picture.pauses.length && !isNewChat()) {
    const end = wasStopped() ? "Then the answer was stopped." : "The answer is complete.";
    const what = picture.phase === "finished" ? `was the pause. ${end}` : "pause, and it goes on.";
    return picture.pauses.length > 1 ? `was the last of ${inWords(picture.pauses.length)} pauses` : what;
  }
  if (picture.phase === "reading") return "Reading";
  if (picture.phase === "writing") return picture.canPull ? "Writing. Pull a plug now." : "Writing. Unplug another computer now.";
  const down = picture.sockets.find((socket) => socket.state === "dead" && socket.stage !== null);
  if (down) return `${workerName(down.stage)} is gone. The next question brings a replacement.`;
  if (!picture.canPull) return "The workers run on other computers, so pull the plug there";
  if (picture.phase !== "finished" || isNewChat()) return "Ask something, then pull a plug";
  return wasStopped() ? "The answer was stopped. You can ask again." : "Finished. Pull one next time.";
}

/** For people who cannot see the plugs. */
function readOut(event) {
  const say = (text) => { byId("announcer").textContent = text; };
  const answers = unfinished().length > 1 ? "The answers have" : "The answer has";
  if (event.type === "dead" && picture.phase === "stopped") say(`${workerName(event.stage)} is unplugged. ${answers} stopped.`);
  if (event.type === "recovered") say(`A replacement took over after ${event.seconds.total.toFixed(1)} seconds.`);
  if (event.type === "done" && !unfinished().length && currentTurns().length) say(wasStopped() ? "The answer was stopped." : "The answer is finished.");
  if (event.type === "compared" && event.checked) say(event.same ? "The words are the same." : "The words differ.");
  if (event.type === "error") say("Something went wrong.");
}

// ---- The last words as bars, like the strip of a heart monitor. It is a link to the graphs.

const PULSE = 48;       // so many words fit
const pulse = { title: h("span", {}, "Time for each word"), now: h("b"), bars: drawing(`<svg viewBox="0 0 240 64" aria-hidden="true"><path class="usual"/><path class="cut"/><path class="ground" d="M0 63.5H240"/></svg>`) };

function drawPulse() {
  const words = picture.flight.words.slice(-PULSE), box = byId("pulse");
  box.hidden = words.length < 2 || isNewChat();
  if (box.hidden) return;
  if (!box.firstChild) box.append(h("div", {}, pulse.title, pulse.now), pulse.bars);
  const times = words.map((word) => word.ms).sort((a, b) => a - b), usual = times[times.length >> 1];
  const died = (word) => word.hops.some((hop) => hop.work === null);
  const draw = (some) => words.map((word, i) => (some(word) ? `M${i * 5 + 2.5} 63V${63 - Math.max(2, Math.min(60, 26 * word.ms / usual))}` : "")).join("");
  pulse.bars.querySelector(".usual").setAttribute("d", draw((word) => !died(word)));
  pulse.bars.querySelector(".cut").setAttribute("d", draw(died));
  pulse.now.textContent = `${Math.round(usual)} ms`;
}

// ---- The sockets

function drawSockets() {
  const list = byId("sockets");
  while (list.children.length < picture.sockets.length) list.append(makeSocket());
  while (list.children.length > picture.sockets.length) list.lastElementChild.remove();
  picture.sockets.forEach((socket, i) => drawSocket(list.children[i], socket));
  movePlugs();
}

function makeSocket() {
  const button = h("button", { class: "button", type: "button" }, "Pull plug");
  return h("li", { class: "socket" }, drawing(`
    <svg viewBox="0 0 190 124" aria-hidden="true">
      <g transform="translate(50 12)">
        <rect class="cover" x="1" y="1" width="138" height="94" rx="9"/>
        <circle class="face" cx="50" cy="48" r="37"/>
        <!-- Three round pins, type D: the big one on top is the earth. -->
        <circle class="hole" cx="50" cy="29" r="6.5"/><circle class="hole" cx="36" cy="56" r="5"/>
        <circle class="hole" cx="64" cy="56" r="5"/><circle class="lamp" cx="114" cy="14" r="5"/>
        <rect class="rocker" x="101" y="26" width="26" height="46" rx="4"/>
        <rect class="pressed" x="104" y="29" width="20" height="19" rx="2"/>
      </g><g class="cord"></g>
    </svg>`), h("div", { class: "who" }, h("b"), h("span"), button));
}

function drawSocket(item, socket) {
  const button = item.querySelector(".button");
  const working = socket.state === "on";
  const canPull = working && isBusy() && picture.canPull;
  const name = socket.stage === null ? "Spare" : workerName(socket.stage);
  item.classList.toggle("switched-on", working);
  item.classList.toggle("can-pull", canPull);
  item.classList.toggle("live", working);
  item.classList.toggle("from-spare", socket.stage === null || socket.tookOver);
  item.querySelector("b").textContent = name;
  item.querySelector("span").textContent = socketText(socket);
  button.hidden = !working || !picture.canPull;
  button.setAttribute("aria-disabled", String(!canPull));
  button.setAttribute("aria-label", `Pull the plug on ${name.toLowerCase()}`);
  const pull = () => attempt(byId("wall-notice"), () => call("POST", `/kill/${socket.stage}`));
  button.onclick = pull;
  item.querySelector("svg").onclick = canPull ? pull : null;    // the plug itself, for the mouse
}

function socketText(socket) {
  if (socket.state === "starting") return picture.phase === "broken" ? "not running" : "starting";
  if (socket.state === "dead") return picture.phase === "finished" && !picture.free ? "replacing it" : "unplugged";
  if (socket.tookOver) return "took over";
  if (socket.stage !== null) return `layers ${socket.layers[0] + 1}–${socket.layers[1] + 1}`;
  if (picture.phase === "stopped" && socket === picture.sockets.find((each) => each.state === "off")) return "taking over";
  const stage = picture.follows.get(String(socket.address));
  if (stage === undefined) return "waiting";
  return `${picture.method === "spare" ? "copies" : "follows"} ${workerName(stage).toLowerCase()}`;
}

// ---- The plugs fall out and go in

const fallen = [];      // how far each plug has fallen: 0 is in its socket, 1 hangs on its cable
let sliding = 0;        // the animation frame we are waiting for, if any

function movePlugs() {
  const goal = picture.sockets.map((each) => (["starting", "dead"].includes(each.state) ? 1 : 0));
  goal.forEach((end, i) => {
    if (fallen[i] === undefined || lessMotion.matches) fallen[i] = end;
  });
  fallen.length = goal.length;
  drawCords();
  if (goal.some((end, i) => end !== fallen[i])) slide(goal);
}

function slide(goal) {
  cancelAnimationFrame(sliding);
  sliding = requestAnimationFrame(() => {
    // Each frame closes a fifth of the distance: quick at first, then slower.
    goal.forEach((end, i) => {
      fallen[i] += (end - fallen[i]) * 0.2;
      if (Math.abs(end - fallen[i]) < 0.005) fallen[i] = end;
    });
    drawCords();
    if (goal.some((end, i) => end !== fallen[i])) slide(goal);
  });
}

const IN = { x: 100, y: 60, turn: 0 }, OUT = { x: 64, y: 84, turn: 148 };
const TAIL = 34;        // from the middle of a plug to where its cable starts
const LONG_CABLE = 22;  // how far from the left the long cable hangs

function drawCords() {
  [...byId("sockets").children].forEach((item, i) => {
    const cord = item.querySelector(".cord");
    // Drawing the same thing again would make the running dots jump back to their start.
    if (cord.fallen === fallen[i]) return;
    cord.fallen = fallen[i];
    cord.innerHTML = oneCord(fallen[i], i === 0);
  });
}

function oneCord(fall, first) {
  const between = (a, b) => a + (b - a) * fall;
  const x = between(IN.x, OUT.x), y = between(IN.y, OUT.y), turn = between(IN.turn, OUT.turn);
  // The direction in which the cable leaves the plug.
  const angle = turn * Math.PI / 180;
  const away = { x: -Math.sin(angle), y: Math.cos(angle) };
  const tail = { x: x + away.x * TAIL, y: y + away.y * TAIL };
  const bend = between(22, 18);
  const end = between(112, 104);
  const line = `M${tail.x} ${tail.y} C${tail.x + away.x * bend} ${tail.y + away.y * bend} ` +
    `${LONG_CABLE + between(34, 4)} ${between(108, 30)} ${LONG_CABLE} ${end}`;
  return `<path class="cable" d="${line}"/><path class="core" d="${line}"/><path class="flow" d="${line}"/>
    <path class="flow" d="M${LONG_CABLE} ${first ? 106 : 0} V124"/>
    <g transform="translate(${x} ${y}) rotate(${turn})"><g class="plug">${plug(fall)}</g></g>`;
}

// The pins are inside the wall while the plug is in, so they grow as it comes out.
function plug(fall) {
  const pin = (x, width, length) => `<rect class="pin" x="${x - width / 2}" ` +
    `y="${-24 - length * fall}" width="${width}" height="${length * fall + 2}" rx="2"/>`;
  return pin(-15, 6, 14) + pin(0, 8, 20) + pin(15, 6, 14) +
    `<rect class="body" x="-6" y="24" width="12" height="10" rx="2"/>
     <path class="body" d="M-20 -25 H20 Q27 -25 26 -17 L20 17 Q18 25 10 25 H-10 Q-18 25 -20 17 L-26 -17 Q-27 -25 -20 -25 Z"/>
     <path class="grip" d="M-11 -8 H11 M-10 1 H10 M-9 10 H9"/>`;
}
