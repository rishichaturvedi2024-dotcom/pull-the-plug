// Listens to the server and keeps a "picture" of how things stand.
//
// The server sends every event the moment it happens. Most of them come from the coordinator
// and are listed in docs/ARCHITECTURE.md. Each one changes the picture a little, and then
// everybody who called onChange() is told, so that they can draw it.

export const picture = {
  phase: "loading",     // loading, ready, reading, writing, checking, stopped, finished, failed, broken
  since: 0,             // when the present wait began
  free: false,          // may a question be asked?
  switching: false,     // are the workers being connected in another way?
  several: false,       // are they connected for several answers at once?
  canPull: true, longest: 1000, model: "",
  method: "follow",
  follows: new Map(),   // the address of a spare, as text -> the stage that it keeps up with
  sockets: [],
  current: [],          // the numbers of the turns that are being written, or were last
  turns: new Map(),     // every turn that we saw being written, by its number, see makeTurn()
  lastWord: 0,          // when the newest word came
  flight: newFlight(),  // the newest answer in detail, for recorder.js
  losses: [], pauses: [],       // the plugs pulled and the recoveries during this answer
  check: null,          // { turn, tokens, of } while an answer is written once more
  problem: "",
};

/** It stays after the answer, also while that is checked. So it cannot ask `current` about anything.
    asked: how many tokens each question had. A "talk" is the place of an answer in `turns`. */
function newFlight(turns = []) {
  return { turns, asked: [], words: [], pauses: [], reads: [] };
}

let serverTime = 0;     // the server's clock when it last spoke, in seconds
let arrived = 0;        // our own clock at that moment, in milliseconds
const listeners = [];
export const mine = { asked: false };   // did somebody ask on this very page, and not on another device?
let connectedBefore = false;
export const onChange = (listener) => listeners.push(listener);

export function connect() {
  const line = new WebSocket(`ws://${location.host}/live`);
  let catchingUp = true;        // the first message holds everything that happened before
  line.onmessage = (message) => {
    const news = JSON.parse(message.data);
    serverTime = news.now;
    arrived = performance.now();
    for (const event of news.events) changes[event.type]?.(event);
    if (catchingUp) {           // the words of older turns were left out, so get those from the diary
      for (const [number, { same, clean }] of picture.turns) {
        if (picture.current.includes(number)) continue;
        if (same === null) picture.turns.delete(number);
        else picture.turns.set(number, { same, clean });        // the diary does not know the result of a check
      }
    }
    document.body.classList.remove("page-is-lost");
    document.getElementById("lost").textContent = "";
    tell(catchingUp ? [] : news.events);
    // While we were away, answers may have been finished.
    if (catchingUp && connectedBefore) dispatchEvent(new Event("back-again"));
    catchingUp = false;
    connectedBefore = true;
  };
  line.onclose = () => {
    document.body.classList.add("page-is-lost");
    document.body.classList.remove("writing");
    document.getElementById("lost").textContent = "This page has lost the program behind it. Check that it " +
      "is still running in the terminal. The page keeps trying to reach it.";
    setTimeout(connect, 2000);
  };
}

function tell(events) {
  document.body.classList.toggle("writing", picture.phase === "writing" || picture.phase === "checking");
  for (const listener of listeners) listener(events);
}

/** Seconds since the present wait began. The server's clock and ours may disagree, so each
    one is only ever compared with itself. */
export const waited = () => (serverTime - picture.since) + (performance.now() - arrived) / 1000;

export const isBusy = () => ["reading", "writing", "checking", "stopped"].includes(picture.phase);
export const currentTurns = () => picture.current.map((number) => picture.turns.get(number));
export const unfinished = () => currentTurns().filter((turn) => !turn.done);

// One wall socket. A spare has no stage. state is "starting", "on" (working), "off" (a spare
// that waits) or "dead".
const makeSocket = (state, stage = null, address = null, layers = null) =>
  ({ state, stage, address, layers, tookOver: false });

/** One question with its answer. Pages draw live ones and those from the diary with the same code. */
export const makeTurn = (details) => ({
  number: 0, chat: 0, question: "", title: null, words: "", tokens: 0,
  done: false, stopped: false, failed: false, dropped: 0, known: 0, asked: 0,
  deleted: false,
  marks: [],            // where a plug was pulled: { letters, stage, pause }. No stage: the whole program stopped
  same: null,           // the result of a check: true, false, or null if there was none
  clean: false,         // nobody interrupted the answer that we compared with
  ...details,
});

/** The same, from what /chats/N sends. */
export const savedTurn = (row) => makeTurn({ ...row, done: row.finished !== null, marks: savedMarks(row.pauses) });
const savedMarks = (pauses) => pauses.map((pause) => ({
  letters: pause.letters, stage: pause.type === "crash" ? null : pause.stage,
  pause: pause.type === "crash" ? null : pause,
}));

// An address is a list, like ["127.0.0.1", 9102], so compare it as text.
const socketAt = (address) => picture.sockets.find((each) => String(each.address) === String(address));
const someoneIsMissing = () => picture.sockets.some((dead) => dead.state === "dead" && dead.stage !== null &&
  !picture.sockets.some((each) => each.state === "on" && each.stage === dead.stage));

const changes = {
  loading(event) {              // the program has just started
    Object.assign(picture, {
      phase: "loading", since: event.time, free: false, canPull: event.can_pull, longest: event.longest,
      model: event.model, current: [], turns: new Map(), check: null, losses: [], pauses: [],
      sockets: [
        ...Array.from({ length: event.workers }, (_, stage) => makeSocket("starting", stage)),
        ...Array.from({ length: event.spares }, () => makeSocket("starting")),
      ],
    });
  },
  ready(event) {
    Object.assign(picture, { switching: false, method: event.method, follows: new Map(), sockets: [
      ...event.stages.map((each) => makeSocket("on", each.stage, each.address, each.layers)),
      ...event.spares.map((address) => makeSocket("off", null, address)),
    ] });
  },
  switching(event) {            // this takes a second or two
    Object.assign(picture, { free: false, switching: true, method: event.method, several: event.several });
  },
  free() {
    picture.free = true;
    if (picture.phase === "loading") picture.phase = "ready";
  },
  asked(event) {                // "saved" holds the words that were written before a crash
    Object.assign(picture, {
      phase: picture.phase === "loading" ? "loading" : "reading", free: false, current: event.turns,
      lastWord: event.time, losses: [], pauses: [], problem: "", flight: newFlight(event.turns),
    });
    event.turns.forEach((number, i) => picture.turns.set(number, makeTurn({
      number, chat: event.chats[i], question: event.questions[i],
      title: event.titles[i], dropped: event.dropped ?? 0, words: event.saved?.[i] ?? "",
      marks: event.pauses ? savedMarks(event.pauses[i]) : [],
    })));
    tidyWall();
  },
  question(event) {             // the workers begin to read
    Object.assign(picture.turns.get(event.turn), { asked: event.tokens, known: event.known ?? 0 });
    picture.flight.asked[event.talk ?? 0] = event.tokens;
    picture.phase = "reading";
  },
  token(event) {
    const turn = picture.turns.get(event.turn);
    turn.words += event.text ?? "";
    turn.tokens = event.n;
    picture.lastWord = event.time;
    if (event.hops?.length) picture.flight.words.push({ n: event.n, text: event.text, ms: event.ms, hops: event.hops, talk: event.talk ?? 0 });
    // A word that was already on its way can still arrive after a death.
    if (!someoneIsMissing()) picture.phase = "writing";
  },
  checking(event) {
    if (event.of) {
      Object.assign(picture, { free: false, losses: [], pauses: [], current: [] });
      picture.check = { turn: event.turn, tokens: 0, of: event.of };
      tidyWall();
    }
    picture.check.tokens = event.tokens;
    picture.lastWord = event.time;
    if (!someoneIsMissing()) picture.phase = "checking";
  },
  pulled(event) {               // someone pressed a button; the death is noticed a moment later
    addMarks(event.stage);
  },
  dead(event) {
    const socket = socketAt(event.address);
    if (!socket) return;
    socket.state = "dead";
    socket.address = null;      // the next program may get the same one
    if (!isBusy() || !someoneIsMissing()) return;       // nobody was waiting for this one
    picture.phase = "stopped";
    picture.since = picture.lastWord;
    addMarks(socket.stage);
  },
  warm(event) {                 // a spare has the layers of this stage now, and begins to read along
    picture.follows.set(String(event.address), event.stage);
  },
  followed(event) {             // a spare has read a part of the log
    if (!picture.check) picture.flight.reads.push(event);
  },
  recovered(event) {
    // It may have followed this worker, or another one that has to do without it now.
    const spareOf = picture.follows.get(String(event.address));
    picture.follows.delete(String(event.address));
    if (!picture.check) picture.flight.pauses.push({ ...event, spareOf });
    const before = picture.sockets.filter((each) => each.stage === event.stage);
    for (const each of before) each.state = "dead";
    const spare = socketAt(event.address);
    // A worker that was started just now has no socket yet. It gets the empty one.
    Object.assign(spare ?? before[0], { state: "on", stage: event.stage, address: event.address,
                                        layers: before[0].layers, tookOver: true });
    const pause = { ...event, bySpare: spare !== undefined };
    picture.pauses.push(pause);
    for (const turn of currentTurns()) {
      const mark = turn.marks.find((each) => each.stage === event.stage && !each.pause);
      if (mark) mark.pause = pause;
    }
    if (isBusy() && !someoneIsMissing()) {
      if (picture.check) picture.phase = "checking";
      else picture.phase = currentTurns().some((turn) => turn.words) ? "writing" : "reading";
    }
  },
  done(event) {
    picture.turns.get(event.turn).done = true;
    if (!unfinished().length) picture.phase = "finished";
  },
  stopped(event) {
    // Of several answers, some may have been complete already. Those were not stopped.
    for (const turn of currentTurns()) turn.stopped = !turn.done;
    endCheck();
  },
  compared(event) {
    const same = { same: event.same, clean: event.clean };
    if (picture.turns.has(event.turn)) Object.assign(picture.turns.get(event.turn), same);
    else if (event.checked) picture.turns.set(event.turn, same);        // the chat page adds the rest
    endCheck();
  },
  spare(event) {                // a new spare goes into the empty socket
    const place = picture.sockets.findIndex((each) => each.state === "dead");
    const spare = makeSocket("off", null, event.address);
    if (place === -1) picture.sockets.push(spare);      // after "ready" there is no empty one
    else picture.sockets[place] = spare;
  },
  deleted(event) {              // somebody deleted this chat, perhaps on another device
    for (const number of event.turns) {
      if (!picture.turns.has(number)) continue;
      Object.assign(picture.turns.get(number), { deleted: true, question: "", title: null, words: "", marks: [] });
    }
    const { flight } = picture, stays = (each) => !event.turns.includes(flight.turns[each.talk]);
    if (!flight.words.every(stays)) picture.flight = { ...flight, words: flight.words.filter(stays), reads: flight.reads.filter(stays) };
  },
  error(event) {
    const never = ["loading", "broken"].includes(picture.phase);        // it did not even start
    Object.assign(picture, { phase: never ? "broken" : "failed", switching: false, problem: event.text, check: null });
    for (const turn of unfinished()) turn.failed = true;
  },
};

function endCheck() {
  if (picture.check) picture.phase = "finished";
  picture.check = null;
}

// Mark the place in every answer that was still being written. "pulled" and "dead" are two
// reports of one death, and only the first one counts. It is a new death only if this worker
// was replaced since the last one.
function addMarks(stage) {
  const lost = picture.losses.filter((each) => each === stage).length;
  const replaced = picture.pauses.filter((each) => each.stage === stage).length;
  if (lost > replaced) return;
  picture.losses.push(stage);
  for (const turn of unfinished()) turn.marks.push({ letters: turn.words.length, stage, pause: null });
}

// After a recovery the old spare may do worker 2's job at the far end of the wall. That is
// right while people look at that answer, but it would be confusing in the next one.
function tidyWall() {
  const working = picture.sockets.filter((each) => each.state === "on");
  const others = picture.sockets.filter((each) => each.state !== "on");
  for (const each of working) each.tookOver = false;
  working.sort((a, b) => a.stage - b.stage);
  picture.sockets = [...working, ...others];
}
