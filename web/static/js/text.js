// Turns the model's text into paragraphs, lists and code, and puts the plugs in the right places.
//
// A plug can be pulled in the middle of a word or a list. So before we cut the text into
// paragraphs, we put one special letter at every mark. It travels along, and becomes a small
// drawing at the very end.

import { h, smallPlug, workerName } from "./tools.js";

const FIRST_MARK = 0xe000;      // Unicode keeps these letters free for private use
const CARET = "\uf8ff";
const SPECIAL = /[\ue000-\uf8ff]/g;

/** Everything inside one answer. `writing` shows the place where the next word will appear. */
export function answerText(turn, writing) {
  let text = "", start = 0;
  turn.marks.forEach((mark, i) => {
    text += turn.words.slice(start, mark.letters) + String.fromCharCode(FIRST_MARK + i);
    start = mark.letters;
  });
  text += turn.words.slice(start) + (writing ? CARET : "");
  return blocks(text, turn.marks);
}

function blocks(text, marks) {
  const made = [];
  let list = null, paragraph = [], code = null;
  const inside = (line) => pieces(line, marks);
  const program = (lines) => h("pre", { tabindex: "0" }, h("code", {}, literal(lines, marks)));
  const endParagraph = () => {
    if (paragraph.length) made.push(h("p", {}, inside(paragraph.join("\n"))));
    paragraph = [];
  };
  for (const line of text.split("\n")) {
    const plain = line.replace(SPECIAL, "");    // a mark must not hide that this is a list
    if (/^\s*```/.test(plain)) {
      endParagraph();
      const found = (line.match(SPECIAL) ?? []).join("");      // somebody pulled a plug between these signs
      if (code) made.push(program(code.join("\n") + found));
      code = code ? null : found ? [found] : [];
      list = null;
    } else if (code) {
      code.push(line);
    } else if (/^\s*([-*•]|\d+[.)])\s/.test(plain)) {
      endParagraph();
      const kind = /^\s*\d/.test(plain) ? "ol" : "ul";
      if (list?.localName !== kind) {
        list = h(kind, kind === "ol" ? { start: plain.match(/\d+/)[0] } : {});
        made.push(list);
      }
      list.append(h("li", {}, inside(line.replace(/^([\ue000-\uf8ff]*)\s*([-*•]|\d+[.)])([\ue000-\uf8ff]*)\s/, "$1$3"))));
    } else if (!plain.trim()) {
      endParagraph();
      // Keep a mark or the caret that stands alone on this line.
      if (line.match(SPECIAL)) paragraph.push(line);
      else if (!/^\s*$/.test(line)) list = null;
    } else if (list && /^\s{2,}/.test(plain)) {
      list.lastElementChild.append("\n", ...inside(line.trim()));
    } else {
      if (/^#{1,6}\s/.test(plain)) {
        endParagraph();
        made.push(h("p", {}, h("strong", {}, inside(line.replace(/#{1,6}\s/, "")))));
      } else paragraph.push(line);
      list = null;
    }
  }
  endParagraph();
  if (code) made.push(program(code.join("\n")));    // still being written
  return made;
}

/** One line: bold words, code, and the special letters. A space after ** means "to the power of". */
function pieces(line, marks) {
  return line.split(/(`[^`\n]+`|\*\*(?!\s)[^*\n]+(?<!\s)\*\*)/).filter(Boolean).flatMap((piece) => {
    if (piece.startsWith("**") && piece.length > 4) return h("strong", {}, pieces(piece.slice(2, -2), marks));
    if (piece.startsWith("`") && piece.length > 2) return h("code", {}, literal(piece.slice(1, -1), marks));
    return literal(piece, marks);
  });
}

/** Every letter as the model wrote it, as code needs it. Only our own special letters become drawings. */
function literal(text, marks) {
  return text.split(/([\ue000-\uf8ff])/).filter(Boolean).map((piece) => {
    if (piece === CARET) return h("span", { class: "caret" });
    if (/^[\ue000-\uf8ff]$/.test(piece)) return drawMark(marks[piece.charCodeAt(0) - FIRST_MARK]);
    return piece;
  });
}

function drawMark(mark) {
  if (!mark) return "";         // the model wrote one of our special letters itself
  const who = mark.stage === null ? "The answer was cut off" : `${workerName(mark.stage)} was unplugged`;
  return h("span", { class: "mark", role: "img", "aria-label": `(${who} here)`, title: `${who} here` },
    smallPlug(mark.stage === null));
}

// ---- The line under an answer: what happened at a mark

export function pullLine(mark, done) {
  if (mark.stage === null) {
    return h("div", { class: "pull no-time" }, smallPlug(true), h("p", {},
      `The answer was cut off here. The program found the words in its diary and ${done ? "finished" : "goes on with"} it.`));
  }
  const pause = mark.pause;
  if (!pause) return null;      // the wall shows a running clock in the meantime
  // Old chats know who was replaced and how long it took, and not whether it was the spare.
  const who = pause.bySpare === false ? "A new worker" : "The spare";
  return h("div", { class: "pull" }, smallPlug(), h("b", {}, `${pause.seconds.total.toFixed(2)} s`), h("p", {},
    `${who} took over from ${workerName(mark.stage).toLowerCase()}, and the sentence went on.`,
    pause.seconds.notice !== undefined && h("small", {}, explainPause(pause))));
}

export const explainPause = ({ seconds, replayed }) =>
  `${seconds.notice.toFixed(2)} s to notice, ${seconds.find.toFixed(2)} s to get it ready, ` +
  `${seconds.replay.toFixed(2)} s to read ${replayed} ${replayed === 1 ? "token" : "tokens"} it had missed.`;
