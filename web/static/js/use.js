// The use cases: a few jobs with their own page. Each one builds a prompt (web/tasks.py) and
// opens a chat with the answer, so you can ask on.

import { attempt, call, drawing, h, icon } from "./tools.js";
import { currentTurns, isBusy, mine, onChange, picture } from "./live.js";
import { answerText } from "./text.js";

const STORY = `On the night of 12 July, heavy rain flooded the low roads around the lake. The bus company stopped two of its nine lines, and the school at the bridge stayed closed for three days. Nobody was hurt. The town had cleaned its drains in spring, and the mayor said that this had kept the water out of most homes. A new pump is planned for next year. It will cost about 40 lakh rupees, and half of that comes from the state.`;
const NOTES = `Operating systems, lecture 6

A process is a program that is running. It has its own memory. A thread is a path through a process, and all threads of a process share its memory.

A context switch means that the processor stops one thread and goes on with another. It has to save the registers of the first one. Switching between threads of one process is quicker, because the memory map stays the same.

Round robin gives every process the same slice of time. A short slice feels quick but wastes time on switching. A long slice behaves like first come, first served.

Exam: 14 February, hall B, 90 minutes. Bring a calculator. Chapters 1 to 7, without chapter 4.`;

const USES = {
  summarise: {
    icon: "summarise", title: "Summarise a text", short: "The main points of a long text, in the length you want.",
    button: "Summarise", about: "Check names and numbers against your text, because a small model mixes them up.", fields: [
      { name: "text", label: "Your text", rows: 9, longest: 6000, example: STORY },
      { name: "style", label: "How long", choices: [["points", "Main points"], ["sentence", "One sentence"], ["simple", "For a ten-year-old"]] }],
  },
  translate: {
    icon: "translate", title: "Translate", short: "Into thirteen languages that this model was trained for.",
    button: "Translate", fields: [
      { name: "text", label: "Your text", rows: 6, longest: 6000, example: "The train to Chennai leaves at nine. Please bring your ticket and some water, because the journey takes six hours." },
      { name: "language", label: "Into", options: ["French", "Spanish", "German", "Italian", "Portuguese", "Russian", "Chinese", "Japanese", "Korean", "Vietnamese", "Thai", "Arabic", "English"] }],
    about: "Check the result. This is a small model, and in one test it turned water into coffee.",
  },
  notes: {
    icon: "notes", title: "Ask your notes", short: "Put in your lecture notes and ask about them. They stay on the computer that runs the model.",
    button: "Ask my notes", fields: [
      { name: "notes", label: "Your notes", rows: 10, longest: 300000, example: NOTES, file: true },
      { name: "question", label: "Your question", example: "When is the exam, and what should I bring?", line: true, longest: 500 }],
    about: "Long notes are cut into passages, and the model gets the ones that fit your question best.",
  },
  rewrite: {
    icon: "rewrite", title: "Fix my writing", short: "Correct the spelling, make it formal, or make it shorter.",
    button: "Fix it", fields: [
      { name: "text", label: "Your text", rows: 6, longest: 6000, example: "hi sir i was not able to came to the class yesterday because i am having fever, can i gave the assignment tomorow" },
      { name: "style", label: "What to do", choices: [["correct", "Correct it"], ["formal", "Make it formal"], ["shorter", "Make it shorter"]] }],
    about: "Read it before you send it. A small model sometimes changes what you meant.",
  },
  three: {
    icon: "three", title: "Three questions at once", short: "The programs work like an assembly line. One pulled plug, and all three answers go on.",
  },
};

// What goes in, and what comes out.
const paper = (x, inside) => `<rect class="paper" x="${x}" y="6" width="58" height="68" rx="5"/>${inside}`;
const lines = (x, widths, first = 20, gap = 9) => widths.map((width, i) => `<path class="ink" d="M${x} ${first + i * gap}h${width}"/>`).join("");
const word = (x, text) => `<text x="${x}" y="45" text-anchor="middle">${text}</text>`;
const PICTURES = {
  summarise: paper(4, lines(12, [42, 38, 42, 34, 42, 24])) + paper(98, [26, 40, 54].map((y) => `<circle class="dot" cx="109" cy="${y}" r="3"/><path class="ink" d="M117 ${y}h30"/>`).join("")),
  translate: paper(4, word(33, "Hello")) + paper(98, word(127, "Salut")),
  notes: paper(4, lines(12, [42, 38, 42, 34, 42, 24])) + paper(98, `<path class="found" d="M104 26h46v16h-46z"/>` + lines(108, [36, 28], 31, 8) + lines(108, [20], 56)),
  rewrite: paper(4, `<path class="wrong" d="M12 26q4-5 8 0t8 0t8 0t8 0M12 40q4-5 8 0t8 0t8 0M12 54q4-5 8 0t8 0t8 0t8 0"/>`) + paper(98, lines(106, [42, 30, 42], 26, 14)),
  three: [4, 14, 24].map((x) => `<rect class="paper" x="${x}" y="${6 + x / 2}" width="38" height="44" rx="4"/>`).join("") + [98, 121, 144].map((x) => `<rect class="paper" x="${x - 4}" y="18" width="20" height="44" rx="4"/>` + lines(x, [12, 12, 8], 30, 9)).join(""),
};
const picturesOf = (name) => drawing(`<svg class="in-and-out" viewBox="0 0 162 80" aria-hidden="true">${PICTURES[name]}<path class="arrow" d="M${name === "three" ? "68 40h16" : "70 40h20"}m-6-6l6 6l-6 6"/></svg>`);

export function showUses(page) {
  page.append(h("div", { class: "inner" }, h("h1", {}, "Use cases"),
    h("p", { class: "lead" }, "Small jobs for the model on your own computer. You can pull a plug in every one of them."),
    h("div", { class: "uses" }, Object.entries(USES).map(([name, use]) =>
      h("a", { href: `#/use/${name}` }, picturesOf(name),
        h("div", {}, h("h2", {}, use.title), h("p", {}, use.short)), icon("next"))))));
}

export function showUse(page, name) {
  const use = USES[name];
  if (!use) return showUses(page);
  document.title = `${use.title} | Pull the Plug`;
  const inner = h("div", { class: "inner" }, h("a", { class: "back", href: "#/use" }, icon("back"), "Use cases"),
    h("h1", {}, use.title), h("p", { class: "lead" }, use.short, " ", use.about));
  page.append(inner);
  if (name === "three") return showThree(inner);
  const notice = h("p", { class: "notice", role: "alert", id: "form-notice" });
  const fields = use.fields.map(makeField);
  const inputs = fields.map((field) => field.input).filter(Boolean);
  const button = h("button", { class: "button", type: "submit" }, use.button);
  const example = h("button", { class: "button second", type: "button" }, "Fill in an example");
  example.onclick = () => {
    const typed = fields.some((field) => field.typed?.());
    notice.textContent = typed ? "The example would replace your own text. Empty the fields first." : "";
    if (typed) return;
    for (const field of fields) field.fill();
    inputs.forEach(unmark);
  };
  const form = h("form", { class: "form" }, fields.map((field) => field.element), notice, h("div", { class: "row" }, button, example));
  form.onsubmit = (event) => {
    event.preventDefault();
    // The page for the new chat opens by itself as soon as its number is known, see main.js.
    mine.asked = true;
    attempt(notice, () => call("POST", `/task/${name}`, Object.fromEntries(new FormData(form))))
      .then((well) => {
        if (well) return;
        mine.asked = false;
        markWrong(inputs);
      });
  };
  form.oninput = (event) => { unmark(event.target); notice.textContent = ""; };
  inner.append(form);
  watch(button);
}

/** After a refusal: show which fields are empty or too long, and go to the first one. */
function markWrong(inputs) {
  const wrong = inputs.filter((input) => !input.value.trim() || input.value.length > input.longest);
  for (const input of wrong) {
    input.setAttribute("aria-invalid", "true");
    input.setAttribute("aria-describedby", "form-notice");
  }
  wrong[0]?.focus();
}

function unmark(input) {
  input.removeAttribute("aria-invalid");
  input.removeAttribute("aria-describedby");
}

function makeField(field) {
  if (field.choices) {
    const element = h("fieldset", {}, h("legend", {}, field.label), h("div", { class: "choices" }, field.choices.map(([value, text], i) =>
      h("label", {}, h("input", { type: "radio", name: field.name, value, checked: i === 0 }), text))));
    return { element, fill() {} };
  }
  if (field.options) {
    const element = h("label", { class: "field" }, h("span", {}, field.label), h("select", { name: field.name }, field.options.map((text) => h("option", {}, text))));
    return { element, fill() {} };
  }
  const input = h(field.line ? "input" : "textarea", { name: field.name, rows: field.rows && String(field.rows), maxlength: field.line && String(field.longest) });
  input.longest = field.longest;
  const count = h("span", { class: "count" });
  input.oninput = () => {
    count.textContent = field.line ? "" : `${input.value.length.toLocaleString("en")} of ${field.longest.toLocaleString("en")} letters`;
  };
  input.oninput();
  const set = (text) => { input.value = text; input.oninput(); };
  const element = h("div", {}, h("label", { class: "field" }, h("span", {}, field.label), input), count, field.file && openFile(set));
  return { element, input, fill: () => set(field.example), typed: () => input.value.trim() && input.value !== field.example };
}

function openFile(set) {
  const problem = h("p", { class: "notice", role: "alert" });
  const input = h("input", { type: "file", accept: ".txt,.md,.csv,text/*", class: "only-for-screen-readers", tabindex: "-1", "aria-hidden": "true" });
  input.onchange = async () => {
    const [file] = input.files;
    problem.textContent = "";
    if (!file) return;
    const text = await file.text();
    // A PDF or a Word file is not text. It would look like noise, to us and to the model.
    if (text.includes("\u0000") || text.startsWith("%PDF") || text.startsWith("PK")) {
      problem.textContent = `${file.name} is not a text file. Open it, copy the text, and paste it here.`;
    } else set(text);
    input.value = "";
  };
  return h("div", { class: "open-file" }, h("button", { class: "quiet", type: "button", onclick: () => input.click() },
    icon("notes"), "Open a text file"), input, problem);
}

// ---- Three at once: the answers stand side by side on this page

const THREE = ["In a few sentences, why do we need sleep?", "In a few sentences, how do plants make food?", "In a few sentences, what is a language model?"];
let columns = null;
const canStop = () => isBusy() && currentTurns().length > 1;

function showThree(inner) {
  const notice = h("p", { class: "notice", role: "alert", id: "form-notice" });
  const inputs = THREE.map((text, i) => h("input", { value: text, maxlength: "500", "aria-label": `Question ${i + 1}` }));
  for (const input of inputs) input.longest = 500;
  const button = h("button", { class: "button", type: "submit" });
  const form = h("form", { class: "form" }, h("div", { class: "field" }, h("span", {}, "Your questions"), inputs), notice, h("div", { class: "row" }, button));
  form.onsubmit = (event) => {
    event.preventDefault();
    if (canStop()) return attempt(notice, () => call("POST", "/stop"));
    attempt(notice, () => call("POST", "/ask-many", { questions: inputs.map((input) => input.value) }))
      .then((well) => { if (!well) markWrong(inputs); });
  };
  form.oninput = (event) => { unmark(event.target); notice.textContent = ""; };
  columns = h("div", { class: "three" });
  inner.append(form, columns);
  // As in the chat: while the answers are being written, the same button stops them.
  watch(button, () => {
    button.textContent = canStop() ? "Stop" : "Ask all three";
    return canStop() || picture.free;
  });
  drawThree();
}

function drawThree() {
  if (!columns?.isConnected) return;
  const turns = currentTurns();
  if (turns.length < 2) return columns.replaceChildren();
  if (columns.children.length !== turns.length) columns.replaceChildren(...turns.map(() => h("article")));
  turns.forEach((turn, i) => {
    const old = columns.children[i];
    // A finished answer stays as it is while the others are written. A link that is replaced
    // between the press and the release of the mouse is never clicked.
    if (old.finished === turn && !turn.deleted) return;
    const column = oneOfThree(turn);
    if (turn.done || turn.failed) column.finished = turn;
    old.replaceWith(column);
  });
}

function oneOfThree(turn) {
  const writing = !turn.done && !turn.failed;
  if (turn.deleted) return h("article", {}, h("p", { class: "verdict" }, "This chat was deleted"));
  return h("article", {}, h("h3", {}, turn.question),
    h("div", { class: "answer" }, turn.words || !writing ? answerText(turn, writing) : h("p", { class: "waiting" }, "Reading")),
    h("div", { class: "pulls" }, turn.marks.map((mark) => mark.pause && h("p", {}, h("strong", {}, `${mark.pause.seconds.total.toFixed(2)} s`), " pause"))),
    turn.failed && h("p", { class: "verdict bad" }, `Broken off: ${picture.problem}`),
    turn.stopped && h("p", { class: "verdict" }, "You stopped it here"),
    !writing && h("a", { class: "alone", href: `#/chat/${turn.chat}` }, turn.done ? "Ask on about this" : "Finish it in its chat"));
}

// ---- The button waits until the model is free

let watched = null, canPress = null;
function watch(button, rule = () => picture.free) {
  watched = button;
  canPress = rule;
  drawWatched();
}
const drawWatched = () => watched.setAttribute("aria-disabled", String(!canPress()));
onChange(() => {
  if (watched?.isConnected) drawWatched();
  drawThree();
});
