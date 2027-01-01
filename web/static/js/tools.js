// Small helpers that every page uses.

/** Make an element: h("p", { class: "lead" }, "text or other elements"). Text is never read as HTML. */
export function h(name, details = {}, ...children) {
  const element = document.createElement(name);
  for (const [key, value] of Object.entries(details)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) element[key] = value;
    else if (key in element && typeof value !== "string") element[key] = value;
    else element.setAttribute(key, value === true ? "" : value);
  }
  element.append(...children.flat().filter((child) => child !== null && child !== undefined && child !== false));
  return element;
}

/** Drawings. Only for text that stands in our own files, because this one is read as HTML. */
export function drawing(html) {
  const template = document.createElement("template");
  template.innerHTML = html.trim();
  return template.content.firstElementChild;
}

const ICONS = {
  chat: '<path d="M4 5h16v11H11l-4.5 4v-4H4z"/>',
  use: '<path d="M4 7h10M18 7h2M4 17h2M10 17h10"/><circle cx="16" cy="7" r="2"/><circle cx="8" cy="17" r="2"/>',
  how: '<rect x="3.5" y="4" width="17" height="4.5" rx="1"/><rect x="3.5" y="9.8" width="17" height="4.5" rx="1"/><rect x="3.5" y="15.6" width="17" height="4.5" rx="1"/>',
  results: '<path d="M4 20V4M4 20h16M8.5 16v-5M13 16V7M17.5 16v-3"/>',
  history: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7v5.2l3.4 2"/>',
  summarise: '<path d="M4 6h16M4 11h16M4 16h9"/>',
  translate: '<path d="M3.5 6h9M8 3.5V6M11 6c-.8 4-3.6 6.800-7 8M5.500 9c1.200 2.600 3.200 4.200 5.500 5M12.500 20l4-10 4 10M14 17h5"/>',
  notes: '<path d="M6 3.500h9l4 4V20.500H6zM15 3.500v4h4"/><circle cx="11.500" cy="13" r="2.500"/><path d="M13.500 15l2 2"/>',
  rewrite: '<path d="M4 20l1-4.500L16 4.500l3.500 3.500L8.500 19z M13.500 7l3.500 3.500"/>',
  three: '<path d="M4 5h16M4 5v4M12 5v4M20 5v4"/><rect x="2" y="9" width="4.500" height="10" rx="1"/><rect x="9.800" y="9" width="4.500" height="10" rx="1"/><rect x="17.500" y="9" width="4.500" height="10" rx="1"/>',
  next: '<path d="M9 5l7 7-7 7"/>', back: '<path d="M15 5l-7 7 7 7"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/>',
  same: '<path d="M5 12.500l4.500 4.500L19 7.500"/>', different: '<path d="M6 6l12 12M18 6L6 18"/>',
  again: '<path d="M19 12a7 7 0 1 1-2-5M19.500 3.500V8H15"/>',
  bin: '<path d="M5 7h14M9.500 7V4.500h5V7M7 7l1 13h8l1-13"/>',
};
export const icon = (name) => drawing(`<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name]}</svg>`);

export const smallPlug = (crash = false) => drawing(crash
  ? `<svg class="small-plug" viewBox="0 0 18 46" aria-hidden="true"><path d="M9 15 V45"/>
     <path class="paper" d="M2.5 1 H15.5 V15 H2.5 Z"/><path d="M5.5 1 V15 M8.5 5.500 H13 M8.500 9.500 H13"/></svg>`
  : `<svg class="small-plug" viewBox="0 0 18 46" aria-hidden="true"><path d="M9 14 V45 M5.500 1 V5 M12.500 1 V5"/>
     <path class="orange" d="M2 5 H16 V8 Q16 14 9 14 Q2 14 2 8 Z"/></svg>`);

/** Ask the server for something. Returns what it sent, or throws an Error with its own words. */
export async function call(method, path, body) {
  let reply;
  try {
    reply = await fetch(path, {
      method, headers: { "Content-Type": "application/json" }, body: body && JSON.stringify(body),
    });
  } catch {
    throw new Error("The program does not answer. Check that it is still running in the terminal.");
  }
  const news = await reply.json().catch(() => null);
  if (!reply.ok) throw new Error(news?.problem || "That did not work. Reload the page and try again.");
  return news;
}

/** Do something, and if it goes wrong, say so in this element. Returns true if it went well. */
export async function attempt(notice, job) {
  notice.textContent = "";
  try {
    await job();
    return true;
  } catch (problem) {
    notice.textContent = problem.message;
    return false;
  }
}

const NUMBERS = ["no", "one", "two", "three", "four", "five", "six"];
export const inWords = (number) => NUMBERS[number] ?? String(number);
export const seconds = (number) => `${number.toFixed(2)} s`;
export const many = (count, one, several = `${one}s`) => `${count} ${count === 1 ? one : several}`;
export const workerName = (stage) => `Worker ${stage + 1}`;     // people count from one
export const skeleton = () => h("div", { class: "skeleton", "aria-label": "Loading" }, h("i"), h("i"), h("i"));
