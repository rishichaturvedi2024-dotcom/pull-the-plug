// What all graphs share: the axes, the line under a graph that tells the values, and the tabs.

import { drawing, h } from "./tools.js";

const TABS = [["results", "Measurements"], ["recorder", "This answer"], ["pulls", "Your plugs"]];
export const graphTabs = (open) => h("nav", { class: "tabs", "aria-label": "Graphs" }, TABS.map(([page, title]) =>
  h("a", { href: `#/${page}`, "aria-current": page === open && "page" }, title)));

// A chart shrinks with the screen, and its letters too. So phones get a narrower drawing.
export const onPhone = () => matchMedia("(max-width: 760px)").matches;

export const inMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms`);

export function middle(numbers) {
  const sorted = [...numbers].sort((a, b) => a - b), half = sorted.length >> 1;
  return sorted.length % 2 ? sorted[half] : (sorted[half - 1] + sorted[half]) / 2;
}

/** Round numbers from 0 up to `most`, about five of them. */
export function roundTicks(most) {
  const rough = most / 4, power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((each) => each * power).find((each) => each >= rough);
  return Array.from({ length: Math.floor(most / step + 1e-9) + 1 }, (_, i) => Number((i * step).toPrecision(6)));
}

/** A graph with two axes.
    across, up: { place(value) -> 0 to 1, ticks: [[value, text]] }
    draw(x, y): returns the SVG of the data. It is read as HTML, so only numbers and our own words go in.
    points: [{ x, text }], what to tell about each place. Mouse, finger and arrow keys all find them. */
export function plot({ label, across, up, draw, points, hint, height = 260, ends = 16, left = 46 }) {
  const width = onPhone() ? 360 : 720, right = width - ends, bottom = height - 30;
  const x = (value) => left + (right - left) * across.place(value), y = (value) => bottom - (bottom - 16) * up.place(value);
  const chart = drawing(`<svg viewBox="0 0 ${width} ${height}" role="img" tabindex="0">
    ${up.ticks.map(([value, text]) => `<path class="grid" d="M${left} ${y(value)}H${right}"/><text class="axis" x="${left - 8}" y="${y(value) + 5}" text-anchor="end">${text}</text>`).join("")}
    ${across.ticks.map(([value, text]) => `<text class="axis" x="${x(value)}" y="${bottom + 22}" text-anchor="middle">${text}</text>`).join("")}
    <path class="probe"/>${draw(x, y)}</svg>`);
  chart.setAttribute("aria-label", label);
  const values = h("p", { class: "chart-values", "aria-live": "polite" }, hint);
  const probe = chart.querySelector(".probe");
  let chosen = -1;
  const tell = (number) => {
    chosen = Math.max(0, Math.min(points.length - 1, number));
    probe.setAttribute("d", `M${x(points[chosen].x)} 8V${bottom}`);
    probe.style.opacity = 1;
    values.textContent = points[chosen].text;
  };
  if (points.length) {
    chart.onpointermove = chart.onpointerdown = (event) => {
      const box = chart.getBoundingClientRect(), at = (event.clientX - box.left) * width / box.width;
      let best = 0;
      points.forEach((point, i) => { if (Math.abs(x(point.x) - at) < Math.abs(x(points[best].x) - at)) best = i; });
      tell(best);
    };
    chart.onkeydown = (event) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (step) { event.preventDefault(); tell(chosen + step); }
    };
  }
  const figure = h("figure", { class: "chart" }, chart, values);
  figure.chosen = () => chosen;
  figure.choose = tell;
  return figure;
}

/** Puts a newer graph in the place of the old one. Who was reading a value there can go on. */
export function renew(place, graph) {
  const old = place.querySelector(".chart"), chosen = old?.chosen() ?? -1, focused = old?.contains(document.activeElement);
  if (chosen >= 0) graph.choose(chosen);
  place.replaceChildren(graph);
  if (focused) graph.querySelector("svg").focus({ preventScroll: true });
}

export const evenly = (from, to) => (value) => (value - from) / (to - from || 1);

/** Lying bars with a name in front and the value behind. rows: { name, value, text, ours } */
export function bars(rows, label) {
  const most = Math.max(...rows.map((row) => row.value));
  // On phones the name stands above its bar.
  const [width, left, right, step, down] = onPhone() ? [360, 0, 262, 58, 24] : [720, 196, 630, 36, 0];
  const end = (row) => left + (right - left) * row.value / most;
  const chart = drawing(`<svg viewBox="0 0 ${width} ${rows.length * step + 4}" role="img">
    ${rows.map((row, i) => `<text x="0" y="${i * step + (down ? 18 : 22)}">${row.name}</text>
      <path class="bar ${row.ours ? "ours" : ""}" d="${lyingBar(left, i * step + 5 + down, end(row) - left, 22)}"/>
      <text x="${end(row) + 10}" y="${i * step + 22 + down}">${row.text}</text>`).join("")}</svg>`);
  chart.setAttribute("aria-label", `${label}. ${rows.map((row) => `${row.name}: ${row.text}`).join(". ")}`);
  return h("figure", { class: "chart" }, chart);
}

/** Straight where it begins, round where the value is. */
function lyingBar(x, y, long, thick) {
  const round = Math.min(4, long);
  return `M${x} ${y}h${long - round}q${round} 0 ${round} ${round}v${thick - 2 * round}q0 ${round} ${-round} ${round}h${round - long}z`;
}

export const numbersTable = (head, rows) => h("details", { class: "numbers" }, h("summary", {}, "The numbers as a table"),
  h("div", { class: "wide-table" }, h("table", {}, h("thead", {}, h("tr", {}, head.map((each) => h("th", { scope: "col" }, String(each))))),
    h("tbody", {}, rows.map(([name, ...rest]) => h("tr", {}, h("th", { scope: "row" }, name), rest.map((each) => h("td", {}, each))))))));

export const graphSection = (title, text, ...children) => h("section", { class: "section" }, h("h2", {}, title), text && h("p", {}, text), children);
