// The results page. Every number comes from the files in bench/results, through web/results.py.

import { attempt, call, drawing, h, skeleton } from "./tools.js";

const NAMES = { restart: "Restart", replay: "Replay", auto: "Auto", follow: "Follow", spare: "Warm spare" };
const day = (date) => new Date(date.slice(0, 10)).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
const two = (number) => number.toFixed(2);
// A chart shrinks with the screen, and its letters too. So phones get a narrower drawing.
const onPhone = () => matchMedia("(max-width: 760px)").matches;

export async function showResults(page) {
  const inner = h("div", { class: "inner" }, h("h1", {}, "Results"), skeleton());
  page.append(inner);
  const notice = h("p", { class: "notice", role: "alert" });
  let data = null;
  if (!await attempt(notice, async () => { data = await call("GET", "/results"); })) return inner.lastChild.replaceWith(notice);
  const { small, big } = data;
  const at = (method) => small.pauses.find((each) => each.method === method).seconds.at(-1);
  const less = (now, before) => `${Math.round(100 * (1 - now / before))}%`;
  const top = Math.max(...small.speed.split), most = small.speed.talks[small.speed.split.indexOf(top)];
  inner.replaceChildren(
    h("h1", {}, `A pulled plug costs ${two(at("follow"))} seconds instead of ${two(at("restart"))}`),
    h("p", { class: "lead" }, `That is ${less(at("follow"), at("restart"))} less than starting again, and ${less(at("follow"), at("replay"))} less than a replay. ` +
      `In all ${data.runs} checked runs, ${data.wrong === 0 ? "every word was" : `all but ${data.wrong} answers were`} the same as without a pulled plug.`),
    section("The longer the answer, the more it matters", "Seconds that the coordinator needs to notice a killed worker, replace it and bring the new one up to date. The spare had caught up before.",
      pauseChart(small), table(["Tokens written", ...small.lengths], small.pauses.map(({ method, seconds }) => [NAMES[method], ...seconds.map((each) => `${two(each)} s`)]))),
    section("No computer needs room for the whole model", "Memory of the largest program. Split over three laptops, a bigger model fits.",
      memoryChart([["Qwen2.5 0.5B", small.memory], ["Qwen2.5 1.5B", big.memory]])),
    section("Several answers at once are quicker", `With one answer, two of the three workers always wait. With ${most}, they all have work: ${top.toFixed(1)} tokens per second, and the usual library writes ${small.speed.library.toFixed(1)}.`,
      speedChart(small.speed)),
    section("What it costs", null, h("ul", { class: "honest" },
      h("li", {}, `One answer alone is not faster than without splitting: ${small.speed.split[0].toFixed(1)} tokens per second, and ${small.speed.library.toFixed(1)} in one piece.`),
      h("li", {}, `All programs together need more memory: ${small.memory.split.total.toFixed(1)} GB instead of ${small.memory.whole.total.toFixed(1)} GB.`),
      h("li", {}, `Being prepared costs ${small.traffic.follow.toFixed(1)} KB of traffic for every token. Copying the notes of the worker would cost ${small.traffic.spare.toFixed(1)} KB.`),
      h("li", {}, `With the 1.5B model, ${data.broke_off.big} of ${data.broke_off.big_runs} runs broke off on the test computer. The reason is not known yet.`))),
    section("How it was measured", `On a GitHub test computer with ${data.machine.system}, ${data.machine.real_cores} real cores and ${Math.round(data.machine.ram_gb)} GB of memory, on ${day(data.machine.date)}. ` +
      "The numbers are medians. Your computer will give others, and bench/run.py measures them.",
      h("a", { class: "alone", href: "https://github.com/rishichaturvedi2024-dotcom/pull-the-plug/tree/main/bench", rel: "noopener" }, "See every single run on GitHub")));
}

const section = (title, text, ...children) => h("section", { class: "section" }, h("h2", {}, title), text && h("p", {}, text), children);

const table = (head, rows) => h("details", { class: "numbers" }, h("summary", {}, "The numbers as a table"),
  h("table", {}, h("thead", {}, h("tr", {}, head.map((each) => h("th", { scope: "col" }, String(each))))),
    h("tbody", {}, rows.map(([name, ...rest]) => h("tr", {}, h("th", { scope: "row" }, name), rest.map((each) => h("td", {}, each)))))));

function pauseChart({ lengths, pauses }) {
  const [width, left, right, reach] = onPhone() ? [360, 34, 262, 15] : [720, 44, 606, 24];
  const height = 300, bottom = 262;
  const most = Math.ceil(2 * Math.max(...pauses.flatMap((each) => each.seconds))) / 2;
  const x = (tokens) => left + (right - left) * tokens / lengths.at(-1);
  const y = (time) => bottom - (bottom - 14) * time / most;
  const ticks = Array.from({ length: Math.floor(most / 0.5) + 1 }, (_, i) => i / 2);
  // Names that would stand on top of each other move apart.
  const labels = pauses.map((each) => ({ ...each, at: y(each.seconds.at(-1)) })).sort((a, b) => b.at - a.at);
  labels.forEach((each, i) => { if (i && labels[i - 1].at - each.at < 18) each.at = labels[i - 1].at - 18; });
  const chart = drawing(`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Line chart of the pause against the length of the answer">
    ${ticks.map((time) => `<path class="grid" d="M${left} ${y(time)}H${right}"/><text class="axis" x="${left - 8}" y="${y(time) + 5}" text-anchor="end">${time}</text>`).join("")}
    ${lengths.map((tokens) => `<text class="axis" x="${x(tokens)}" y="${bottom + 22}" text-anchor="middle">${tokens}${tokens === lengths.at(-1) ? " tokens" : ""}</text>`).join("")}
    <path class="probe"/>
    ${labels.toReversed().map(({ method, seconds, at }) => `<g class="${method === "follow" ? "ours" : ""}">
      <path class="line" d="M${seconds.map((time, i) => `${x(lengths[i])} ${y(time)}`).join("L")}"/>
      ${seconds.map((time, i) => `<circle class="dot" cx="${x(lengths[i])}" cy="${y(time)}" r="${method === "follow" ? 6 : 4.5}"/>`).join("")}
      <text x="${right + 14}" y="${at + 5}">${NAMES[method]}</text></g>`).join("")}
    ${lengths.map((tokens, i) => `<rect class="hit" data-i="${i}" x="${x(tokens) - reach}" y="0" width="${2 * reach}" height="${bottom}"/>`).join("")}</svg>`);
  const values = h("p", { class: "chart-values" }, "Point at the chart or tap it to see the seconds.");
  for (const hit of chart.querySelectorAll(".hit")) {
    hit.onpointerenter = () => {
      const i = Number(hit.dataset.i);
      const probe = chart.querySelector(".probe");
      probe.setAttribute("d", `M${x(lengths[i])} 8V${bottom}`);
      probe.style.opacity = 1;
      values.textContent = `After ${lengths[i]} tokens: ${pauses.map((each) => `${NAMES[each.method]} ${two(each.seconds[i])} s`).join(", ")}`;
    };
  }
  return h("figure", { class: "chart" }, chart, values);
}

function bars(rows, most, unit) {
  // On phones the name stands above its bar.
  const [width, left, right, step, down] = onPhone() ? [360, 0, 270, 58, 24] : [720, 196, 640, 36, 0];
  return h("figure", { class: "chart" }, drawing(`<svg viewBox="0 0 ${width} ${rows.length * step + 4}" role="img" aria-label="${rows.map((row) => `${row.name}: ${row.value.toFixed(1)} ${unit}`).join(". ")}">
    ${rows.map((row, i) => `<text x="0" y="${i * step + (down ? 18 : 22)}">${row.name}</text>
      <rect class="bar ${row.ours ? "ours" : ""}" x="${left}" y="${i * step + 4 + down}" width="${(right - left) * row.value / most}" height="25" rx="3"/>
      <text x="${left + (right - left) * row.value / most + 10}" y="${i * step + 22 + down}">${row.value.toFixed(1)} ${unit}</text>`).join("")}</svg>`));
}

const memoryChart = (models) => bars(models.flatMap(([name, { whole, split }]) => [
  { name: `${name.replace("Qwen2.5 ", "")}, in one piece`, value: whole.largest }, { name: `${name.replace("Qwen2.5 ", "")}, split in three`, value: split.largest, ours: true }]),
  Math.max(...models.map(([, each]) => each.whole.largest)), "GB");

const speedChart = ({ library, talks, split }) => bars([{ name: "Library, one by one", value: library },
  ...talks.map((count, i) => ({ name: count === 1 ? "Split, one answer" : `Split, ${count} at once`, value: split[i], ours: true }))], Math.max(library, ...split), "per s");
