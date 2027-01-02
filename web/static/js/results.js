// The results page. Every number comes from the files in bench/results, through web/results.py.

import { attempt, call, h, skeleton } from "./tools.js";
import { bars, evenly, graphSection as section, graphTabs, numbersTable as table, onPhone, plot } from "./charts.js";

const NAMES = { restart: "Restart", replay: "Replay", auto: "Auto", follow: "Follow", spare: "Warm spare" };
const day = (date) => new Date(date.slice(0, 10)).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
const two = (number) => number.toFixed(2);

export async function showResults(page) {
  const inner = h("div", { class: "inner" }, graphTabs("results"), h("h1", {}, "Measurements"), skeleton());
  page.append(inner);
  const notice = h("p", { class: "notice", role: "alert" });
  let data = null;
  if (!await attempt(notice, async () => { data = await call("GET", "/results"); })) return inner.lastChild.replaceWith(notice);
  const { small, big } = data;
  const at = (method) => small.pauses.find((each) => each.method === method).seconds.at(-1);
  const less = (now, before) => `${Math.round(100 * (1 - now / before))}%`;
  const top = Math.max(...small.speed.split), most = small.speed.talks[small.speed.split.indexOf(top)];
  const ms = (each) => `${each} ms`;
  inner.replaceChildren(graphTabs("results"),
    h("h1", {}, `A pulled plug costs ${two(at("follow"))} seconds instead of ${two(at("restart"))}`),
    h("p", { class: "lead" }, `That is ${less(at("follow"), at("restart"))} less than starting again, and ${less(at("follow"), at("replay"))} less than a replay. ` +
      `In all ${data.runs} checked runs, ${data.wrong === 0 ? "every word was" : `all but ${data.wrong} answers were`} the same as without a pulled plug.`),
    section("The longer the answer, the more it matters", "Seconds that the coordinator needs to notice a killed worker, replace it and bring the new one up to date. The spare had caught up before.",
      pauseChart({ at: small.lengths, pauses: small.pauses, unit: " tokens", tell: (each) => `After ${each} tokens` }), table(["Tokens written", ...small.lengths], small.pauses.map(({ method, seconds }) => [NAMES[method], ...seconds.map((each) => `${two(each)} s`)]))),
    section("It also holds on a slow network", "The same pause when every message needs up to 50 ms longer to arrive. The conversation was 94 tokens long.",
      pauseChart({ at: small.network.delays, pauses: small.network.pauses, unit: " ms", tell: (each) => `With ${each} ms more for every message` }),
      table(["Delay", ...small.network.delays.map(ms)], small.network.pauses.map(({ method, seconds }) => [NAMES[method], ...seconds.map((each) => `${two(each)} s`)]))),
    section("Being prepared is cheap", "What has to be sent for every word, only to keep a spare ready. One way is to copy the notes of the worker. My spare reads the same input as the worker, and that is much smaller.",
      bars([["Copy the notes", small.traffic.spare], ["Read along", small.traffic.follow, true]].map(([name, value, ours]) => ({ name, value, ours, text: `${value.toFixed(1)} KB` })), "Traffic for every word")),
    section("No computer needs room for the whole model", "Memory of the largest program. Split over three laptops, a bigger model fits.",
      memoryChart([["Qwen2.5 0.5B", small.memory], ["Qwen2.5 1.5B", big.memory]])),
    section("Several answers at once are quicker", `With one answer, two of the three workers always wait. With ${most}, they all have work: ${top.toFixed(1)} tokens per second, and the usual library writes ${small.speed.library.toFixed(1)}.`,
      speedChart(small.speed)),
    section("What it costs", null, h("ul", { class: "honest" },
      h("li", {}, `One answer alone is not faster than without splitting: ${small.speed.split[0].toFixed(1)} tokens per second, and ${small.speed.library.toFixed(1)} in one piece.`),
      h("li", {}, `All programs together need more memory: ${small.memory.split.total.toFixed(1)} GB instead of ${small.memory.whole.total.toFixed(1)} GB.`),
      h("li", {}, `With the 1.5B model, ${data.broke_off.big} of ${data.broke_off.big_runs} runs broke off on the test computer. The reason is not known yet.`))),
    section("How it was measured", `On a GitHub test computer with ${data.machine.system}, ${data.machine.real_cores} real cores and ${Math.round(data.machine.ram_gb)} GB of memory, on ${day(data.machine.date)}. ` +
      "The numbers are medians. Your computer will give others, and bench/run.py measures them.",
      h("a", { class: "alone", href: "https://github.com/rishichaturvedi2024-dotcom/pull-the-plug/tree/main/bench", rel: "noopener" }, "See every single run on GitHub")));
}

/** Seconds of pause against something else, one line for each method. */
function pauseChart({ at, pauses, unit, tell }) {
  const most = Math.ceil(2 * Math.max(...pauses.flatMap((each) => each.seconds))) / 2;
  const ends = onPhone() ? 98 : 114, height = 300;
  return plot({
    label: `The pause of each method. ${pauses.map((each) => `${NAMES[each.method]}: ${two(each.seconds.at(-1))} seconds at ${at.at(-1)}${unit}`).join(". ")}`, height, ends,
    across: { place: evenly(0, at.at(-1)), ticks: at.filter((each) => !(onPhone() && each === 5)).map((each) => [each, each === at.at(-1) ? `${each}${unit}` : each]) },
    up: { place: evenly(0, most), ticks: Array.from({ length: most / 0.5 + 1 }, (_, i) => [i / 2, `${i / 2} s`]) },
    draw: (x, y) => {
      // Names that would stand on top of each other move apart.
      const labels = pauses.map((each) => ({ ...each, place: y(each.seconds.at(-1)) })).sort((a, b) => b.place - a.place);
      labels.forEach((each, i) => { if (i && labels[i - 1].place - each.place < 18) each.place = labels[i - 1].place - 18; });
      return labels.toReversed().map(({ method, seconds, place }) => `<g class="${method === "follow" ? "ours" : ""}">
        <path class="line" d="M${seconds.map((time, i) => `${x(at[i])} ${y(time)}`).join("L")}"/>
        ${seconds.map((time, i) => `<circle class="dot" cx="${x(at[i])}" cy="${y(time)}" r="${method === "follow" ? 6 : 4.5}"/>`).join("")}
        <path class="leader" d="M${x(at.at(-1)) + 8} ${y(seconds.at(-1))}L${x(at.at(-1)) + 18} ${place}"/>
        <text x="${x(at.at(-1)) + 22}" y="${place + 5}">${NAMES[method]}</text></g>`).join("");
    },
    points: at.map((each, i) => ({ x: each, text: `${tell(each)}: ${pauses.map((one) => `${NAMES[one.method]} ${two(one.seconds[i])} s`).join(", ")}` })),
    hint: "Point at the chart or tap it to see the seconds.",
  });
}

const memoryChart = (models) => bars(models.flatMap(([name, { whole, split }]) => [[`${name.replace("Qwen2.5 ", "")}, in one piece`, whole.largest], [`${name.replace("Qwen2.5 ", "")}, split in three`, split.largest, true]])
  .map(([name, value, ours]) => ({ name, value, ours, text: `${value.toFixed(1)} GB` })), "Memory of the largest program");

const speedChart = ({ library, talks, split }) => bars([["Library, one by one", library], ...talks.map((count, i) => [count === 1 ? "Split, one answer" : `Split, ${count} at once`, split[i], true])]
  .map(([name, value, ours]) => ({ name, value, ours, text: `${value.toFixed(1)} per s` })), "Tokens per second");
