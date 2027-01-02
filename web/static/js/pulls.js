// "Your plugs": every plug that was ever pulled in this app, from the diary on this computer.

import { attempt, call, h, many, skeleton, workerName } from "./tools.js";
import { bars, evenly, graphSection, graphTabs, inMs, middle, numbersTable, plot, roundTicks } from "./charts.js";

const SECONDS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000];

export async function showPulls(page) {
  const inner = h("div", { class: "inner" }, graphTabs("pulls"), h("h1", {}, "Your plugs"), skeleton());
  page.append(inner);
  const notice = h("p", { class: "notice", role: "alert" });
  let all = [];
  if (!await attempt(notice, async () => { all = await call("GET", "/pulls"); })) return inner.lastChild.replaceWith(notice);
  if (!all.length) return inner.lastChild.replaceWith(h("div", { class: "empty" }, h("h2", {}, "No plug pulled yet"),
    h("p", {}, "Ask something, pull a plug while the answer comes, and it will be a dot in a graph here."), h("a", { class: "button", href: "#/chat" }, "Start a chat")));
  const warm = all.filter(isWarm), cold = all.filter((pull) => !isWarm(pull));
  const half = (some) => inMs(1000 * middle(some.map((pull) => pull.seconds)));
  inner.replaceChildren(graphTabs("pulls"), h("h1", {}, `${many(all.length, "pulled plug")}, and the answers went on`),
    h("p", { class: "lead" }, [warm.length && `The middle pause was ${half(warm)} with a spare that had read along.`,
      cold.length && `${warm.length ? "It" : "The middle pause"} was ${half(cold)} with a worker that knew nothing.`].filter(Boolean).join(" ")),
    graphSection("What it depends on", "Each dot is one pulled plug. The more the new worker has to read again, the longer you wait. Each line up means about three times as long.",
      h("ul", { class: "legend" }, h("li", {}, h("i", { class: "spare round" }), "a spare that had read along"), h("li", {}, h("i", { class: "t1 round" }), "a worker that knew nothing")),
      dots(all), numbersTable(["Worker", "Read again", "Pause"], all.slice(-30).reverse().map((pull) => [workerName(pull.stage), many(pull.replayed, "token"), inMs(1000 * pull.seconds)]))),
    graphSection("Worker by worker", "The middle pause of each worker: half were shorter, half were longer.", bars(
      [...new Set(all.map((pull) => pull.stage))].sort().map((stage) => {
        const some = all.filter((pull) => pull.stage === stage).map((pull) => pull.seconds);
        return { name: `${workerName(stage)}, ${many(some.length, "pull")}`, value: middle(some), text: inMs(1000 * middle(some)), ours: true };
      }), "The middle pause of each worker")));
}

// "replay" and "restart" mean that the new worker began with nothing.
const isWarm = (pull) => !["replay", "restart"].includes(pull.method);

function dots(all) {
  const times = all.map((pull) => pull.seconds);
  const low = SECONDS.findLast((each) => each <= Math.min(...times)) ?? SECONDS[0], high = SECONDS.find((each) => each >= Math.max(...times)) ?? SECONDS.at(-1);
  const most = Math.max(20, ...all.map((pull) => pull.replayed));
  const place = (time) => Math.log(Math.max(time, low) / low) / (Math.log(high / low) || 1);
  return plot({
    label: "Every pulled plug: how much had to be read again, and how long the pause was",
    across: { place: evenly(0, most * 1.03), ticks: roundTicks(most).map((each, i, every) => [each, i === every.length - 1 ? `${each} tokens` : each]) }, ends: 34,
    up: { place, ticks: SECONDS.filter((each) => each >= low && each <= high).map((each) => [each, `${each} s`]) }, left: 58,
    draw: (x, y) => all.map((pull) => `<circle class="pull-dot ${isWarm(pull) ? "warm" : ""}" cx="${x(pull.replayed)}" cy="${y(pull.seconds)}" r="6"/>`).join(""),
    points: [...all].sort((a, b) => a.replayed - b.replayed).map((pull) => ({ x: pull.replayed, text: `${workerName(pull.stage)}: ${many(pull.replayed, "token")} read again, ${inMs(1000 * pull.seconds)} pause` })),
    hint: "Point at a dot or tap it to see its numbers.",
  });
}
