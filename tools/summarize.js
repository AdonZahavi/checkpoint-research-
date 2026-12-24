// Table numbers for one model from model-lab/output/<model>.json, <model>-kill.json and,
// if present, <model>-every-step.json.   Usage: node tools/summarize.js tree
const fs = require("fs");
const model = process.argv[2];
const dir = __dirname + "/../model-lab/output/";
const j = JSON.parse(fs.readFileSync(dir + model + ".json"));
const kill = JSON.parse(fs.readFileSync(dir + model + "-kill.json"));
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const modes = [...new Set(j.trials.map((t) => t.mode))].filter((m) => m !== "original");

console.log("selected:", JSON.stringify(j.selected));
const big = "8192";
const trials = j.trials.filter((t) => t.dataset === big);
const one = (seed, mode) => trials.find((t) => t.seed === seed && t.mode === mode && t.repeat === 0);
for (const mode of modes) {
  const ruleA = mean(one(11, mode).bytes.slice(1, -2));
  const ruleC = mean([11, 29, 47].map((s) => mean(one(s, mode).bytes.slice(1, -2))));
  const ruleB = mean(trials.filter((t) => t.mode === mode).map((t) => mean(t.bytes)));
  // While the tree is still growing: the saves up to the node count (rule A otherwise).
  const nodes = j.quality.find((q) => q.dataset === big && q.seed === 11).nodes;
  const growing = nodes ? mean(one(11, mode).bytes.slice(1, nodes)) : NaN;
  console.log(mode.padEnd(8), "bytes rule A", ruleA.toFixed(1), "| B", ruleB.toFixed(1), "| C", ruleC.toFixed(1),
    "| while growing (saves 2.." + nodes + ")", growing.toFixed(1));
}
for (const s of j.summary) {
  console.log("dataset", s.dataset, "train rows", s.train_rows, "median ms",
    JSON.stringify(Object.fromEntries(Object.entries(s.median_ms).map(([k, v]) => [k, +v.toFixed(1)]))),
    "paired analyze/naive", s.paired_time_ratio_median.toFixed(4),
    "IQR", s.paired_time_ratio_quartiles.map((q) => q.toFixed(3)).join("-"));
}
const byMode = {};
for (const r of j.recovery) byMode[r.mode] = (byMode[r.mode] || 0) + 1;
for (const r of kill) byMode[r.mode + " kill"] = (byMode[r.mode + " kill"] || 0) + 1;
console.log("recovery passed", JSON.stringify(byMode), "total", j.recovery.length + kill.length);
if (fs.existsSync(dir + model + "-every-step.json")) {
  const e = JSON.parse(fs.readFileSync(dir + model + "-every-step.json"));
  console.log("every-step recovery passed", JSON.stringify(e.passed));
}
