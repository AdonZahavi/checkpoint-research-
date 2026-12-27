// Tests of the checks themselves. Each test makes one change to a disposable copy of a completed
// campaign (a deleted record, an altered verdict, a missing file) and then runs
// `node tools/make_tables.js --check` on the copy. Every changed copy must be REJECTED, and the
// unchanged copy must be accepted. The campaign folder itself is never touched.
// Most of these changes are the ones the third outside review used to show gaps in the checks.
//   node tools/tamper_tests.js [results/campaign-...]     (default: the newest full campaign)
const fs = require("fs");
const os = require("os");
const path = require("path");
const { spawnSync } = require("child_process");
const root = path.join(__dirname, "..");
const resultsDir = path.join(root, "results");
const newest = () => fs.readdirSync(resultsDir).filter((d) => d.startsWith("campaign-") && fs.existsSync(path.join(resultsDir, d, "COMPLETE"))).sort().map((d) => path.join(resultsDir, d)).at(-1);
const campaign = process.argv[2] ? path.resolve(process.argv[2]) : newest();
if (!campaign || !fs.existsSync(path.join(campaign, "RUN-INFO.txt"))) { console.error("no campaign folder to copy"); process.exit(1); }

const edit = (dir, file, change) => { const p = path.join(dir, file); const j = JSON.parse(fs.readFileSync(p, "utf8")); change(j); fs.writeFileSync(p, JSON.stringify(j)); };
const sameRestart = (r) => r.model === "shared_array" && r.mode === "naive" && r.kill === "after the last save";
const TESTS = [
  ["a targeted-kill report with every kill deleted", (d) => edit(d, "targeted-kills/baseline.json", (j) => { j.records = []; })],
  ["one targeted kill deleted", (d) => edit(d, "targeted-kills/baseline.json", (j) => { j.records.pop(); })],
  ["the same passing restart deleted from both small-test reports", (d) => { for (const w of ["baseline", "fixed"]) edit(d, `pythia-fix-tests/${w}.json`, (j) => { j.restart = j.restart.filter((r) => !sameRestart(r)); }); }],
  ["an expected small-test failure replaced by a restart that did not run as planned, with equal outputs", (d) => edit(d, "pythia-fix-tests/baseline.json", (j) => {
    const r = j.restart.find((r) => r.model === "exit_value" && r.mode === "analyze" && r.kill === "after the last save");
    Object.assign(r, { parts_equal: r.parts_equal.map(() => true), loaded: [], restart_as_planned: false, result_same: true, passed: false }); })],
  ["the Locals crash replaced by another exception type", (d) => edit(d, "pythia-fix-tests/baseline.json", (j) => { j.locals_init.find((r) => r.program === "no_docstring").result = "crashed: OSError: disk"; })],
  ["a normal run that stopped, recorded as the same result", (d) => edit(d, "pythia-fix-tests/fixed.json", (j) => { j.normal_run.find((r) => r.model === "unbound_if" && r.mode === "analyze").result = "same"; })],
  ["the expected ALS failure replaced by a restart that did not run as planned, with equal outputs", (d) => edit(d, "strict-last/baseline.json", (j) => {
    const r = j.records.find((r) => r.model === "als" && r.mode === "analyze");
    Object.assign(r, { parts_equal: [true, true], predictions_equal: true, loaded: [], restart_as_planned: false, result_same: true, passed: false }); })],
  ["a strict-test row deleted", (d) => edit(d, "strict-last/fixed.json", (j) => { j.records.shift(); })],
  ["a strict-test failure that is not expected", (d) => edit(d, "strict-last/fixed.json", (j) => { const r = j.records[0]; r.parts_equal[0] = false; r.result_same = false; r.passed = false; })],
  ["every uninstrumented timing trial of the patched ALS deleted", (d) => edit(d, "als-fixed/als.json", (j) => { j.trials = j.trials.filter((t) => t.mode !== "original"); })],
  ["every repeat-1 trial of the patched ALS deleted", (d) => edit(d, "als-fixed/als.json", (j) => { j.trials = j.trials.filter((t) => t.repeat !== 1); })],
  ["one ALS timing changed without changing the stored summary", (d) => edit(d, "als-baseline/als.json", (j) => { for (const t of j.trials) if (t.dataset === "8192" && t.mode === "naive") t.seconds *= 2; })],
  ["the hard-kill list of the patched ALS emptied", (d) => edit(d, "als-fixed/als-kill.json", (j) => { j.length = 0; })],
  ["an ALS result file from another commit", (d) => edit(d, "als-baseline/als.json", (j) => { j.provenance.source_commit = "0".repeat(40); })],
  ["the HMM check marked failed, with decreasing values", (d) => edit(d, "checks/extra-reference-checks.json", (j) => { j["hmm likelihood"].passed = false; j["hmm likelihood"].values.reverse(); })],
  ["decreasing HMM values with the check still marked passed", (d) => edit(d, "checks/extra-reference-checks.json", (j) => { j["hmm likelihood"].values.reverse(); })],
  ["one reference check deleted", (d) => edit(d, "checks/extra-reference-checks.json", (j) => { delete j["als objective"]; })],
  ["the forest's size counts set to zero and its name checks cleared", (d) => edit(d, "checks/verify-bytes.json", (j) => { Object.assign(j.programs.forest, { runs_measured: 0, stored_trials_compared: 0, saves_compared: 0, saved_names_same: {} }); })],
  ["one newly measured size changed by one byte", (d) => edit(d, "checks/verify-bytes.json", (j) => { j.programs.gmm.new_sizes["2048|29|analyze"][7] += 1; })],
  ["one memory layout of one program deleted from the helper report", (d) => edit(d, "checks/helper-contracts.json", (j) => { delete j["als column-major"]; })],
  ["a helper problem recorded", (d) => edit(d, "checks/helper-contracts.json", (j) => { j["als row-major"].problems = ["columns result shares memory with argument 0"]; })],
  ["the pinned selection report and the run record deleted", (d) => { fs.rmSync(path.join(d, "selections/baseline.json")); fs.rmSync(path.join(d, "RUN-INFO.txt")); }],
  ["the same generated file deleted on both sides", (d) => { for (const w of ["baseline", "fixed"]) fs.rmSync(path.join(d, "selections", w, "tree", "naive.py")); }],
  ["one more generated file made different", (d) => fs.appendFileSync(path.join(d, "selections/fixed/gmm/analyze.py"), "\n# changed\n")],
  ["a run record with uncommitted source", (d) => { const p = path.join(d, "RUN-INFO.txt"); fs.writeFileSync(p, fs.readFileSync(p, "utf8").replace(/^(source [0-9a-f]{40})$/m, "$1 +uncommitted")); }],
];

const scratch = fs.mkdtempSync(path.join(os.tmpdir(), "tamper-tests-"));
const check = (dir) => spawnSync(process.execPath, [path.join(__dirname, "make_tables.js"), "--check", dir], { encoding: "utf8" });
let failures = 0;
const control = path.join(scratch, "unchanged");
fs.cpSync(campaign, control, { recursive: true });
const ok = check(control);
console.log(`${ok.status === 0 ? "ok      " : "PROBLEM "} the unchanged copy is accepted`);
if (ok.status !== 0) { failures++; console.log(ok.stderr.trim().split("\n").slice(0, 4).join("\n")); }
TESTS.forEach(([what, change], i) => {
  const dir = path.join(scratch, "copy-" + i);
  fs.cpSync(campaign, dir, { recursive: true });
  change(dir);
  const result = check(dir);
  // A rejection is the generator's own message; a crash of the generator does not count.
  const rejected = result.status === 1 && result.stderr.startsWith("The campaign is not complete and consistent:");
  if (!rejected) failures++;
  console.log(`${rejected ? "ok      " : "PROBLEM "} ${what}: ${rejected ? "rejected (" + (result.stderr.trim().split("\n")[1] || "").trim().slice(0, 110) + ")" : (result.status === 0 ? "ACCEPTED" : "the check itself crashed: " + result.stderr.trim().split("\n").slice(-1)[0].slice(0, 120))}`);
  fs.rmSync(dir, { recursive: true, force: true });
});
fs.rmSync(scratch, { recursive: true, force: true });
console.log(failures ? `${failures} of ${TESTS.length + 1} tests show a gap in the checks` : `all ${TESTS.length} altered copies were rejected, and the unchanged copy was accepted`);
process.exit(failures ? 1 : 0);
