// Builds RESULTS.md from the saved result files only (no number is typed by hand).
//   node tools/make_tables.js [results/campaign-...]      write RESULTS.md (default: the newest full campaign)
//   node tools/make_tables.js --check <campaign folder>   only validate a full campaign; write nothing
//   node tools/make_tables.js --check-quick <folder>      the same for a quick campaign (no ALS measurements)
// Sources: model-lab/output/<model>.json and -kill.json (the measured campaigns), and one
// follow-up campaign folder written by ./run_campaign.sh.
//
// Before anything is written, every file is checked against tools/expected_cases.json: each
// expected program, mode, seed, repeat, kill point and test case must be present exactly once,
// and every verdict and summary is computed again here from the recorded fields. The flags and
// summary texts that the check scripts wrote ("as_expected", "passed", "summary") are compared
// with that, never trusted on their own.
const fs = require("fs");
const path = require("path");
const root = path.join(__dirname, "..");
const out = path.join(root, "model-lab", "output");
const read = (p) => JSON.parse(fs.readFileSync(p, "utf8"));
const E = read(path.join(__dirname, "expected_cases.json"));
const PINNED = "7105170f6c35fb14ce2ec9806160c1ecb4b1c102";
const problems = [];
const need = (ok, message) => { if (!ok) problems.push(message); return !!ok; };

const argv = process.argv.slice(2);
const checkOnly = argv[0] === "--check" || argv[0] === "--check-quick";
const quick = argv[0] === "--check-quick";
const folderArg = checkOnly ? argv[1] : argv[0];
const isFull = (dir) => fs.existsSync(path.join(dir, "COMPLETE"));
const resultsDir = path.join(root, "results");
const campaigns = fs.existsSync(resultsDir)
  ? fs.readdirSync(resultsDir).filter((d) => d.startsWith("campaign-")).map((d) => path.join(resultsDir, d)).filter(isFull).sort() : [];
const campaign = folderArg ? path.resolve(folderArg) : campaigns.at(-1);
if (!campaign || !fs.existsSync(campaign) || (!checkOnly && !isFull(campaign))) {
  console.error("RESULTS.md needs a full, completed campaign (./run_campaign.sh without 'quick'). Nothing written.");
  process.exit(1);
}
const inCampaign = (...p) => {
  const file = path.join(campaign, ...p);
  return need(fs.existsSync(file), "missing " + p.join("/")) ? read(file) : null;
};

const MODELS = E.programs;
const NAMES = { forest: "Random forest", gmm: "Gaussian mixture (GMM)", mlp: "Small neural network (MLP)",
  tree: "Decision tree, stored rows", tree_routed: "Decision tree, rows routed again", bayes: "Naive Bayes",
  logistic: "Logistic regression", poly: "Polynomial regression", als: "Matrix factorization (ALS)",
  hmm: "Hidden Markov model (HMM)", lora: "LoRA adapters on one attention block", dqn: "Deep Q-network (DQN)" };
const SOURCE = { forest: "Or", gmm: "Or", mlp: "Or" };
const UNIT = { als: "users", hmm: "sequences", lora: "sequences" };
const DATASETS = E.datasets;
const SEEDS = E.seeds;
const MODE = { analyze: "Pythia", naive: "Locals", ideal: "hand-packed" };
const modesOf = (model) => ["analyze", "naive", ...(E.hand_packed.includes(model) ? ["ideal"] : [])];
const repeatsOf = (model) => E.timed_repeats[model] || E.timed_repeats.default;
const key = (...p) => p.join("|");
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const allTrue = (a) => Array.isArray(a) && a.length > 0 && a.every((x) => x === true);
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const sorted = (a) => [...a].sort((x, y) => x - y);
const median = (a) => { const s = sorted(a), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
const quantile = (a, q) => { const s = sorted(a), pos = (s.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos); return s[lo] + (s[hi] - s[lo]) * (pos - lo); };
const close = (a, b) => typeof a === "number" && typeof b === "number" && Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a), Math.abs(b));
const int = (x) => Math.round(x).toLocaleString("en-US");
// Enough decimals that 99.97% does not show as 100.0% and 0.01% not as 0.0%.
const pct = (x) => (100 * x).toFixed(x > 0.9995 ? 3 : x > 0.995 || x < 0.01 ? 2 : 1) + "%";
const fixed = (x, d = 3) => x.toFixed(d);
const ratioText = (s) => `${fixed(s.ratio)} (${s.quartiles.map((q) => fixed(q)).join("–")})`;
const sortedObject = (o) => Object.fromEntries(Object.entries(o).sort());

// The cases that were seen must be exactly the planned ones, each once.
function exactlyOnce(seen, planned, what) {
  const count = new Map();
  for (const s of seen) count.set(s, (count.get(s) || 0) + 1);
  const plannedSet = new Set(planned);
  const missing = planned.filter((p) => !count.has(p));
  const extra = [...count.keys()].filter((s) => !plannedSet.has(s));
  const twice = [...count].filter(([, n]) => n > 1).map(([s]) => s);
  const show = (a) => JSON.stringify(a.slice(0, 4)) + (a.length > 4 ? ` and ${a.length - 4} more` : "");
  return need(!missing.length && !extra.length && !twice.length && plannedSet.size === planned.length,
    `${what}: missing ${show(missing)}, not planned ${show(extra)}, more than once ${show(twice)}`);
}
const sameSet = (seen, wanted, what) => need(same([...seen].sort(), [...wanted].sort()), `${what}: ${JSON.stringify([...seen].sort())}, expected ${JSON.stringify([...wanted].sort())}`);

// ---- the run record of the campaign
const info = fs.existsSync(path.join(campaign, "RUN-INFO.txt")) ? fs.readFileSync(path.join(campaign, "RUN-INFO.txt"), "utf8").split(/\r?\n/) : [];
const field = (name) => (info.find((l) => l.startsWith(name + " ")) || "").slice(name.length + 1);
const RUN = { image: (field("image").match(/sha256:[0-9a-f]{64}$/) || [null])[0], commit: field("source"), mode: field("mode"), start: field("start"), end: field("end") };
need(RUN.image, "RUN-INFO.txt: no image id");
need(/^[0-9a-f]{40}$/.test(RUN.commit), `RUN-INFO.txt: the source is not one committed revision ("${RUN.commit}")`);
need(RUN.mode === (quick ? "quick" : "full"), `RUN-INFO.txt: mode "${RUN.mode}"`);
need(RUN.start && RUN.end, "RUN-INFO.txt: no start or end time");

// ---- one result file of model-lab/bench.py: every trial and scenario, and the summary recomputed
function summaryOf(j, model, dataset) {
  const rows = j.trials.filter((t) => t.dataset === dataset);
  const median_ms = {};
  for (const m of ["original", ...modesOf(model)]) median_ms[m] = 1000 * median(rows.filter((t) => t.mode === m).map((t) => t.seconds));
  const seconds = new Map(rows.map((t) => [key(t.seed, t.repeat, t.mode), t.seconds]));
  const ratios = [];
  for (const s of SEEDS) for (let r = 0; r < repeatsOf(model); r++) ratios.push(seconds.get(key(s, r, "analyze")) / seconds.get(key(s, r, "naive")));
  return { median_ms, ratio: median(ratios), quartiles: [quantile(ratios, 0.25), quantile(ratios, 0.75)], train_rows: rows.length ? rows[0].train_rows : null };
}
function validateBench(name, model, j, kill, fromThisCampaign) {
  const steps = E.steps[model], modes = modesOf(model);
  if (!need(j && kill, `${name}: result files missing`)) return;
  need(j.model === model && j.steps === steps && j.pythia === PINNED, `${name}: wrong program, number of updates or Pythia revision`);
  const grid = [];
  for (const d of DATASETS) for (const s of SEEDS) for (const m of ["original", ...modes]) for (let r = 0; r < repeatsOf(model); r++) grid.push(key(d, s, m, r));
  exactlyOnce(j.trials.map((t) => key(t.dataset, t.seed, t.mode, t.repeat)), grid, `${name}: timed trials`);
  need(j.trials.every((t) => typeof t.seconds === "number" && t.seconds > 0 && Array.isArray(t.bytes) && t.bytes.length === (t.mode === "original" ? 0 : steps)),
    `${name}: a trial without a time, or without one size per save`);
  for (const d of DATASETS) {
    const mine = summaryOf(j, model, d), stored = (j.summary || []).find((s) => s.dataset === d);
    need(stored && ["original", ...modes].every((m) => close(stored.median_ms[m], mine.median_ms[m])) && close(stored.paired_time_ratio_median, mine.ratio)
      && close(stored.paired_time_ratio_quartiles[0], mine.quartiles[0]) && close(stored.paired_time_ratio_quartiles[1], mine.quartiles[1]),
      `${name}: the stored summary for ${d} does not follow from the trials`);
  }
  const half = Math.floor(steps / 2);
  const scheduled = [];
  for (const d of ["2048", "real"]) for (const s of SEEDS) for (const m of modes) for (const stops of [[0], [half], [steps - 1], [2, half]]) scheduled.push(key(d, s, m, JSON.stringify(stops)));
  const scenario = (r) => key(r.dataset, r.seed, r.mode, JSON.stringify(r.durable_updates_at_interrupt));
  exactlyOnce((j.recovery || []).map(scenario), scheduled, `${name}: scheduled interruptions`);
  exactlyOnce(kill.map(scenario), modes.map((m) => key("real", SEEDS[0], m, JSON.stringify([half]))), `${name}: hard kills`);
  need(modes.every((m) => j.recovery.filter((r) => r.mode === m).length === E.recovery_scenarios.scheduled_per_mode && kill.filter((r) => r.mode === m).length === E.recovery_scenarios.hard_kills_per_mode),
    `${name}: not ${E.recovery_scenarios.scheduled_per_mode} scheduled interruptions and ${E.recovery_scenarios.hard_kills_per_mode} hard kill per mode`);
  need([...j.recovery, ...kill].every((r) => Array.isArray(r.attempts) && r.attempts.length >= 2 && r.attempts.at(-1).last === steps - 1), `${name}: a scenario did not run to the last update`);
  if (fromThisCampaign) {
    need(j.provenance && j.provenance.source_commit === RUN.commit && j.provenance.image_id === RUN.image,
      `${name}: its fingerprints do not name this campaign's commit and image`);
  }
}
const DATA = {};
for (const m of MODELS) if (m !== "als") DATA[m] = { j: read(path.join(out, m + ".json")), kill: read(path.join(out, m + "-kill.json")) };
const ALS_ROWS = quick ? [] : ["als:baseline", "als:fixed"];
for (const k of ALS_ROWS) DATA[k] = { j: inCampaign("als-" + k.split(":")[1], "als.json"), kill: inCampaign("als-" + k.split(":")[1], "als-kill.json") };
const ROWS = [...MODELS.filter((m) => m !== "als"), ...ALS_ROWS];
const modelOf = (k) => k.split(":")[0];
const short = (k) => (k === "als:fixed" ? "ALS, patched Pythia" : k === "als:baseline" ? "ALS, pinned Pythia" : NAMES[k]);
for (const k of ROWS) validateBench(k, modelOf(k), DATA[k].j, DATA[k].kill, k.startsWith("als:"));

// ---- strict test of a crash after the last save
function restartFacts(r, steps, savedAt, last) {
  const rest = [];
  for (let i = savedAt + 1; i < steps; i++) rest.push(i);
  const asPlanned = r.stop_exit_code === -9 && r.saved_index === savedAt && r.iterator_exhausted === last && r.size_log_entries === savedAt + 1
    && r.size_log_last === r.final_snapshot_bytes && same(r.loaded, [savedAt]) && same(r.updates_after_restart, rest) && r.recovered_message === true;
  return { asPlanned, structure: r.container_same === true && r.parts_same_length === true, partsSame: allTrue(r.parts_equal) };
}
function validateStrict(s, label) {
  if (!s) return { passed: 0, total: 0 };
  need(s.label === label && s.dataset === E.strict_last.dataset && s.seed === E.strict_last.seed && s.complete === true, `strict-last ${label}: not the complete planned run`);
  exactlyOnce(s.records.map((r) => key(r.model, r.mode)), MODELS.flatMap((m) => modesOf(m).map((mode) => key(m, mode))), `strict-last ${label}`);
  const differs = [];
  for (const r of s.records) {
    const f = restartFacts(r, E.steps[r.model], E.steps[r.model] - 1, true);
    need(f.asPlanned && r.restart_as_planned === true, `strict-last ${label}: the restart of ${r.model}/${r.mode} did not run as planned`);
    const resultSame = f.structure && f.partsSame && r.predictions_equal === true;
    need(resultSame === (r.result_same === true) && (f.asPlanned && resultSame) === (r.passed === true), `strict-last ${label}: the flags of ${r.model}/${r.mode} do not follow from its fields`);
    if (!resultSame) differs.push(key(r.model, r.mode));
  }
  sameSet(differs, E.strict_last.result_differs[label].map((p) => key(...p)), `strict-last ${label}: cases with a different result`);
  return { passed: s.records.length - differs.length, total: s.records.length };
}
const strictBase = inCampaign("strict-last", "baseline.json");
const strictFixed = inCampaign("strict-last", "fixed.json");
const STRICT = { baseline: validateStrict(strictBase, "baseline"), fixed: validateStrict(strictFixed, "fixed") };

// ---- targeted kills
const tk = inCampaign("targeted-kills", "baseline.json");
const T = E.targeted_kills;
if (tk) {
  const planned = [];
  for (const m of T.tree_programs) for (const p of T.tree_plans) for (const mode of T.tree_modes) for (const k of p.kill_before) planned.push(key(m, p.dataset, p.seed, mode, k));
  for (const p of T.dqn_plans) for (const mode of T.dqn_modes) for (const k of p.kill_before) planned.push(key("dqn", p.dataset, p.seed, mode, k));
  need(planned.length === T.total, "targeted kills: the expected list does not have its stated total");
  exactlyOnce(tk.records.map((r) => key(r.model, r.dataset, r.seed, r.mode, r.kill_before)), planned, "targeted kills");
  for (const r of tk.records) {
    const ok = r.recovered === true && r.reran_from === r.kill_before && r.reran_count === E.steps[r.model] - r.kill_before && r.container_same === true
      && allTrue(r.parts_equal) && r.predictions_equal === true && r.passed === true;
    const plan = T.tree_plans.find((p) => p.dataset === r.dataset && p.seed === r.seed);
    need(ok && (r.model === "dqn" || (plan && r.active_updates === plan.active_updates)), `targeted kill ${key(r.model, r.dataset, r.seed, r.mode, r.kill_before)} did not pass as planned`);
  }
}

// ---- small test programs for the fixes
const F = E.fix_tests;
const [FIRST, LAST] = F.kills;
const fixPlanned = (label) => Object.entries(F.programs).flatMap(([name, steps]) => F.modes.flatMap((mode) =>
  F.normal_run_not_same[label][key(name, mode)] ? [] : (steps >= 2 ? [FIRST, LAST] : [LAST]).map((kill) => key(name, mode, kill))));
function validateFixTests(f, label) {
  if (!f) return;
  need(f.label === label, `fix tests ${label}: wrong label`);
  exactlyOnce((f.normal_run || []).map((r) => key(r.model, r.mode)), Object.keys(F.programs).flatMap((n) => F.modes.map((m) => key(n, m))), `fix tests ${label}: normal runs`);
  const notSame = {};
  for (const r of f.normal_run || []) {
    if (r.result !== "same") notSame[key(r.model, r.mode)] = r.result;
    else need(r.saves === F.programs[r.model] && r.updates === F.programs[r.model] && same(r.loaded, []), `fix tests ${label}: the normal run of ${r.model}/${r.mode} did not save once per update`);
  }
  need(same(sortedObject(notSame), sortedObject(F.normal_run_not_same[label])), `fix tests ${label}: normal runs that are not the same: ${JSON.stringify(notSame)}`);
  exactlyOnce(f.restart.map((r) => key(r.model, r.mode, r.kill)), fixPlanned(label), `fix tests ${label}: restarts`);
  const differs = [];
  for (const r of f.restart) {
    const steps = F.programs[r.model];
    const facts = restartFacts(r, steps, r.kill === LAST ? steps - 1 : 0, r.kill === LAST);
    need(facts.asPlanned && r.restart_as_planned === true, `fix tests ${label}: the restart of ${key(r.model, r.mode, r.kill)} did not run as planned`);
    const resultSame = facts.structure && facts.partsSame && r.predictions_equal !== false;
    need(resultSame === (r.result_same === true), `fix tests ${label}: the flags of ${key(r.model, r.mode, r.kill)} do not follow from its fields`);
    if (!resultSame) differs.push(key(r.model, r.mode, r.kill));
  }
  sameSet(differs, F.result_differs[label].map((p) => key(...p)), `fix tests ${label}: cases with a different result`);
  const locals = Object.fromEntries(f.locals_init.map((r) => [r.program, r.result.split(": ").slice(0, 2).join(": ")]));
  need(f.locals_init.length === Object.keys(F.locals_init[label]).length && same(sortedObject(locals), sortedObject(F.locals_init[label])), `fix tests ${label}: Locals tests ${JSON.stringify(locals)}`);
}
const fixTests = { baseline: inCampaign("pythia-fix-tests", "baseline.json"), fixed: inCampaign("pythia-fix-tests", "fixed.json") };
validateFixTests(fixTests.baseline, "baseline");
validateFixTests(fixTests.fixed, "fixed");

// ---- generated files of the pinned and the patched Pythia, compared here byte for byte
const S = E.selections;
const SELECTION_PROGRAMS = [...MODELS, ...S.upstream.map((u) => "upstream/" + u)];
const SELECTION_FILES = SELECTION_PROGRAMS.flatMap((n) => ["analyze", "naive"].filter((mode) => !(mode === "analyze" && S.cannot_analyse[n])).map((mode) => `${n}/${mode}.py`));
need(SELECTION_FILES.length === S.files, "selections: the expected list does not have its stated number of files");
function listFiles(dir, base = dir) {
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? listFiles(path.join(dir, e.name), base)
    : e.name.endsWith(".py") ? [path.relative(base, path.join(dir, e.name)).replace(/\\/g, "/")] : []));
}
for (const label of ["baseline", "fixed"]) {
  sameSet(listFiles(path.join(campaign, "selections", label)), SELECTION_FILES, `selections ${label}: generated files`);
  const names = inCampaign("selections", label + ".json");
  if (names) {
    sameSet(Object.keys(names), SELECTION_PROGRAMS, `selections ${label}: programs`);
    for (const n of SELECTION_PROGRAMS) {
      const e = names[n] || {};
      need(e.naive && Array.isArray(e.naive.saves), `selections ${label}: no Locals names for ${n}`);
      if (S.cannot_analyse[n]) need(e.analyze && typeof e.analyze.error === "string" && e.analyze.error.startsWith(S.cannot_analyse[n]), `selections ${label}: ${n} did not fail with the known error`);
      else need(e.analyze && Array.isArray(e.analyze.saves), `selections ${label}: no Pythia names for ${n}`);
    }
  }
}
const bytesOf = (label, f) => { const p = path.join(campaign, "selections", label, f); return fs.existsSync(p) ? fs.readFileSync(p) : null; };
const DIFFERENT = SELECTION_FILES.filter((f) => { const a = bytesOf("baseline", f), b = bytesOf("fixed", f); return !a || !b || !a.equals(b); });
sameSet(DIFFERENT, S.different_with_patch, "selections: files that differ between the pinned and the patched Pythia");
const comparison = inCampaign("selections", "comparison.json");
need(comparison && comparison.pairs === S.files && comparison.identical === S.files - DIFFERENT.length && same([...comparison.different].sort(), [...DIFFERENT].sort()),
  "selections/comparison.json does not agree with the generated files");

// ---- helper promises
const helpers = inCampaign("checks", "helper-contracts.json");
const H = E.helper_contracts;
const HELPER = { all: new Set(), called: new Set(), calls: 0 };
if (helpers) {
  const runs = MODELS.flatMap((m) => H.layouts.map((l) => `${m} ${l}`));
  sameSet(Object.keys(helpers).filter((k) => / (row|column)-major$/.test(k)), runs, "helper promises: program-layout runs");
  for (const run of runs) {
    const r = helpers[run];
    if (!need(r && same(r.problems, []) && r.calls && Object.keys(r.calls).length > 0, `helper promises: ${run} missing, empty or with problems`)) continue;
    for (const [name, n] of Object.entries(r.calls)) {
      const id = run.split(" ")[0] + "." + name;
      HELPER.all.add(id);
      if (n > 0) HELPER.called.add(id);
      HELPER.calls += n;
    }
  }
  HELPER.never = [...HELPER.all].filter((h) => !HELPER.called.has(h)).sort();
  need(HELPER.all.size === H.helpers, `helper promises: ${HELPER.all.size} helpers, expected ${H.helpers}`);
  sameSet(HELPER.never, H.never_called, "helper promises: helpers never called");
}

// ---- extra model checks, verdicts recomputed from the recorded numbers
const extra = inCampaign("checks", "extra-reference-checks.json");
if (extra) {
  sameSet(Object.keys(extra).filter((k) => !["summary", "as_expected"].includes(k)), E.extra_reference_checks, "extra model checks");
  const g = (k) => extra[k] || {};
  need(g("poly features").passed === true && g("poly features").max_difference_vs_sklearn <= 1e-12 && same(g("poly features").hand_row, [[2, 3, 4, 6, 9]]), "extra model checks: polynomial features");
  for (const k of ["logistic update 21", "poly update 21", "lora update 6"]) need(g(k).passed === true && g(k).relative_error < 1e-5, `extra model checks: ${k}`);
  const steps = (v) => v.slice(1).map((x, i) => x - v[i]);
  const hmm = g("hmm likelihood").values || [], als = g("als objective").values || [];
  need(g("hmm likelihood").passed === true && hmm.length === 16 && Math.min(...steps(hmm)) >= -1e-9 * Math.abs(hmm[0]), "extra model checks: the HMM likelihood decreased, or values are missing");
  need(g("als objective").passed === true && als.length === 15 && Math.max(...steps(als)) <= 1e-9 * als[0], "extra model checks: the ALS objective increased, or values are missing");
}

// ---- stored checkpoint sizes measured again: replayed here from the new size lists in the report
const sizesAgain = inCampaign("checks", "verify-bytes.json");
const AGAIN = { runs: 0, trials: 0, saves: 0 };
if (sizesAgain) {
  need(sizesAgain.complete === true, "verify-bytes: not all programs");
  for (const m of MODELS) {
    const p = sizesAgain.programs[m], modes = modesOf(m), cells = DATASETS.length * SEEDS.length * modes.length;
    if (!need(p && p.new_sizes, `verify-bytes: ${m} missing`)) continue;
    exactlyOnce(Object.keys(p.new_sizes), DATASETS.flatMap((d) => SEEDS.flatMap((s) => modes.map((mode) => key(d, s, mode)))), `verify-bytes ${m}: new measurements`);
    const stored = read(path.join(out, m + ".json")).trials.filter((t) => t.mode !== "original");
    let saves = 0;
    const equal = stored.every((t) => { saves += t.bytes.length; return same(p.new_sizes[key(t.dataset, t.seed, t.mode)], t.bytes); });
    need(equal && stored.length === cells * repeatsOf(m) && saves === stored.length * E.steps[m], `verify-bytes ${m}: a stored size list differs from the new measurement, or trials are missing`);
    need(p.runs_measured === cells && p.stored_trials_compared === stored.length && p.saves_compared === saves && same(p.stored_trials_different, []) && p.stored_trials_problem == null
      && p.saved_names_same && p.saved_names_same.analyze === true && p.saved_names_same.naive === true, `verify-bytes ${m}: the report's own counts or name checks do not agree`);
    AGAIN.runs += cells; AGAIN.trials += stored.length; AGAIN.saves += saves;
  }
}

if (problems.length) {
  console.error((checkOnly ? "The campaign is not complete and consistent:\n  " : "RESULTS.md not written:\n  ") + problems.join("\n  "));
  process.exit(1);
}
if (checkOnly) {
  console.log(`checked ${path.relative(root, campaign).replace(/\\/g, "/")}: every expected case is present once and every verdict follows from the recorded fields`);
  process.exit(0);
}

function bytesRules(j, dataset, mode) {
  const trials = j.trials.filter((t) => t.dataset === dataset && t.mode === mode);
  const one = (seed) => trials.find((t) => t.seed === seed && t.repeat === 0);
  return {
    A: mean(one(11).bytes.slice(1, -2)),
    B: mean(trials.map((t) => mean(t.bytes))),
    C: mean(SEEDS.map((s) => mean(one(s).bytes.slice(1, -2)))),
    total: one(11).bytes.reduce((x, y) => x + y, 0),
    last: one(11).bytes.at(-1),
  };
}

function recoveryCounts(k) {
  // A scenario is one interruption schedule. "Loaded" = some restart restored a snapshot.
  // "With work left" = it restored before the last update that changes the model
  // (for the trees: before the tree was complete, i.e. at an update below the node count).
  const { j, kill } = DATA[k];
  const nodes = (r) => { const q = j.quality.find((q) => q.dataset === r.dataset && q.seed === r.seed); return q && q.nodes; };
  let scenarios = 0, loaded = 0, useful = 0, finished = 0;
  for (const r of [...j.recovery, ...kill]) {
    if (r.mode === "ideal") continue;
    scenarios++;
    if (r.attempts.at(-1).last === j.steps - 1) finished++;
    const restored = r.attempts.filter((a) => a.restored);
    if (restored.length) loaded++;
    const active = nodes(r) || j.steps;
    if (restored.some((a) => a.first < active)) useful++;
  }
  return { scenarios, loaded, useful, finished };
}

const lines = [];
const say = (s = "") => lines.push(s);
say("# Results, all twelve programs");
say();
say("Generated by `node tools/make_tables.js` from the saved result files. Do not edit by hand.");
say(`Follow-up campaign: \`${path.relative(root, campaign).replace(/\\/g, "/")}\`, run against commit \`${RUN.commit.slice(0, 7)}\`.`);
say();
say("Terms. **Locals** is Pythia's naive mode: it saves every assigned local name of the training function except its parameters. " +
  "**Pythia** is the selective mode. **Pinned Pythia** is commit 7105170 unchanged; **patched Pythia** is a copy with the experimental changes described in `docs/PROPOSED-PYTHIA-FIXES.md`. " +
  "Bytes are serialized bytes per save (the pickled checkpoint), not disk traffic. " +
  "**A** = mean over saves 2 to n-2 for seed 11; **B** = mean of every save of every timed run, all seeds; **C** = mean of the three per-seed A values. " +
  "The **paired time ratio** is Pythia time / Locals time for the same dataset, seed and repetition, then the median; below 1 means Pythia was faster. " +
  "The two numbers in brackets are the lower and upper quartile: they show the spread on one laptop and are not confidence intervals.");
say();

// 1. Main table at the largest synthetic size
say("## 1. Largest synthetic size (label 8,192)");
say();
say("The label is the size before the 75/25 split, so most programs train on 6,144 rows. ALS trains on all 8,192 users (its split is over single ratings). " +
  "For DQN the label is the capacity of the replay memory.");
say();
say("| Program | Measured in | Trains on | Locals bytes (A) | Pythia bytes (A) | Saved (A) | B, Locals / Pythia | C, Locals / Pythia | Paired time ratio, median (quartiles) | Crash after last save, Pythia / Locals |");
say("|---|---|---|---:|---:|---:|---|---|---|---|");
const strictOf = (s, model, mode) => (s.records.find((r) => r.model === model && r.mode === mode).passed === true ? "pass" : "**FAIL**");
for (const k of ROWS) {
  const { j } = DATA[k];
  const model = modelOf(k);
  const L = bytesRules(j, "8192", "naive"), P = bytesRules(j, "8192", "analyze");
  const s = summaryOf(j, model, "8192");
  const strict = k === "als:fixed" ? strictFixed : strictBase;
  const name = k === "als:baseline" ? NAMES.als + ", pinned Pythia (saves only items)"
    : k === "als:fixed" ? NAMES.als + ", patched Pythia (saves users and items)" : NAMES[model];
  const where = SOURCE[model] ? "Or's runs" : k.startsWith("als:") ? "follow-up campaign" : "our runs";
  const trainsOn = model === "dqn" ? `${j.steps} moves, memory of 8,192 rows` : `${int(s.train_rows)} ${UNIT[model] || "rows"}`;
  say(`| ${name} | ${where} | ${trainsOn} | ${int(L.A)} | ${int(P.A)} | ${pct(1 - P.A / L.A)} | ${int(L.B)} / ${int(P.B)} | ${int(L.C)} / ${int(P.C)} | ` +
    `${ratioText(s)} | ${strictOf(strict, model, "analyze")} / ${strictOf(strict, model, "naive")} |`);
}
say();
say("The crash-after-last-save column comes from `tools/strict_last.py` (dataset 2,048, seed 11; section 5). " +
  "The ALS row with the pinned Pythia is a **failure case**: its small checkpoint does not contain the user table, " +
  "and a crash after the last save returns a wrong model. Its byte count must not be read as a valid saving.");
say();

// 2. Bytes by size
say("## 2. Bytes per save by dataset size (rule A, Locals → Pythia)");
say();
say("| Program | 256 | 2,048 | 8,192 | real data |");
say("|---|---|---|---|---|");
for (const k of ROWS) {
  const cells = DATASETS.map((d) => `${int(bytesRules(DATA[k].j, d, "naive").A)} → ${int(bytesRules(DATA[k].j, d, "analyze").A)}`);
  say(`| ${short(k)} | ${cells.join(" | ")} |`);
}
say();
say("Sizes are labels before the split: training examples for most programs; users for ALS; sequences for HMM and LoRA; replay-memory capacity for DQN (the real-data DQN is MountainCar with capacity 2,048). " +
  "Each DQN run makes 300 moves, so at capacity 8,192 more than 96% of the saved memory is empty rows: both modes save the whole allocated buffer.");
say();

// 3. Time
say("## 3. Training time at 8,192 (median ms of the timed call)");
say();
say("| Program | No checkpoints | Locals | Pythia | Paired ratio, median (quartiles) | Total bytes written in one run, Locals / Pythia | Final save, Locals / Pythia |");
say("|---|---:|---:|---:|---|---|---|");
const extraPerUpdate = [];
for (const k of ROWS) {
  const { j } = DATA[k];
  const s = summaryOf(j, modelOf(k), "8192");
  const L = bytesRules(j, "8192", "naive"), P = bytesRules(j, "8192", "analyze");
  for (const mode of ["naive", "analyze"]) extraPerUpdate.push({ ms: (s.median_ms[mode] - s.median_ms.original) / j.steps, what: `${short(k)}, ${MODE[mode]} mode` });
  say(`| ${short(k)} | ${s.median_ms.original.toFixed(1)} | ${s.median_ms.naive.toFixed(1)} | ${s.median_ms.analyze.toFixed(1)} | ` +
    `${ratioText(s)} | ${int(L.total)} / ${int(P.total)} | ${int(L.last)} / ${int(P.last)} |`);
}
extraPerUpdate.sort((a, b) => a.ms - b.ms);
say();
say("Times include a synchronous save at every update. The extra time per update (median with checkpoints minus median without, divided by the number of updates) " +
  `ranges from ${extraPerUpdate[0].ms.toFixed(2)} ms (${extraPerUpdate[0].what}) to ${extraPerUpdate.at(-1).ms.toFixed(2)} ms (${extraPerUpdate.at(-1).what}). ` +
  "That difference is everything the instrumented run does differently, so it is not a measurement of the save alone. " +
  "Restart time is not measured. Where the two quartiles lie on opposite sides of 1, the middle half of the paired ratios spans 1 and there is no consistent difference. " +
  "The two ALS rows are two separate timing runs of the same night; their Locals medians differ although the Locals program is the same, which shows how much times move between runs.");
say();

// 4. Recovery denominators
say("## 4. Or's interruption scenarios, counted honestly");
say();
say("| Program | Scenarios (Pythia + Locals) | Loaded a snapshot at least once | Loaded while model updates were still to do | Ran to the last update |");
say("|---|---:|---:|---:|---|");
let totals = [0, 0, 0];
for (const k of ROWS) {
  const c = recoveryCounts(k);
  need(c.scenarios === 50, `${k}: ${c.scenarios} scenarios instead of 50`);
  need(c.finished === c.scenarios, `${k}: only ${c.finished} of ${c.scenarios} scenarios ran to the last update`);
  if (k !== "als:fixed") totals = [totals[0] + c.scenarios, totals[1] + c.loaded, totals[2] + c.useful];
  say(`| ${short(k)} | ${c.scenarios} | ${c.loaded} | ${c.useful} | ${c.finished} of ${c.scenarios} |`);
}
say();
say(`Over the twelve measured programs (ALS counted once, pinned Pythia): ${totals[0]} scenarios, ${totals[1]} loaded a snapshot, ${totals[2]} loaded while work remained. ` +
  "The harness (`model-lab/bench.py`) compares every recovered model with the uninterrupted one and stops at the first mismatch, so a complete result file means every comparison matched. " +
  "A scenario that never loads (a crash before the first save) only tests a cold start. " +
  "For the trees most of Or's interruption points fall after the tree is complete, which is why section 6 adds kills while the tree is growing.");
say();

// 5. Strict last-save test
say("## 5. Crash right after the last save (strict test)");
say();
say("Dataset 2,048, seed 11, one run per program and mode. Every restart ran as planned: the process was killed after its last save, the restart loaded that save and ran no further update. " +
  "Expected and found: with the pinned Pythia only ALS in Pythia mode returns a different model; with the patched Pythia none does.");
say();
for (const [label, s, count] of [["Pinned Pythia 7105170", strictBase, STRICT.baseline], ["Patched Pythia", strictFixed, STRICT.fixed]]) {
  say(`**${label}**: ${count.passed} of ${count.total} program-mode pairs passed.`);
  say();
  say("| Program | Mode | Saved names | Final save bytes | Updates after restart | Parts equal | Predictions equal | Result |");
  say("|---|---|---|---:|---|---|---|---|");
  for (const r of s.records) say(`| ${NAMES[r.model]} | ${MODE[r.mode]} | ${r.mode === "naive" ? r.saved_names.length + " names" : r.saved_names.join(", ")} | ${int(r.final_snapshot_bytes)} | ${JSON.stringify(r.updates_after_restart)} | ${JSON.stringify(r.parts_equal)} | ${r.predictions_equal} | ${r.passed === true ? "pass" : "**FAIL**"} |`);
  say();
}

// 6. Targeted kills
say("## 6. Targeted kills: during and after tree growth, and in DQN");
say();
const growing = tk.records.filter((r) => r.model !== "dqn" && r.kill_before < r.active_updates).length;
const grown = tk.records.filter((r) => r.model !== "dqn" && r.kill_before >= r.active_updates).length;
const inDqn = tk.records.filter((r) => r.model === "dqn").length;
say(`${tk.records.filter((r) => r.passed === true).length} of ${tk.records.length} targeted kills passed: ${growing} while a tree was still growing, ${grown} after it was complete (this includes every kill of the one-node tree), and ${inDqn} in DQN ` +
  "around the copies to the target network (every 25 updates) and the first overwrite of the replay memory (update 256).");
say();
say("| Program | Data | Seed | Active updates | Kill before update | Modes | Passed |");
say("|---|---|---|---:|---|---|---|");
const groups = {};
for (const r of tk.records) {
  const k = [r.model, r.dataset, r.seed].join("|");
  (groups[k] = groups[k] || []).push(r);
}
for (const [k, rs] of Object.entries(groups)) {
  const [model, dataset, seed] = k.split("|");
  const points = [...new Set(rs.map((r) => r.kill_before))].join(", ");
  const modes = [...new Set(rs.map((r) => r.mode))].map((m) => MODE[m]).join(", ");
  say(`| ${NAMES[model]} | ${dataset === "256" && model === "dqn" ? "CartPole, memory 256" : dataset} | ${seed} | ${rs[0].active_updates ?? "300 (all)"} | ${points} | ${modes} | ${rs.filter((r) => r.passed === true).length} of ${rs.length} |`);
}
say();

// 7. Hand-packed tree checkpoints
say("## 7. Decision trees: hand-packed checkpoint (\"ideal\" mode)");
say();
say("| Program | Locals A | Pythia A | Hand-packed A / B / C | Pythia ÷ hand-packed (A) | Paired time, hand-packed ÷ Pythia |");
say("|---|---:|---:|---|---:|---:|");
for (const model of E.hand_packed) {
  const { j } = DATA[model];
  const L = bytesRules(j, "8192", "naive"), P = bytesRules(j, "8192", "analyze"), I = bytesRules(j, "8192", "ideal");
  const trials = j.trials.filter((t) => t.dataset === "8192");
  const time = (s, r, m) => trials.find((t) => t.seed === s && t.repeat === r && t.mode === m).seconds;
  const ratios = trials.filter((t) => t.mode === "ideal").map((t) => t.seconds / time(t.seed, t.repeat, "analyze"));
  say(`| ${NAMES[model]} | ${int(L.A)} | ${int(P.A)} | ${int(I.A)} / ${int(I.B)} / ${int(I.C)} | ${(P.A / I.A).toFixed(2)}× | ${fixed(median(ratios))} |`);
}
const treeSteps = E.steps.tree;
say();
say(`The hand-packed version is one exact representation we wrote, not a proven minimum. Rule A uses ${treeSteps - 3} of the ${treeSteps} saves (it leaves out the first and the last two), ` +
  `and most of those saves happen after the tree is complete. The next table splits all ${treeSteps} saves of one run at that point (8,192, seed 11, first timed run, mean bytes per save):`);
say();
say("| Program | Nodes | While growing: Locals / Pythia / hand-packed | Pythia ÷ hand-packed while growing | After the tree is complete: Locals / Pythia / hand-packed |");
say("|---|---:|---|---:|---|");
for (const model of E.hand_packed) {
  const { j } = DATA[model];
  const nodes = j.quality.find((q) => q.dataset === "8192" && q.seed === 11).nodes;
  const bytes = (mode) => j.trials.find((t) => t.dataset === "8192" && t.seed === 11 && t.repeat === 0 && t.mode === mode).bytes;
  const part = (from, to) => ["naive", "analyze", "ideal"].map((m) => int(mean(bytes(m).slice(from, to)))).join(" / ");
  say(`| ${NAMES[model]} | ${nodes} | ${part(0, nodes)} | ${(mean(bytes("analyze").slice(0, nodes)) / mean(bytes("ideal").slice(0, nodes))).toFixed(2)}× | ${part(nodes)} |`);
}
say();
say("One update handles one node, so the first saves (as many as there are nodes) happen while the tree grows.");
say();

// 8. Small test programs
say("## 8. Small test programs for the Pythia problems and the experimental patch");
say();
say("`pythia-fixes/fix_tests.py`, each program in Pythia mode and in Locals mode. First the instrumented program runs with no interruption and must give the original program's result. " +
  "Then it is killed right after its first save and right after its last save and restarted; the result must again equal the original's. Every restart ran as planned (killed at the planned save, that save loaded, the remaining updates run once).");
say();
const fixCount = (label) => `${fixTests[label].restart.filter((r) => r.passed !== true).length} of ${fixTests[label].restart.length} restarts give a different result`;
say(`With the pinned Pythia ${fixCount("baseline")}; with the patched Pythia ${fixCount("fixed")}. The patch repairs \`exit_value\`, K-Means and \`branch_write\`. ` +
  "**It is worse than the pinned Pythia in three programs: `rebind_view`, `param_alias` and `unbound_if`.** " +
  "The view programs and `param_write` show limits that exist with and without the patch, in places even in Locals mode.");
say();
say("Normal run, no interruption. Every program and mode gives the original's result, except:");
say();
say("| Program | Mode | Pinned Pythia | Patched Pythia |");
say("|---|---|---|---|");
const normalOf = (label, name, mode) => fixTests[label].normal_run.find((r) => r.model === name && r.mode === mode);
const normalText = (r) => (r.result === "same" ? "same result" : `**${r.result}** (saves ${r.saved_names.join(", ") || "nothing"})`);
for (const name of Object.keys(F.programs)) for (const mode of F.modes) {
  const b = normalOf("baseline", name, mode), f = normalOf("fixed", name, mode);
  if (b.result !== "same" || f.result !== "same") say(`| \`${name}\` | ${MODE[mode]} | ${normalText(b)} | ${normalText(f)} |`);
}
say();
say("Restarts:");
say();
say("| Program | Mode | Kill | Pinned Pythia: saved names | Pinned | Patched Pythia: saved names | Patched |");
say("|---|---|---|---|---|---|---|");
const namesText = (r) => (r.mode === "naive" ? r.saved_names.length + " names" : r.saved_names.length ? r.saved_names.join(", ") : "(none)");
const restartOf = (label, name, mode, kill) => fixTests[label].restart.find((r) => r.model === name && r.mode === mode && r.kill === kill);
const cellsOf = (label, name, mode, kill) => {
  const r = restartOf(label, name, mode, kill);
  if (r) return `${namesText(r)} | ${r.passed === true ? "pass" : "**FAIL**"}`;
  const n = normalOf(label, name, mode);
  return `${namesText(n)} | **stops in a normal run**`;
};
for (const [name, steps] of Object.entries(F.programs)) for (const mode of F.modes) for (const kill of steps >= 2 ? [FIRST, LAST] : [LAST]) {
  if (!restartOf("baseline", name, mode, kill) && !restartOf("fixed", name, mode, kill)) continue;
  say(`| \`${name}\` | ${MODE[mode]} | ${kill} | ${cellsOf("baseline", name, mode, kill)} | ${cellsOf("fixed", name, mode, kill)} |`);
}
say();
say("Locals initialisation (the generated Locals program is run without interruption and compared with the original):");
say();
say("| Program | Pinned Pythia | Patched Pythia |");
say("|---|---|---|");
for (const b of fixTests.baseline.locals_init) {
  const f = fixTests.fixed.locals_init.find((r) => r.program === b.program);
  say(`| \`${b.program}\` | ${b.result} | ${f.result} |`);
}
say();

// 9. Other checks
say("## 9. Other checks in the follow-up campaign");
say();
say(`- Generated files, pinned against patched Pythia, for the twelve programs and the six examples that ship with Pythia: ${S.files - DIFFERENT.length} of ${S.files} file pairs are byte-for-byte identical. Different: ${DIFFERENT.map((d) => "`" + d + "`").join(", ")}. ` +
  "(`upstream/omp_claud` cannot be analysed by either version, so it has only a Locals file.) The small test programs of section 8 are not part of this count; several of them change.");
say(`- Fresh-storage promises (\`tools/helper_contracts.py\`, dataset 256, seed 11, two memory layouts): in ${int(HELPER.calls)} observed calls of ${HELPER.called.size} of ${HELPER.all.size} helpers, no call changed an argument, and no result shared memory with an argument of that call or with the previous result of the same helper. ` +
  `Never called during training: ${HELPER.never.join(", ") || "none"}. This covers only the calls of these runs.`);
say(`- Stored checkpoint sizes measured again (\`tools/verify_bytes.py\`): every program in \`model-lab/output/*.json\` was run again with the code of this commit, for every data size and seed (${int(AGAIN.runs)} instrumented runs). ` +
  `All ${int(AGAIN.saves)} per-save sizes in the ${int(AGAIN.trials)} stored trials are identical to the new measurement, and so are the saved names. ` +
  "This covers the three earlier programs too. The new size lists are in the report, and this page compares them again with the stored files. Times are not compared: they change from session to session.");
const g = (k) => extra[k];
say(`- Extra model checks (\`tools/extra_reference_checks.py\`): all ${E.extra_reference_checks.length} passed. Polynomial features against scikit-learn: largest difference ${g("poly features").max_difference_vs_sklearn}. ` +
  `Late gradient step against numerical derivatives (relative error, tolerance 1e-5): logistic ${g("logistic update 21").relative_error.toExponential(1)}, ` +
  `polynomial ${g("poly update 21").relative_error.toExponential(1)}, LoRA ${g("lora update 6").relative_error.toExponential(1)}. ` +
  `The HMM likelihood did not decrease over updates 0 to 15, and the ALS objective did not increase over sweeps 1 to 15 (both recomputed here from the recorded values).`);
say();
if (problems.length) {
  console.error("RESULTS.md not written:\n  " + problems.join("\n  "));
  process.exit(1);
}
fs.writeFileSync(path.join(root, "RESULTS.md"), lines.join("\n") + "\n");
console.log("wrote RESULTS.md with " + path.relative(root, campaign));
