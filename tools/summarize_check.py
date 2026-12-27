"""summarize() must work for 3 and 4 modes, whatever mode the first trial has."""
import json, random, bench
trials = json.load(open("/repo/model-lab/output/tree.json"))["trials"]
random.Random(1).shuffle(trials)
three = bench.summarize(trials)
fake = [dict(t, mode="ideal") for t in trials if t["mode"] == "analyze"]
four = bench.summarize(fake[:5] + trials + fake[5:])
print("3 modes:", sorted(three[0]["median_ms"]), sorted(three[0]["mean_bytes"]))
print("4 modes:", sorted(four[0]["median_ms"]), sorted(four[0]["mean_bytes"]))
