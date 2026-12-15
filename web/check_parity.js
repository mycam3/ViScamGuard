const core = require("./core.js");
const model = require("./model.json");
const rows = require("/tmp/parity.json");
let nd = 0, maxd = 0, fd = 0, flip = 0; const thr = model.threshold;
for (const r of rows) {
  const s = core.score(model, r.t);
  if (s.norm !== r.n) { nd++; if (nd <= 3) console.log("NORM DIFF\n py:", r.n, "\n js:", s.norm); }
  const d = Math.abs(s.p - r.p); maxd = Math.max(maxd, d);
  if ((s.p >= thr) !== (r.p >= thr)) flip++;
  if (core.flags(r.t).length !== r.f) fd++;
}
console.log({ n: rows.length, normDiffs: nd, maxProbDiff: maxd.toFixed(6), decisionFlips: flip, flagCountDiffs: fd });
