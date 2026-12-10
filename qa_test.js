// Cross-check: the JavaScript engine must reproduce the Python goldens exactly.
// Run:  node qa_test.js
const { analyze } = require("./qa_engine_bundle.js");
const goldens = require("./goldens.json");

let fails = 0;
goldens.forEach((g, k) => {
  const r = analyze(g.text);
  const dP = Math.abs(r.proba - g.proba);
  const dM = Math.abs(r.margin - g.margin);
  let maxPhi = 0;
  for (const [w, v] of Object.entries(g.word_phi)) {
    const got = r.words.find((x) => x.word === w);
    const gv = got ? got.per : 0;
    maxPhi = Math.max(maxPhi, Math.abs(gv - v));
  }
  const ok = dP < 1e-8 && dM < 1e-8 && maxPhi < 1e-8;
  if (!ok) fails++;
  console.log(
    `golden ${k}: proba Δ ${dP.toExponential(2)} | margin Δ ${dM.toExponential(2)} | ` +
      `max word-phi Δ ${maxPhi.toExponential(2)}  ->  ${ok ? "PASS" : "FAIL"}`
  );
});
console.log(fails ? `\n${fails} GOLDEN(S) FAILED` : "\nALL GOLDENS PASS ✔ (JS engine == Python reference)");
process.exit(fails ? 1 : 0);
