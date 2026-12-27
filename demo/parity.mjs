/* Checks the page's scorer against scikit-learn.
 *
 * parity_sample.json holds 200 held-out verses with the probabilities the
 * trained model produced. This script runs the same verses through demo/app.js
 * and reports the largest gap per verse, plus whether the top meter agrees.
 */
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const source = readFileSync(new URL("./model.js", import.meta.url), "utf8");
globalThis.MODEL = JSON.parse(source.slice(source.indexOf("{"), source.lastIndexOf(";")));

const { score } = require("./app.js");
const sample = JSON.parse(readFileSync(new URL("./parity_sample.json", import.meta.url), "utf8"));

let worst = 0;
let worstRow = null;
let agree = 0;

sample.texts.forEach((text, index) => {
  const result = score(text, true);
  const expected = sample.proba[index];
  const expectedTop = expected.indexOf(Math.max(...expected));
  if (result.classes[expectedTop] === result.predicted) agree += 1;
  expected.forEach((p, k) => {
    const gap = Math.abs(p - result.probabilities[k]);
    if (gap > worst) { worst = gap; worstRow = { index, meter: result.classes[k], p, got: result.probabilities[k] }; }
  });
});

const share = (agree / sample.texts.length) * 100;
console.log(`verses checked: ${sample.texts.length}`);
console.log(`top meter agrees with scikit-learn: ${agree}/${sample.texts.length} (${share.toFixed(1)}%)`);
console.log(`largest probability gap: ${worst.toExponential(2)}`);
if (worstRow) console.log(`  at verse ${worstRow.index}, ${worstRow.meter}: sklearn ${worstRow.p.toFixed(6)} vs page ${worstRow.got.toFixed(6)}`);
process.exit(share === 100 && worst < 1e-3 ? 0 : 1);
