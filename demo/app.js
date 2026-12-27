/* Meter scorer that runs in the page.
 *
 * The same model as models/meter_model_proba.joblib: TF-IDF over character
 * 1-5-grams (inside word boundaries) and word 1-2-grams, then an SGD logistic
 * regression trained one-vs-rest. scikit-learn turns the one-vs-rest scores
 * into probabilities by normalising the sigmoids, and so does this file.
 *
 * demo/parity.mjs checks these numbers against scikit-learn.
 */

const METERS = {
  taweel: { ar: "الطويل", en: "Ṭawīl" },
  madeed: { ar: "المديد", en: "Madīd" },
  baseet: { ar: "البسيط", en: "Basīṭ" },
  wafer: { ar: "الوافر", en: "Wāfir" },
  kamel: { ar: "الكامل", en: "Kāmil" },
  hazaj: { ar: "الهزج", en: "Hazaj" },
  rajaz: { ar: "الرجز", en: "Rajaz" },
  ramal: { ar: "الرمل", en: "Ramal" },
  saree: { ar: "السريع", en: "Sarīʿ" },
  munsareh: { ar: "المنسرح", en: "Munsariḥ" },
  khafeef: { ar: "الخفيف", en: "Khafīf" },
  mutadarak: { ar: "المتدارك", en: "Mutadārak" },
  mutakareb: { ar: "المتقارب", en: "Mutaqārib" },
  mujtath: { ar: "المجتث", en: "Mujtath" },
};

// ---------------------------------------------------------------- normalise
// Keep these rules in step with normalize.py.
const TASHKEEL = /[\u064B-\u0652\u0670\u0653-\u0655]/g;
const TATWEEL = /\u0640/g;
const URL_RE = /(?:https?:\/\/|www\.)\S+/gi;
const DIGITS_RE = /[0-9\u0660-\u0669\u06F0-\u06F9]+/g;
const ALLOWED = /[^\u0621-\u0652\u0670\u0653-\u0655\s*]/g;
const SPACES = /\s+/g;
// scikit-learn's word token pattern: runs of word characters, so the "*" that
// separates the two hemistichs is not a token.
const WORD_RE = /[\p{L}\p{N}_]+/gu;

function clean(text, keepDiacritics) {
  if (!text) return "";
  let out = text;
  out = out.replace(URL_RE, " ").replace(TATWEEL, "").replace(DIGITS_RE, " ");
  out = out.replace(ALLOWED, " ");
  out = out.replace(SPACES, " ").trim();
  if (!keepDiacritics) out = out.replace(TASHKEEL, "").replace(SPACES, " ").trim();
  return out;
}

// ------------------------------------------------------------------ features
const CHAR_NGRAMS = [1, 2, 3, 4, 5];
const WORD_NGRAMS = [1, 2];

function charNgramsOfWord(word) {
  const padded = " " + word + " ";
  const grams = [];
  for (const n of CHAR_NGRAMS) {
    let offset = 0;
    grams.push(padded.slice(offset, offset + n));
    while (offset + n < padded.length) {
      offset += 1;
      grams.push(padded.slice(offset, offset + n));
    }
    if (offset === 0) break;
  }
  return grams;
}

function featurize(text, keepDiacritics = true) {
  const normalized = clean(text, keepDiacritics);
  // char n-grams run over whitespace tokens, "*" included, exactly as
  // scikit-learn's char_wb analyzer sees them
  const spaced = normalized.split(" ").filter(Boolean);
  const words = normalized.match(WORD_RE) || [];
  const counts = new Map();

  const bump = (key) => {
    const entry = counts.get(key);
    if (entry) entry.count += 1;
    else counts.set(key, { count: 1 });
  };

  for (const token of spaced) for (const gram of charNgramsOfWord(token)) bump("c:" + gram);
  for (const n of WORD_NGRAMS) {
    for (let i = 0; i + n <= words.length; i++) bump("w:" + words.slice(i, i + n).join(" "));
  }
  return { normalized, counts };
}

// ------------------------------------------------------------------- scoring
function score(text, keepDiacritics = true) {
  const { normalized, counts } = featurize(text, keepDiacritics);
  const charCount = MODEL.char.idf.length;
  const active = [];
  const squared = { c: 0, w: 0 };

  for (const [key, { count }] of counts) {
    const isChar = key[0] === "c";
    const block = isChar ? MODEL.char : MODEL.word;
    const localId = block.index[key.slice(2)];
    if (localId === undefined) continue;
    const value = (1 + Math.log(count)) * block.idf[localId];
    active.push({ id: isChar ? localId : charCount + localId, value, block: isChar ? "c" : "w" });
    squared[isChar ? "c" : "w"] += value * value;
  }

  // each vectoriser block is l2-normalised on its own, then concatenated
  const norms = { c: Math.sqrt(squared.c) || 1, w: Math.sqrt(squared.w) || 1 };
  const raw = MODEL.intercept.slice();
  for (const feature of active) {
    feature.x = feature.value / norms[feature.block];
    for (let k = 0; k < MODEL.classes.length; k++) {
      raw[k] += feature.x * (MODEL.coef[k][feature.id] / MODEL.coef_scale);
    }
  }

  // one-vs-rest logistic regression: sigmoid per class, then normalise
  const sigmoids = raw.map((z) => 1 / (1 + Math.exp(-z)));
  const total = sigmoids.reduce((a, b) => a + b, 0) || 1;
  const probabilities = sigmoids.map((s) => s / total);
  const best = probabilities.indexOf(Math.max(...probabilities));

  return {
    normalized,
    classes: MODEL.classes,
    probabilities,
    predicted: MODEL.classes[best],
    confidence: probabilities[best],
    knownFeatures: active.length,
  };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { clean, featurize, score };
}

// ------------------------------------------------------------------------ ui
if (typeof document !== "undefined") {
  const EXAMPLES = {
    taweel: "أَلا لَيتَ الشَبابَ يَعودُ يَوماً * فَأُخبِرَهُ بِما فَعَلَ المَشيبُ",
    baseet: "إِنَّ الثَمانِينَ بِضْعٌ وَالمِئُونَ بِها * كَما ذَكَرْتَ وَبَعضُ القَولِ تَخمِينُ",
    kamel: "وَلَقَد يَموتُ المَرءُ قَبلَ مَماتِهِ * وَلَقَد يَعودُ المَرءُ قَبلَ مَعادِهِ",
    ramal: "يا رَسولَ اللَهِ إِنّي فائِرٌ * يا رَسولَ اللَهِ مَهما كُنتُ لي",
    saree: "لا تَنكِرِ المَعشوقَ في خَدِّهِ * دَمُ الشَهيدِ الصابِرِ المُغرَمِ",
  };

  const $ = (id) => document.getElementById(id);

  function render(result) {
    const list = $("scores");
    list.innerHTML = "";
    result.classes
      .map((code, index) => ({ code, p: result.probabilities[index] }))
      .sort((a, b) => b.p - a.p)
      .slice(0, 8)
      .forEach(({ code, p }) => {
        const row = document.createElement("div");
        row.className = "score" + (code === result.predicted ? " best" : "");
        row.innerHTML = `
          <span class="meter"><b>${METERS[code].ar}</b><i>${METERS[code].en}</i></span>
          <span class="bar"><span style="width:${Math.max(p * 100, 1).toFixed(1)}%"></span></span>
          <span class="pct">${(p * 100).toFixed(1)}%</span>`;
        list.appendChild(row);
      });
    $("verdict").textContent = `${METERS[result.predicted].ar} · ${METERS[result.predicted].en}`;
    $("verdict-sub").textContent =
      `${(result.confidence * 100).toFixed(1)}% confident · ${result.knownFeatures} known n-grams`;
    $("result").classList.add("visible");
  }

  function run() {
    const text = $("input").value.trim();
    if (!text) return;
    render(score(text, $("diacritics").checked));
  }

  const examples = $("examples");
  for (const [code, text] of Object.entries(EXAMPLES)) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = METERS[code].ar;
    button.addEventListener("click", () => { $("input").value = text; run(); });
    examples.appendChild(button);
  }
  $("go").addEventListener("click", run);
  $("diacritics").addEventListener("change", run);
  $("input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) run();
  });
  $("accuracy").textContent = (MODEL.accuracy * 100).toFixed(1);
}
