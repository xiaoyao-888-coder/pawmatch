"use strict";
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const { sigmoid, computeFeatures, neglectRisk, exposureBoost, splitSponsorship, dailyPet } =
  require("../web/app.js");

assert.strictEqual(sigmoid(0), 0.5);
assert.ok(sigmoid(10) > 0.999 && sigmoid(-10) < 0.001);

// Sponsorship split sums to the amount, 70/30
for (const a of [5, 10, 25, 50, 7.77]) {
  const s = splitSponsorship(a);
  assert.ok(Math.abs(s.exposure + s.shelter - a) < 0.02, `split ${a}`);
}

// Higher neglect risk => more boost per dollar; zero/negative => no boost
assert.ok(exposureBoost(10, 0.9) > exposureBoost(10, 0.1));
assert.strictEqual(exposureBoost(0, 0.9), 0);
assert.strictEqual(exposureBoost(-5, 0.9), 0);

// Daily pet is deterministic and from the top-risk quartile
const pets = Array.from({ length: 20 }, (_, i) => ({ id: String(i), neglectRisk: i / 20 }));
const d = new Date("2026-12-19T12:00:00");
assert.strictEqual(dailyPet(pets, d).id, dailyPet(pets, d).id);
assert.ok(dailyPet(pets, d).neglectRisk >= 0.75);

// Browser model parity: exported logistic weights reproduce sane risks
// and rank-correlate with the gradient-boosting out-of-fold scores.
const modelPath = path.join(__dirname, "../web/model.json");
assert.ok(fs.statSync(modelPath).size < 20 * 1024, "browser model < 20 KB");
const model = JSON.parse(fs.readFileSync(modelPath));

// Feature-engineering parity with ml/train.py derive_features(): expected
// values below were produced by the Python implementation for this fixture.
const fixture = {
  Age: 14, Fee: 50, PhotoAmt: 0, VideoAmt: 1, Quantity: 3, Type: 2, Gender: 2,
  MaturitySize: 2, FurLength: 3, Vaccinated: 1, Dewormed: 3, Sterilized: 1,
  Health: 2, Color1: 1, Color2: 7, Color3: 0, Breed1: 265, Breed2: 266,
  State: 41326, RescuerID: "abcdef0123456789abcdef0123456789",
  Name: "Baby Girl",
  Description: "URGENT!! Please help this loving, friendly cat. She is healthy & playful... 2 years old?",
};
const expected = {
  age_log: 2.70805020110221, is_baby: 0, is_young: 0, is_senior: 0,
  fee_log: 3.9318256327243257, fee_free: 0, photo0: 1, photo_log: 0,
  photo_x_age: 0, has_video: 1, quantity_log: 1.3862943611198906,
  quantity_gt1: 1, care_sum: 2, care_unknown: 1, color_count: 2,
  has_black: 1, has_white: 1, black_only: 0, is_mixed_breed: 0, purebred: 0,
  breed2_present: 1, has_name: 1, name_len: 9, name_words: 2, name_generic: 0,
  has_desc: 1, desc_len_log: 4.48863636973214, desc_words_log: 2.6390573296152584,
  avg_word_len: 6.285714285714286, caps_ratio: 0.12307692307692308,
  exclaim_per_word: 0.14285714285714285, question_per_word: 0.07142857142857142,
  digit_ratio: 0.011235955056179775, sent_pos_rate: 0.2857142857142857,
  sent_neg_rate: 0.2857142857142857, sent_score: 0,
  type_x_age: 2.70805020110221, size_x_age: 5.41610040220442,
  sterilized_x_age: 2.70805020110221,
};
const derived = computeFeatures(model, fixture);
for (const [k, v] of Object.entries(expected)) {
  assert.ok(Math.abs(derived.numeric[k] - v) < 1e-9,
    `feature parity ${k}: js=${derived.numeric[k]} py=${v}`);
}
assert.strictEqual(derived.categorical.age_bin, 4);
assert.deepStrictEqual(Object.keys(derived.numeric).sort(),
  Object.keys(model.numeric).sort(), "JS numeric features == model features");

// Unknown breed/state/rescuer fall back to defaults instead of crashing.
const unknown = neglectRisk(model, { ...fixture, Breed1: 99999, State: 1, RescuerID: "nope" });
assert.ok(unknown > 0 && unknown < 1, `unknown-category risk ${unknown}`);
const sample = JSON.parse(fs.readFileSync(path.join(__dirname, "../web/pets.json")));
assert.ok(sample.length >= 12, "sample pets present");
const browser = sample.map((p) => neglectRisk(model, p.features));
browser.forEach((r) => assert.ok(r > 0 && r < 1, `risk in (0,1): ${r}`));
const rank = (xs) => xs.map((x) => xs.filter((y) => y < x).length);
const rb = rank(browser), ro = rank(sample.map((p) => p.neglectRisk));
const n = sample.length;
const spearman = 1 - (6 * rb.reduce((s, v, i) => s + (v - ro[i]) ** 2, 0)) / (n * (n * n - 1));
assert.ok(spearman > 0.5, `browser vs boosting rank correlation ${spearman.toFixed(3)}`);

console.log(`all tests passed (spearman=${spearman.toFixed(3)}, pets=${n})`);
