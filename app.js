"use strict";
/* PawMatch front-end. Pure scoring logic is exported for node tests. */

// ---- Neglect-risk inference (logistic model exported from ml/train.py) ----
function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

// Feature engineering: mirrors derive_features() in ml/train.py exactly.
// Input is the raw profile fields (pets.json "features"); the lexicon and
// encoding maps come from model.json so Python and JS share one source.
function computeFeatures(model, raw) {
  const desc = String(raw.Description ?? "");
  const name = String(raw.Name ?? "");
  const words = desc.toLowerCase().match(/[a-z]+/g) || [];
  const descLen = [...desc].length; // code points, like Python len()
  const descWords = words.length;
  const posSet = new Set(model.lexicon.positive);
  const negSet = new Set(model.lexicon.negative);
  let pos = 0, neg = 0;
  for (const w of words) { if (posSet.has(w)) pos++; if (negSet.has(w)) neg++; }
  const count = (re) => (desc.match(re) || []).length;
  const age = Number(raw.Age), fee = Number(raw.Fee), photo = Number(raw.PhotoAmt);
  const ageLog = Math.log1p(age), photoLog = Math.log1p(photo);
  const trimmedName = name.trim();
  const colorCount = (raw.Color1 > 0) + (raw.Color2 > 0) + (raw.Color3 > 0);
  const numeric = {
    age_log: ageLog,
    is_baby: age <= 2 ? 1 : 0,
    is_young: age <= 5 ? 1 : 0,
    is_senior: age >= 36 ? 1 : 0,
    fee_log: Math.log1p(fee),
    fee_free: fee === 0 ? 1 : 0,
    photo0: photo === 0 ? 1 : 0,
    photo_log: photoLog,
    photo_x_age: photoLog * ageLog,
    has_video: raw.VideoAmt > 0 ? 1 : 0,
    quantity_log: Math.log1p(Number(raw.Quantity)),
    quantity_gt1: raw.Quantity > 1 ? 1 : 0,
    care_sum: (raw.Vaccinated === 1) + (raw.Dewormed === 1) + (raw.Sterilized === 1),
    care_unknown: (raw.Vaccinated === 3) + (raw.Dewormed === 3) + (raw.Sterilized === 3),
    color_count: colorCount,
    has_black: (raw.Color1 === 1 || raw.Color2 === 1 || raw.Color3 === 1) ? 1 : 0,
    has_white: (raw.Color1 === 7 || raw.Color2 === 7 || raw.Color3 === 7) ? 1 : 0,
    black_only: (raw.Color1 === 1 && colorCount === 1) ? 1 : 0,
    is_mixed_breed: (raw.Breed1 === 307 || raw.Breed1 === 266) ? 1 : 0,
    purebred: (raw.Breed1 !== 307 && raw.Breed1 !== 266 && raw.Breed1 !== 0 &&
      (raw.Breed2 === 0 || raw.Breed2 === raw.Breed1)) ? 1 : 0,
    breed2_present: raw.Breed2 > 0 ? 1 : 0,
    has_name: trimmedName !== "" ? 1 : 0,
    name_len: [...trimmedName].length,
    name_words: trimmedName === "" ? 0 : trimmedName.split(/\s+/).length,
    name_generic: model.lexicon.generic_names.includes(trimmedName.toLowerCase()) ? 1 : 0,
    has_desc: descLen > 0 ? 1 : 0,
    desc_len_log: Math.log1p(descLen),
    desc_words_log: Math.log1p(descWords),
    avg_word_len: descLen / (descWords + 1),
    caps_ratio: count(/[A-Z]/g) / (count(/[A-Za-z]/g) + 1),
    exclaim_per_word: count(/!/g) / (descWords + 1),
    question_per_word: count(/\?/g) / (descWords + 1),
    digit_ratio: count(/[0-9]/g) / (descLen + 1),
    sent_pos_rate: pos / (descWords + 1),
    sent_neg_rate: neg / (descWords + 1),
    sent_score: (pos - neg) / (descWords + 5),
    type_x_age: ageLog * (raw.Type === 2 ? 1 : 0),
    size_x_age: ageLog * raw.MaturitySize,
    sterilized_x_age: ageLog * (raw.Sterilized === 1 ? 1 : 0),
  };
  const ageBin = age <= 0 ? 0 : age <= 2 ? 1 : age <= 5 ? 2 : age <= 11 ? 3
    : age <= 23 ? 4 : age <= 59 ? 5 : 6;
  const categorical = {
    Type: raw.Type, Gender: raw.Gender, MaturitySize: raw.MaturitySize,
    FurLength: raw.FurLength, Vaccinated: raw.Vaccinated,
    Dewormed: raw.Dewormed, Sterilized: raw.Sterilized, Health: raw.Health,
    Color1: raw.Color1, Color2: raw.Color2, Color3: raw.Color3,
    age_bin: ageBin,
  };
  return { numeric, categorical };
}

function neglectRisk(model, raw) {
  const { numeric, categorical } = computeFeatures(model, raw);
  let z = model.intercept;
  for (const [name, spec] of Object.entries(model.numeric)) {
    const [median, mean, scale, weight] = spec; // exported as arrays
    let v = numeric[name];
    if (v === null || v === undefined || Number.isNaN(v)) v = median;
    z += weight * ((v - mean) / scale);
  }
  for (const f of model.categorical_features) {
    const w = model.categorical_weights[`${f}_${categorical[f]}`];
    if (w !== undefined) z += w;
  }
  const [breedTe, breedFreq] = model.breed_stats[String(raw.Breed1)] || model.breed_default;
  z += model.breed_te_weight * breedTe;
  z += model.breed_freq_weight * Math.log1p(breedFreq * 1000);
  const stateTe = model.state_te[String(raw.State)] ?? model.state_te_default;
  z += model.state_te_weight * stateTe;
  // Top-K rescuer target encoding, keyed by first 8 chars of RescuerID;
  // unknown/other rescuers get the pooled default (no hash-collision noise).
  const rescuerTe = model.rescuer_te[String(raw.RescuerID ?? "").slice(0, 8)]
    ?? model.rescuer_te_default;
  z += model.rescuer_te_weight * rescuerTe;
  return sigmoid(z);
}

// Exposure boost: sponsorship converts to ranking weight, risk-weighted so
// the most-overlooked pets gain the most visibility per dollar.
function exposureBoost(amountUSD, risk) {
  if (!(amountUSD > 0)) return 0;
  return Math.round(amountUSD * (0.5 + risk) * 10) / 10; // "boost points"
}

function splitSponsorship(amountUSD) {
  return {
    exposure: Math.round(amountUSD * 0.7 * 100) / 100,
    shelter: Math.round(amountUSD * 0.3 * 100) / 100,
  };
}

// Daily pet: deterministic by date, drawn from the highest-risk quartile.
function dailyPet(pets, date = new Date()) {
  if (!pets.length) return null;
  const sorted = [...pets].sort((a, b) => b.neglectRisk - a.neglectRisk);
  const pool = sorted.slice(0, Math.max(1, Math.ceil(sorted.length / 4)));
  const day = Math.floor(Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()) / 864e5);
  return pool[day % pool.length];
}

// Consecutive-day streak ending today (or yesterday, so it doesn't reset
// before today's first sponsorship), from sponsorship timestamps.
function streakFromDates(timestamps, now = new Date()) {
  const days = new Set(timestamps.map((t) => {
    const d = new Date(t);
    return `${d.getFullYear()}-${d.getMonth()}-${d.getDate()}`;
  }));
  const key = (d) => `${d.getFullYear()}-${d.getMonth()}-${d.getDate()}`;
  const cursor = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  if (!days.has(key(cursor))) cursor.setDate(cursor.getDate() - 1);
  let count = 0;
  while (days.has(key(cursor))) { count++; cursor.setDate(cursor.getDate() - 1); }
  return count;
}

if (typeof module !== "undefined") {
  module.exports = { sigmoid, computeFeatures, neglectRisk, exposureBoost, splitSponsorship, dailyPet, streakFromDates };
}

// ---- Browser UI ----
if (typeof document !== "undefined") {
  const $ = (s) => document.querySelector(s);
  const dlg = $("#sponsorDlg");
  let pets = [], model = null, current = null, amount = 10, lastFocus = null;
  let filter = "All", query = "";

  // Measured page weight of this site's own files (see cost footnotes).
  // Re-measure with: wc -c web/* and gzip -c each file | wc -c.
  const PAGE_RAW_BYTES = 56532;   // index.html + app.js + pets.json + model.json
  const PAGE_GZIP_BYTES = 18130;  // same files, gzip-compressed (transfer size)
  const EGRESS_USD_PER_GB = 0.10; // illustrative assumption, labelled as such in UI

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const money = (n) => "$" + (Math.round(n * 100) / 100).toLocaleString("en-US",
    { minimumFractionDigits: Number.isInteger(n) ? 0 : 2, maximumFractionDigits: 2 });

  // -- Persistence: sponsorship history is the source of truth; boosts,
  //    raised total and streak are all derived from it, so undo/reset
  //    stay consistent. Legacy keys are migrated/cleaned up.
  const LS_KEY = "pawmatch-sponsorships-v1";
  function loadHistory() {
    try {
      const h = JSON.parse(localStorage.getItem(LS_KEY) || "[]");
      return Array.isArray(h) ? h.filter((x) => x && x.petId && x.amount > 0) : [];
    } catch { return []; }
  }
  let history = loadHistory();
  function saveHistory() {
    try { localStorage.setItem(LS_KEY, JSON.stringify(history)); } catch { /* private mode */ }
    const boosts = {};
    for (const h of history) boosts[h.petId] = Math.round(((boosts[h.petId] || 0) + h.boost) * 10) / 10;
    try { localStorage.setItem("pawmatch-boosts", JSON.stringify(boosts)); } catch { /* ignore */ }
    return boosts;
  }
  let boosts = saveHistory();

  let toastTimer = null;
  function toast(msg) {
    const t = $("#toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), 3600);
  }

  const hues = [[139, 92, 246], [34, 211, 238], [232, 121, 249], [251, 191, 36], [52, 211, 153]];
  function avatar(p) {
    const h = [...p.id].reduce((a, c) => a + c.charCodeAt(0), 0);
    const [r, g, b] = hues[h % hues.length], [r2, g2, b2] = hues[(h + 2) % hues.length];
    const emoji = p.type === "Dog" ? "🐶" : "🐱";
    return `<div class="avatar" aria-hidden="true" style="background:linear-gradient(135deg,rgb(${r},${g},${b}),rgb(${r2},${g2},${b2}))">${emoji}</div>`;
  }
  const age = (m) => (m < 12 ? `${m} mo` : `${(m / 12).toFixed(m % 12 ? 1 : 0)} yr`);
  const riskLabel = (r) => (r >= 0.75 ? "Very high" : r >= 0.5 ? "High" : r >= 0.3 ? "Medium" : "Lower");

  function visiblePets() {
    return pets.filter((p) =>
      (filter === "All" || p.type === filter) &&
      (!query || p.name.toLowerCase().includes(query)));
  }

  function render() {
    const grid = $("#petGrid");
    grid.setAttribute("aria-busy", "false");
    const list = visiblePets();
    $("#petCount").textContent = pets.length
      ? `Showing ${list.length} of ${pets.length} pets.` : "";
    if (!list.length) {
      grid.innerHTML = `<div class="card stateBox">
        <h3>No pets match that search</h3>
        <p class="muted">Try a different name, or clear the filter to see every pet.</p>
        <button class="btn ghost" id="clearFilter" type="button">Clear search &amp; filters</button></div>`;
      $("#clearFilter").addEventListener("click", () => {
        query = ""; filter = "All"; $("#petSearch").value = "";
        document.querySelectorAll("[data-filter]").forEach((b) =>
          b.setAttribute("aria-pressed", String(b.dataset.filter === "All")));
        render();
      });
      return;
    }
    grid.innerHTML = list.map((p) => {
      const pct = Math.round(p.neglectRisk * 100);
      return `
      <article class="card">${avatar(p)}
        <h3 style="font-size:18px;display:inline">${esc(p.name)}</h3>
        <span class="muted">· ${esc(p.type)} · ${age(p.ageMonths)} · ${esc(p.gender)}</span>
        <div>${[p.size, p.fur + " fur", p.vaccinated ? "Vaccinated" : null,
               p.sterilized ? "Sterilised" : null, p.photoAmt + " photos"]
              .filter(Boolean).map((t) => `<span class="tag">${esc(t)}</span>`).join("")}</div>
        <div class="risk" role="progressbar" aria-valuemin="0" aria-valuemax="100"
             aria-valuenow="${pct}" aria-label="Neglect risk for ${esc(p.name)}: ${pct} percent, ${riskLabel(p.neglectRisk)}">
          <i style="width:${pct}%"></i></div>
        <div class="small muted">Neglect risk <b style="color:var(--text)">${pct}%</b>
          (${riskLabel(p.neglectRisk)})${boosts[p.id] ? ` · <span class="boost">+${boosts[p.id]} boost</span>` : ""}</div>
        <p class="muted small">${p.description ? esc(p.description) + "…" : "No description provided."}</p>
        <div class="actions">
          <button class="btn" type="button" data-sponsor="${esc(p.id)}"
            aria-label="Sponsor ${esc(p.name)} (simulated)">Sponsor ${esc(p.name)}</button>
          <button class="btn ghost" type="button" data-share="${esc(p.id)}"
            aria-label="Share ${esc(p.name)}">Share</button>
        </div>
      </article>`;
    }).join("");
    grid.querySelectorAll("[data-sponsor]").forEach((b) =>
      b.addEventListener("click", () => openSponsor(b.dataset.sponsor, b)));
    grid.querySelectorAll("[data-share]").forEach((b) =>
      b.addEventListener("click", () => share(b.dataset.share)));
  }

  function renderHistory() {
    const raised = history.reduce((s, h) => s + h.amount, 0);
    $("#raised").textContent = money(raised);
    const streak = streakFromDates(history.map((h) => h.at));
    $("#streak").textContent = `🔥 streak ${streak} day${streak === 1 ? "" : "s"}`;
    $("#streak").setAttribute("aria-label",
      `Sponsorship streak: ${streak} day${streak === 1 ? "" : "s"}`);
    $("#historyEmpty").hidden = history.length > 0;
    $("#historyBtns").hidden = history.length === 0;
    $("#historyList").innerHTML = [...history].reverse().map((h) => `
      <div class="histItem">
        <span class="grow"><b>${esc(h.petName)}</b> · ${money(h.amount)}
          <span class="muted small">(${money(h.exposure)} exposure + ${money(h.shelter)} shelter,
          +${h.boost} boost) · ${new Date(h.at).toLocaleString()}</span></span>
        <span class="tag">SIMULATED · ${esc(h.receiptId)}</span>
      </div>`).join("");
  }

  function refresh() { boosts = saveHistory(); render(); renderHistory(); }

  // -- Sponsor dialog: amount selection -> confirmation receipt -> undo --
  function openSponsor(id, opener) {
    current = pets.find((p) => p.id === id);
    if (!current) return;
    lastFocus = opener || document.activeElement;
    amount = 10;
    $("#dlgForm").hidden = false;
    $("#dlgDone").hidden = true;
    $("#customAmt").value = "";
    $("#amtError").textContent = "";
    $("#dlgTitle").textContent = `Sponsor ${current.name} (simulated)`;
    $("#amtRow").innerHTML = [5, 10, 25, 50].map((a) => `
      <label><input type="radio" name="amt" value="${a}" ${a === amount ? "checked" : ""}>
      <span>$${a}</span></label>`).join("");
    document.querySelectorAll('input[name="amt"]').forEach((r) =>
      r.addEventListener("change", () => {
        amount = +r.value;
        $("#customAmt").value = "";
        $("#amtError").textContent = "";
        updateDlg();
      }));
    updateDlg();
    if (!dlg.open) dlg.showModal();
    const checked = document.querySelector('input[name="amt"]:checked');
    if (checked) checked.focus();
  }

  function updateDlg() {
    const s = splitSponsorship(amount);
    $("#dlgBody").innerHTML =
      `${esc(current.name)}'s neglect risk is <b>${Math.round(current.neglectRisk * 100)}%</b>. ` +
      `A ${money(amount)} simulated sponsorship = <b>${money(s.exposure)}</b> exposure boost ` +
      `(+${exposureBoost(amount, current.neglectRisk)} boost points) + ` +
      `<b>${money(s.shelter)}</b> shelter supplies.`;
    $("#confirmBtn").textContent = `Confirm ${money(amount)} simulated sponsorship`;
  }

  $("#customAmt").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    if (e.target.value === "") { $("#amtError").textContent = ""; return; }
    if (!(v >= 1 && v <= 500)) {
      $("#amtError").textContent = "Enter an amount between $1 and $500.";
      return;
    }
    $("#amtError").textContent = "";
    amount = Math.round(v * 100) / 100;
    document.querySelectorAll('input[name="amt"]').forEach((r) => { r.checked = false; });
    updateDlg();
  });

  $("#sponsorForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const custom = $("#customAmt").value;
    if (custom !== "" && !(amount >= 1 && amount <= 500)) {
      $("#amtError").textContent = "Enter an amount between $1 and $500.";
      $("#customAmt").focus();
      return;
    }
    if (!current || !(amount > 0)) return;
    const s = splitSponsorship(amount);
    const entry = {
      receiptId: "SIM-" + Date.now().toString(36).toUpperCase(),
      petId: current.id, petName: current.name, amount,
      exposure: s.exposure, shelter: s.shelter,
      boost: exposureBoost(amount, current.neglectRisk),
      risk: Math.round(current.neglectRisk * 100),
      at: Date.now(),
    };
    history.push(entry);
    refresh();
    $("#receipt").innerHTML = `<dl>
      <dt>Receipt</dt><dd>${esc(entry.receiptId)} (simulated)</dd>
      <dt>Pet</dt><dd>${esc(entry.petName)} · neglect risk ${entry.risk}%</dd>
      <dt>Amount</dt><dd>${money(entry.amount)} — not charged</dd>
      <dt>Exposure boost</dt><dd>${money(entry.exposure)} (+${entry.boost} boost points)</dd>
      <dt>Shelter supplies</dt><dd>${money(entry.shelter)}</dd>
      <dt>Date</dt><dd>${new Date(entry.at).toLocaleString()}</dd>
      <dt>Streak</dt><dd>${streakFromDates(history.map((h) => h.at))} day(s)</dd>
    </dl>`;
    $("#dlgForm").hidden = true;
    $("#dlgDone").hidden = false;
    $("#doneBtn").focus();
  });

  function undoLast() {
    const removed = history.pop();
    if (!removed) return;
    refresh();
    toast(`Undid simulated sponsorship of ${removed.petName} (${money(removed.amount)}).`);
  }
  $("#undoDlgBtn").addEventListener("click", () => { undoLast(); dlg.close(); });
  $("#undoBtn").addEventListener("click", undoLast);
  $("#doneBtn").addEventListener("click", () => dlg.close());
  $("#cancelBtn").addEventListener("click", () => dlg.close());
  dlg.addEventListener("close", () => {
    if (lastFocus && document.contains(lastFocus)) lastFocus.focus();
  });

  let resetArmed = false, resetTimer = null;
  $("#resetBtn").addEventListener("click", (e) => {
    if (!resetArmed) {
      resetArmed = true;
      e.target.textContent = "Click again to reset all";
      resetTimer = setTimeout(() => {
        resetArmed = false; e.target.textContent = "Reset all";
      }, 4000);
      return;
    }
    clearTimeout(resetTimer);
    resetArmed = false;
    e.target.textContent = "Reset all";
    history = [];
    refresh();
    toast("All simulated sponsorships in this browser were reset.");
  });

  async function share(id) {
    const p = pets.find((x) => x.id === id);
    if (!p) return;
    const text = `${p.name} (${p.type}, ${age(p.ageMonths)}) has a ${Math.round(p.neglectRisk * 100)}% ` +
      `chance of being overlooked. Sponsor ${p.name} on PawMatch 🐾`;
    try {
      if (navigator.share) { await navigator.share({ title: "PawMatch", text }); return; }
      await navigator.clipboard.writeText(text);
      toast("Share text copied to clipboard.");
    } catch (err) {
      if (err && err.name === "AbortError") return; // user dismissed share sheet
      toast("Could not share automatically — copy this: " + text);
    }
  }

  // -- Controls --
  document.querySelectorAll("[data-filter]").forEach((b) =>
    b.addEventListener("click", () => {
      filter = b.dataset.filter;
      document.querySelectorAll("[data-filter]").forEach((x) =>
        x.setAttribute("aria-pressed", String(x === b)));
      render();
    }));
  $("#petSearch").addEventListener("input", (e) => {
    query = e.target.value.trim().toLowerCase();
    render();
  });
  $("#meetBtn").addEventListener("click", () => {
    const el = $("#pets");
    el.scrollIntoView({ behavior: "smooth" });
    el.focus({ preventScroll: true });
  });
  $("#dailyBtn").addEventListener("click", (e) => {
    const p = dailyPet(pets);
    if (p) openSponsor(p.id, e.currentTarget);
    else toast("Pets are still loading — try again in a moment.");
  });

  // -- Cost dashboard: transparent math from measured page weight --
  function renderCost() {
    const kb = (b) => (b / 1024).toFixed(1) + " KB";
    $("#pageWeight").textContent =
      `${kb(PAGE_RAW_BYTES)} raw, ${kb(PAGE_GZIP_BYTES)} gzip-compressed`;
    const rows = [1000, 10000, 100000].map((visits) => {
      const gb = (PAGE_GZIP_BYTES * visits) / 1e9;
      const cost = gb * EGRESS_USD_PER_GB;
      const bw = gb >= 1 ? gb.toFixed(2) + " GB" : (gb * 1000).toFixed(1) + " MB";
      return `<tr><td>${visits.toLocaleString()}</td><td>${bw}</td>
        <td>$${cost < 0.01 ? cost.toFixed(4) : cost.toFixed(2)}</td>
        <td>$0 while within the free allowance</td></tr>`;
    }).join("");
    $("#costTable tbody").innerHTML = rows;
    const per1k = (PAGE_GZIP_BYTES * 1000 / 1e9) * EGRESS_USD_PER_GB;
    $("#costPer1k").textContent = "≈$" + per1k.toFixed(4);
  }

  // Metrics snapshot (ml/metrics.json at build time) so the page also works
  // when only web/ is deployed; refreshed from ../ml/metrics.json if present.
  const METRICS_FALLBACK = {
    n_rows: 14993, neglect_base_rate: 0.4973,
    logistic_regression: { auc_neglect_risk: 0.6539, log_loss: 0.6562, accuracy_at_05: 0.6154 },
    hist_gradient_boosting: { auc_neglect_risk: 0.6976, log_loss: 0.6308, accuracy_at_05: 0.6459 },
  };
  function renderMetrics(m) {
    $("#metrics").innerHTML =
      `<div class="tableWrap"><table>
       <caption class="srOnly">Cross-validated model metrics</caption>
       <thead><tr><th scope="col">Model</th><th scope="col">AUC (neglect risk)</th>
       <th scope="col">Log loss</th><th scope="col">Accuracy</th></tr></thead><tbody>` +
      ["logistic_regression", "hist_gradient_boosting"].map((k) =>
        `<tr><td>${k.replace(/_/g, " ")}</td><td>${m[k].auc_neglect_risk}</td>` +
        `<td>${m[k].log_loss}</td><td>${m[k].accuracy_at_05}</td></tr>`).join("") +
      `</tbody></table></div><p class="small">n=${m.n_rows.toLocaleString()} profiles · base rate ` +
      `${Math.round(m.neglect_base_rate * 100)}% wait 31+ days · browser runs the logistic model.</p>`;
  }

  async function load() {
    const grid = $("#petGrid");
    grid.setAttribute("aria-busy", "true");
    try {
      const [petsRes, modelRes] = await Promise.all([
        fetch("pets.json"), fetch("model.json"),
      ]);
      if (!petsRes.ok || !modelRes.ok) throw new Error("fetch failed");
      [pets, model] = await Promise.all([petsRes.json(), modelRes.json()]);
      if (!Array.isArray(pets)) throw new Error("bad pets data");
      pets.sort((a, b) => b.neglectRisk - a.neglectRisk);
      // Re-score in-browser with the exported model (proves client inference);
      // display ranking keeps the out-of-fold score for honesty.
      pets.forEach((p) => { p.browserRisk = neglectRisk(model, p.features); });
      $("#modelSize").textContent =
        (JSON.stringify(model).length / 1024).toFixed(1) + " KB JSON";
      $("#dailyBtn").disabled = pets.length === 0;
      if (!pets.length) {
        grid.setAttribute("aria-busy", "false");
        grid.innerHTML = `<div class="card stateBox"><h3>No pets available right now</h3>
          <p class="muted">The sample list is empty. Please check back later.</p></div>`;
      } else {
        render();
      }
    } catch {
      grid.setAttribute("aria-busy", "false");
      grid.innerHTML = `<div class="card stateBox" role="alert">
        <h3>Couldn't load the pets</h3>
        <p class="muted">Something went wrong fetching the pet list or model.
        Check your connection and try again.</p>
        <button class="btn" id="retryBtn" type="button">Retry</button></div>`;
      $("#retryBtn").addEventListener("click", load);
    }
    renderHistory();
    renderCost();
    renderMetrics(METRICS_FALLBACK);
    fetch("../ml/metrics.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((m) => { if (m && m.logistic_regression) renderMetrics(m); })
      .catch(() => { /* fallback already shown */ });
  }
  load();
}
