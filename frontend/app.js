const API = "http://localhost:8000";

// ── Toggle buttons ────────────────────────────────────────────────────────
document.querySelectorAll(".toggle-group").forEach(group => {
  group.querySelectorAll(".tog").forEach(btn => {
    btn.addEventListener("click", () => {
      group.querySelectorAll(".tog").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
    });
  });
});

// ── Genetic file upload ───────────────────────────────────────────────────
const dropZone  = document.getElementById("drop-zone");
const fileInput = document.getElementById("genetic-file");
const fileLabel = document.getElementById("file-name");

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("dragover"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", e => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file) setFile(file);
});
fileInput.addEventListener("change", () => { if (fileInput.files[0]) setFile(fileInput.files[0]); });

function setFile(file) {
  const dt = new DataTransfer();
  dt.items.add(file);
  fileInput.files = dt.files;
  fileLabel.textContent = `📎 ${file.name}`;
}

// ── Read toggle value ─────────────────────────────────────────────────────
function toggleVal(name) {
  const active = document.querySelector(`.toggle-group[data-name="${name}"] .tog.active`);
  return active ? parseInt(active.dataset.val) : 0;
}

// ── Collect form data ─────────────────────────────────────────────────────
function collectFormData() {
  return {
    Age:            parseInt(document.getElementById("age").value),
    BMI:            parseFloat(document.getElementById("bmi").value),
    Smoking:        toggleVal("Smoking"),
    Exercise:       toggleVal("Exercise"),
    Family_History: toggleVal("Family_History"),
    Alcohol:        toggleVal("Alcohol"),
    Diet:           toggleVal("Diet"),
    BP_Systolic:    parseInt(document.getElementById("bp").value),
    Cholesterol:    parseInt(document.getElementById("cholesterol").value),
    Glucose:        parseInt(document.getElementById("glucose").value),
    Creatinine:     parseFloat(document.getElementById("creatinine").value),
    ALT:            parseInt(document.getElementById("alt").value),
  };
}

// ── Validate ──────────────────────────────────────────────────────────────
function validate(data) {
  const fields = ["age","bmi","bp","cholesterol","glucose","creatinine","alt"];
  let ok = true;
  fields.forEach(id => {
    const el = document.getElementById(id);
    el.classList.remove("error");
    if (!el.value || isNaN(parseFloat(el.value))) {
      el.classList.add("error");
      ok = false;
    }
  });
  return ok;
}

// ── Submit ────────────────────────────────────────────────────────────────
document.getElementById("risk-form").addEventListener("submit", async e => {
  e.preventDefault();
  const data = collectFormData();
  if (!validate(data)) { showError("Please fill in all required clinical fields."); return; }
  setLoading(true);
  clearError();
  try {
    const file = fileInput.files[0];
    let response, result;
    if (file) {
      const formData = new FormData();
      formData.append("data", JSON.stringify(data));
      formData.append("genetic_file", file);
      response = await fetch(`${API}/predict-with-genetics`, { method: "POST", body: formData });
    } else {
      response = await fetch(`${API}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      });
    }
    if (!response.ok) { const err = await response.json(); throw new Error(err.detail || "Server error"); }
    result = await response.json();
    displayResults(result, !!file);
  } catch (err) {
    showError(`Error: ${err.message}. Is the backend running?`);
  } finally {
    setLoading(false);
  }
});

// ── Display Results ───────────────────────────────────────────────────────
function displayResults(result, hasGenetics) {
  const section  = document.getElementById("results-section");
  const cardsDiv = document.getElementById("disease-cards");
  const subtitle = document.getElementById("results-subtitle");
  const genPanel = document.getElementById("genetic-panel");
  const genList  = document.getElementById("genetic-list");

  cardsDiv.innerHTML = "";
  genList.innerHTML  = "";
  subtitle.textContent = hasGenetics
    ? "Based on your clinical data + genetic file analysis."
    : "Based on your clinical data (no genetic file uploaded).";

  let delay = 0;
  Object.entries(result.predictions).forEach(([key, val]) => {
    const level = val.risk_level.toLowerCase();
    const card  = document.createElement("div");
    card.className = `disease-card ${level}`;
    card.style.animationDelay = `${delay}ms`;
    delay += 60;

    const geneticNote = val.genetic_modifier !== 0
      ? `<div class="card-genetic">🧬 ${val.genetic_modifier > 0 ? "+" : ""}${val.genetic_modifier}% genetic modifier</div>`
      : "";

    // Build preventions list
    const preventions = val.preventions || [];
    const prevHTML = preventions.length > 0 ? `
      <div class="card-preventions">
        <div class="prev-title">💊 Prevention Tips</div>
        <ul class="prev-list">
          ${preventions.map(p => `<li>${p}</li>`).join("")}
        </ul>
      </div>` : "";

    card.innerHTML = `
      <div class="card-disease">${val.label}</div>
      <div class="card-prob">${val.probability}%</div>
      <span class="card-risk-label">${val.risk_level} Risk</span>
      <div class="card-bar-wrap">
        <div class="card-bar" style="width:0%" data-width="${val.probability}%"></div>
      </div>
      ${geneticNote}
      ${prevHTML}
    `;
    cardsDiv.appendChild(card);
  });

  requestAnimationFrame(() => {
    document.querySelectorAll(".card-bar").forEach(bar => { bar.style.width = bar.dataset.width; });
  });

  if (hasGenetics && result.genetic_summary) {
    genPanel.classList.remove("hidden");
    Object.entries(result.genetic_summary).forEach(([disease, text]) => {
      const item = document.createElement("div");
      item.className = "gen-item";
      item.innerHTML = `<strong>${disease.replace("_", " ")}</strong>${text}`;
      genList.appendChild(item);
    });
  } else {
    genPanel.classList.add("hidden");
  }

  section.classList.remove("hidden");
  section.scrollIntoView({ behavior: "smooth" });
}

// ── Helpers ───────────────────────────────────────────────────────────────
function setLoading(on) {
  const btn    = document.getElementById("submit-btn");
  const text   = document.getElementById("btn-text");
  const loader = document.getElementById("btn-loader");
  btn.disabled = on;
  text.classList.toggle("hidden", on);
  loader.classList.toggle("hidden", !on);
}

function showError(msg) {
  clearError();
  const div = document.createElement("div");
  div.className = "error-banner";
  div.id = "error-banner";
  div.textContent = msg;
  document.getElementById("submit-btn").after(div);
}

function clearError() {
  const existing = document.getElementById("error-banner");
  if (existing) existing.remove();
}

function resetForm() {
  document.getElementById("results-section").classList.add("hidden");
  document.getElementById("risk-form").reset();
  fileLabel.textContent = "";
  document.querySelectorAll(".error").forEach(el => el.classList.remove("error"));
  window.scrollTo({ top: 0, behavior: "smooth" });
}