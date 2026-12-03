const fmtNum = (n) => Math.round(Number(n)).toString().replace(/\B(?=(\d{3})+(?!\d))/g, " ");
const fmtFCFA = (n) => `${fmtNum(n)} FCFA`;

const state = {
  lastEstimate: null,
  chatHistory: [],
  map: null,
  markersByQuartier: {},
  allQuartiersData: [],
};

const getProvider = () => document.getElementById("llm-provider").value;

// --- Navigation Wizard ---
function goToStep(stepNum) {
  [1, 2, 3].forEach((n) => {
    document.getElementById(`step-${n}`).classList.toggle("active", n === stepNum);
    document.querySelector(`[data-step-dot="${n}"]`).classList.toggle("active", n <= stepNum);
  });
}

document.getElementById("btn-to-step-2").addEventListener("click", () => {
  const q = document.getElementById("quartier-select").value;
  if (!q) {
    alert("Veuillez d'abord sélectionner un quartier.");
    return;
  }
  goToStep(2);
});

document.getElementById("btn-back-1").addEventListener("click", () => goToStep(1));
document.getElementById("btn-to-step-3").addEventListener("click", () => goToStep(3));
document.getElementById("btn-back-2").addEventListener("click", () => goToStep(2));

// --- Initialisation ---
async function initApp() {
  try {
    const res = await fetch("/api/meta");
    const data = await res.json();

    const selectQ = document.getElementById("quartier-select");
    const simQ = document.getElementById("sim-quartier");

    data.quartiers.forEach((q) => {
      const opt = document.createElement("option");
      opt.value = q;
      opt.textContent = q;
      selectQ.appendChild(opt);

      const optSim = document.createElement("option");
      optSim.value = q;
      optSim.textContent = q;
      simQ.appendChild(optSim);
    });
    if (data.quartiers.includes("Mermoz")) {
      simQ.value = "Mermoz";
    }

    const k = data.kpis;
    document.getElementById("pill-total").textContent = fmtNum(k.total_annonces);
    document.getElementById("kpi-median").textContent = fmtFCFA(k.loyer_median);
    document.getElementById("kpi-count").textContent = `${fmtNum(k.total_annonces)} offres analysées`;
    document.getElementById("kpi-meuble-pct").textContent = `+${k.prime_meuble_pct}%`;
    document.getElementById("kpi-meuble-med").textContent = `Médiane meublé : ${fmtFCFA(k.med_meuble)}`;
    document.getElementById("kpi-top-q").textContent = k.quartier_top;
    document.getElementById("kpi-top-cnt").textContent = `${fmtNum(k.quartier_top_count)} annonces recensées`;
    document.getElementById("kpi-accessible").textContent = `${k.part_accessible_pct}%`;

    const exGrid = document.getElementById("examples-grid");
    exGrid.innerHTML = data.exemples
      .map(
        (ex) => `
        <div class="example-card">
          <strong>${ex.type_bien} • ${ex.quartier}</strong>
          <div class="muted">${ex.nb_pieces} pièce(s) • ${ex.meuble ? "Meublé" : "Non meublé"}</div>
          <div class="example-price">${fmtFCFA(ex.loyer_estime)} <small class="muted">/ mois</small></div>
        </div>
      `
      )
      .join("");

    state.allQuartiersData = [...data.map_quartiers].sort((a, b) => b.nb_annonces - a.nb_annonces);
    initMap(state.allQuartiersData);
    renderQuartiersTable();
    await runScenarioSimulation();
  } catch (err) {
    console.error("Erreur initialisation :", err);
  }
}

// --- Observatoire : Tableau + Carte OpenStreetMap ---
function initMap(quartiers) {
  if (state.map) return;
  const map = L.map("dakar-map").setView([14.72, -17.465], 12);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(map);

  quartiers.forEach((q) => {
    const color = q.prix_median >= 750000 ? "#2D4263" : q.prix_median >= 400000 ? "#B87333" : "#10B981";
    const marker = L.circleMarker([q.lat, q.lon], {
      radius: Math.min(18, 6 + Math.log1p(q.nb_annonces) * 2.2),
      color,
      fillColor: color,
      fillOpacity: 0.85,
      weight: 1.5,
    })
      .bindPopup(`<b>${q.quartier}</b><br>Médiane : <b>${fmtFCFA(q.prix_median)}</b><br>${fmtNum(q.nb_annonces)} annonces`)
      .addTo(map);

    state.markersByQuartier[q.quartier] = { marker, lat: q.lat, lon: q.lon };
  });
  state.map = map;
}

function renderQuartiersTable() {
  const query = document.getElementById("table-search").value.trim().toLowerCase();
  const segment = document.getElementById("segment-filter").value;
  const tbody = document.getElementById("quartiers-tbody");

  const filtered = state.allQuartiersData.filter((q) => {
    if (query && !q.quartier.toLowerCase().includes(query)) return false;
    if (segment === "low" && q.prix_median >= 400000) return false;
    if (segment === "mid" && (q.prix_median < 400000 || q.prix_median >= 750000)) return false;
    if (segment === "high" && q.prix_median < 750000) return false;
    return true;
  });

  tbody.innerHTML = filtered
    .map(
      (q) => `
      <tr data-q="${q.quartier}">
        <td><strong>${q.quartier}</strong></td>
        <td class="price-cell">${fmtFCFA(q.prix_median)}</td>
        <td class="muted">${fmtNum(q.nb_annonces)}</td>
      </tr>
    `
    )
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      const qName = tr.getAttribute("data-q");
      const entry = state.markersByQuartier[qName];
      if (entry && state.map) {
        state.map.setView([entry.lat, entry.lon], 14, { animate: true });
        entry.marker.openPopup();
      }
    });
  });
}

document.getElementById("table-search").addEventListener("input", renderQuartiersTable);
document.getElementById("segment-filter").addEventListener("change", renderQuartiersTable);

// --- Estimation ML détaillée ---
function collectEquipements() {
  const mapEq = [
    ["eq-parking", "parking", "has_parking"],
    ["eq-securite", "sécurité H24", "has_securite"],
    ["eq-groupe", "groupe électrogène", "has_groupe"],
    ["eq-ascenseur", "ascenseur", "has_ascenseur"],
    ["eq-piscine", "piscine", "has_piscine"],
    ["eq-mer", "vue mer", "has_vue_mer"],
  ];
  const labels = [];
  const flags = {};
  mapEq.forEach(([id, label, key]) => {
    const checked = document.getElementById(id).checked ? 1 : 0;
    flags[key] = checked;
    if (checked) labels.push(label);
  });
  return { labels, flags };
}

document.getElementById("btn-estimate").addEventListener("click", async () => {
  const quartier = document.getElementById("quartier-select").value;
  if (!quartier) return;

  const typeBien = document.getElementById("type-bien").value;
  const nbPieces = Number(document.getElementById("nb-pieces").value || 2);
  const nbBains = Number(document.getElementById("nb-bains").value || 1);
  const isMeuble = Number(document.getElementById("is-meuble").value || 0);
  const { labels, flags } = collectEquipements();

  const btn = document.getElementById("btn-estimate");
  btn.textContent = "Calcul...";
  btn.disabled = true;

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        quartier,
        type_bien: typeBien,
        nb_pieces: nbPieces,
        nb_salles_bain: nbBains,
        is_meuble: isMeuble,
        ...flags,
      }),
    });
    const data = await res.json();

    document.getElementById("result-section").classList.remove("hidden");
    document.getElementById("res-quartier-title").textContent = `${typeBien} à ${data.quartier}`;
    document.getElementById("res-prix").textContent = fmtNum(data.loyer_estime_fcfa);
    document.getElementById("res-med-card").textContent = fmtFCFA(data.quartier_median_fcfa);
    document.getElementById("res-low-card").textContent = fmtFCFA(data.fourchette_marche_fcfa[0]);
    document.getElementById("res-high-card").textContent = fmtFCFA(data.fourchette_marche_fcfa[1]);

    document.getElementById("res-median-label").textContent =
      `Médiane ${data.quartier} : ${fmtFCFA(data.quartier_median_fcfa)}`;

    const pctBar = Math.min(100, Math.max(8, (data.loyer_estime_fcfa / Math.max(data.quartier_q75_fcfa * 1.25, 1)) * 100));
    document.getElementById("res-meter-fill").style.width = `${pctBar}%`;

    const diff = data.ecart_median_pct;
    document.getElementById("res-diff-text").textContent =
      diff > 5
        ? `Positionnement : +${diff}% au-dessus de la médiane de ${data.quartier}.`
        : diff < -5
        ? `Positionnement : ${diff}% en-dessous de la médiane de ${data.quartier}.`
        : `Positionnement : aligné sur la médiane de ${data.quartier}.`;

    state.lastEstimate = {
      quartier: data.quartier,
      type_bien: typeBien,
      nb_pieces: nbPieces,
      nb_salles_bain: nbBains,
      is_meuble: isMeuble,
      equipements: labels,
      loyer_estime_fcfa: data.loyer_estime_fcfa,
    };

    document.getElementById("result-section").scrollIntoView({ behavior: "smooth" });
    await requestExplain();
  } finally {
    btn.textContent = "Voir mon estimation";
    btn.disabled = false;
  }
});

async function requestExplain() {
  if (!state.lastEstimate) return;
  const aiText = document.getElementById("res-ai-text");
  aiText.textContent = "Analyse express en cours...";
  try {
    const res = await fetch("/api/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...state.lastEstimate, provider: getProvider() }),
    });
    const out = await res.json();
    aiText.textContent = res.ok ? out.analyse : out.detail;
  } catch {
    aiText.textContent = "Assistant indisponible pour le moment.";
  }
}

document.getElementById("btn-explain-ai").addEventListener("click", requestExplain);

// --- Audit d'annonce ---
document.getElementById("btn-sample-ad").addEventListener("click", () => {
  document.getElementById("audit-url").value = "";
  document.getElementById("audit-text").value =
    "À louer à Ouakam Cité Avion : bel appartement 3 pièces (2 chambres + salon) au 2e étage avec 2 salles de bain, cuisine équipée, chauffe-eau et gardiennage 24h/24. Loyer mensuel : 325 000 FCFA.";
});

document.getElementById("btn-audit").addEventListener("click", async () => {
  const url = document.getElementById("audit-url").value.trim();
  const texte = document.getElementById("audit-text").value.trim();
  const box = document.getElementById("audit-result");
  const verdict = document.getElementById("aud-verdict");
  const badge = document.getElementById("aud-badge");
  const deltaTxt = document.getElementById("aud-delta-text");

  box.classList.remove("hidden");
  badge.textContent = "Analyse en cours...";
  deltaTxt.textContent = "";
  verdict.textContent = "Extraction des critères et comparaison au marché local...";

  try {
    const res = await fetch("/api/audit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, texte, provider: getProvider() }),
    });
    const data = await res.json();
    if (!res.ok) {
      badge.textContent = "Information requise";
      verdict.textContent = data.detail || "Erreur lors de l'audit.";
      return;
    }
    document.getElementById("aud-q").textContent = data.infos.quartier || "Inconnu";
    document.getElementById("aud-est").textContent = fmtFCFA(data.loyer_estime_fcfa);
    document.getElementById("aud-ask").textContent = data.prix_demande_fcfa
      ? fmtFCFA(data.prix_demande_fcfa)
      : "Non détecté";

    if (data.ecart_pct !== null && data.ecart_pct !== undefined) {
      if (data.ecart_pct > 15) {
        badge.textContent = "Prix élevé vs marché";
        deltaTxt.textContent = `Écart : +${data.ecart_pct}% par rapport à l'estimation`;
      } else if (data.ecart_pct < -10) {
        badge.textContent = "Tarif attractif";
        deltaTxt.textContent = `Écart : ${data.ecart_pct}% sous l'estimation (vérifier les finitions)`;
      } else {
        badge.textContent = "Prix cohérent";
        deltaTxt.textContent = `Écart : ${data.ecart_pct > 0 ? "+" : ""}${data.ecart_pct}% par rapport au marché`;
      }
    } else {
      badge.textContent = "Estimation générée";
      deltaTxt.textContent = "Aucun prix affiché détecté dans l'annonce";
    }

    verdict.textContent = data.verdict;
  } catch {
    badge.textContent = "Erreur";
    verdict.textContent = "Impossible de joindre le service d'audit.";
  }
});

// --- Simulateur d'impact de scénario ---
async function runScenarioSimulation() {
  const q = document.getElementById("sim-quartier").value || "Mermoz";
  const pieces = Number(document.getElementById("sim-pieces").value || 2);
  const meuble = document.getElementById("sim-meuble").checked ? 1 : 0;
  const standing = document.getElementById("sim-standing").checked ? 1 : 0;

  const [resBase, resTarget] = await Promise.all([
    fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        quartier: q,
        type_bien: pieces === 1 ? "Studio" : "Appartement",
        nb_pieces: pieces,
        nb_salles_bain: 1,
        is_meuble: 0,
        has_groupe: 0,
        has_securite: 0,
      }),
    }),
    fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        quartier: q,
        type_bien: pieces === 1 ? "Studio" : "Appartement",
        nb_pieces: pieces,
        nb_salles_bain: standing ? 2 : 1,
        is_meuble: meuble,
        has_groupe: standing,
        has_securite: standing,
        has_parking: standing,
      }),
    }),
  ]);

  const dBase = await resBase.json();
  const dTarget = await resTarget.json();
  const delta = dTarget.loyer_estime_fcfa - dBase.loyer_estime_fcfa;

  document.getElementById("sim-output").innerHTML = `
    <div class="sim-price-row">
      <span class="muted">${q} • ${pieces} p.</span>
      <strong>${fmtFCFA(dTarget.loyer_estime_fcfa)}</strong>
    </div>
    <p class="muted">Base standard non meublé : <strong>${fmtFCFA(dBase.loyer_estime_fcfa)}</strong></p>
    <p style="margin-top:6px;font-weight:600;color:var(--navy);">
      Impact du scénario : ${delta >= 0 ? "+" : ""}${fmtFCFA(delta)} / mois
    </p>
  `;
}

document.getElementById("btn-sim-run").addEventListener("click", runScenarioSimulation);

// --- Conseiller IA ---
async function sendChatMessage(msg) {
  if (!msg) return;
  const chatBox = document.getElementById("chat-messages");
  chatBox.innerHTML += `<div class="msg user">${msg}</div>`;
  state.chatHistory.push({ role: "user", content: msg });

  const loadingId = `load-${Date.now()}`;
  chatBox.innerHTML += `<div id="${loadingId}" class="msg bot">Analyse en cours...</div>`;
  chatBox.scrollTop = chatBox.scrollHeight;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: msg,
        history: state.chatHistory,
        provider: getProvider(),
      }),
    });
    const data = await res.json();
    const reply = res.ok ? data.reply : data.detail;
    document.getElementById(loadingId).textContent = reply;
    state.chatHistory.push({ role: "assistant", content: reply });
  } catch {
    document.getElementById(loadingId).textContent = "Erreur de connexion avec le conseiller.";
  }
  chatBox.scrollTop = chatBox.scrollHeight;
}

document.getElementById("chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("chat-input");
  const msg = input.value.trim();
  if (!msg) return;
  input.value = "";
  await sendChatMessage(msg);
});

document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    const q = btn.getAttribute("data-q");
    sendChatMessage(q);
  });
});

document.getElementById("btn-clear-chat").addEventListener("click", () => {
  state.chatHistory = [];
  document.getElementById("chat-messages").innerHTML =
    `<div class="msg bot">Conversation réinitialisée. Posez-moi vos questions sur les quartiers ou loyers à Dakar.</div>`;
});

initApp();