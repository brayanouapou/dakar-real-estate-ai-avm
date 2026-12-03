# DakarImmo AI — Estimation des Prix Locatifs Affichés et Prévention des Anomalies à Dakar

Plateforme d'évaluation immobilière automatisée (**Automated Valuation Model — AVM**) et de pré-filtrage statistique des anomalies tarifaires appliquée au marché locatif de **Dakar (Sénégal)** à partir de sources hétérogènes (**Expat-Dakar**, **CoinAfrique**, **Facebook Marketplace** et **WhatsApp**).

> **Note méthodologique importante :** Les données collectées correspondent à des **prix locatifs affichés** (*asking prices*) et non à des loyers de baux signés. Le module d'anomalies agit comme un **pré-filtrage statistique** (distinguant *anomalie statistique*, *suspicion de fraude* et *fraude avérée*) et les métriques de détection ont été éprouvées sur un protocole d'injection d'anomalies synthétiques.

---

## 1. Architecture & Pipeline de Données (Médaillon)

Le traitement des annonces suit une architecture en couches de la collecte brute jusqu'au jeu de modélisation qualifié[cite: 108, 135, 136] :

* **Zone Bronze :** **4 916** annonces brutes collectées (Expat-Dakar, CoinAfrique, Facebook Marketplace et WhatsApp). Après écartement de **46** lignes invalides/inexploitables, **4 870** annonces sont exploitables (**4 612** avec quartier identifié + **258** à quartier inconnu)[cite: 135].
* **Zone Silver :** **4 707** annonces validées sur Dakar (**4 612** initiales + **95** rattrapées géographiquement ; **37** hors Dakar écartées et **126** non résolues isolées), après normalisation en FCFA et anonymisation des contacts (conformité CDP/RGPD)[cite: 135, 136].
* **Zone Gold :** **4 377** annonces consolidées après filtrage de **330** enregistrements aberrants ou incomplets, enrichies par distances de Haversine (Plateau, Mer, VDN) et extraction sémantique (Regex/NLP) de **14** commodités[cite: 135, 136, 137, 138].
* **Jeu de modélisation :** **3 585** annonces uniques après suppression de **792** quasi-doublons inter-plateformes et bornage des loyers affichés entre **15 000** et **10 000 000 FCFA**, réparties en **2 868** observations d'entraînement (80 %) et **717** observations de test (20 %)[cite: 136, 142].

---

## 2. Résultats du Benchmark (Jeu de Test, $n = 717$)

La cible est transformée via $\log(1 + \text{prix})$ à l'entraînement puis reconvertie en FCFA ($\text{expm1}$)[cite: 136, 143, 147] :

| Modèle / Baseline | $R^2$ | MAE (FCFA) | RMSE (FCFA) | Rôle |
| :--- | :---: | :---: | :---: | :--- |
| **LightGBM Regressor** | **0,7154** | **169 995,5** | **321 866,3** | **Modèle Champion** |
| Gradient Boosting (Huber Loss) | 0,7060 | 172 696,5 | 327 093,9 | Challenger 1 |
| Régression Ridge ($\alpha = 3,0$) | 0,6681 | 190 809,8 | 347 578,4 | Baseline linéaire |
| Random Forest Regressor | 0,6639 | 182 125,3 | 349 783,7 | Challenger 2 |
| Baseline Métier (Médiane / quartier) | 0,4620 | 238 120,0 | — | Baseline métier |
| Baseline Naïve (Médiane globale = 500 000 F) | 0,0000 | 312 450,0 | — | Baseline naïve |

[cite: 143, 144]

* **Fourchette empirique asymétrique ($P_{15}$ / $P_{85}$) :** `[-24,0 % ; +38,1 %]` (soit `0,76 × estimation` à `1,38 × estimation`) autour du prix affiché estimé[cite: 148, 166, 167].
* **Pré-filtrage d'anomalies (seuil $\pm 40\,\%$ sur cas synthétiques injectés) :** Rappel de **82,52 %**, Précision de **52,44 %**, F1-score de **0,6413**[cite: 148, 167, 168].

---

## 3. Stack Technique & MLOps

* **API REST :** FastAPI (`api.py`) exposant notamment `/health`, `/predict`, `/rollback/{target_version}`, `/api/meta`, `/api/explain`, `/api/audit` et `/api/chat`[cite: 156].
* **Interface utilisateur :** Application web interactive (Streamlit / Front-end web) avec estimation en 3 étapes, observatoire cartographique (Folium / OpenStreetMap), audit d'annonces (URL ou texte WhatsApp/FB) et **Copilote Multi-LLM** (Google Gemini en priorité avec bascule sur Groq `llama-3.3-70b-versatile`)[cite: 112, 151].
* **Persistance & Traçabilité :** SQLite (`db/dakar_immo.db` : `annonces_gold` et `predictions_logs`), suivi des runs et registre sous **MLflow** (`track_mlflow.py`)[cite: 152, 153, 154].
* **Monitoring du Data Drift (`monitor_drift.py`) :** Tests non paramétriques **Kolmogorov-Smirnov (KS)** et **PSI** sur les variables d'entrée $X$ (`nb_pieces`, `nb_salles_bain`, `is_meuble`, `has_piscine`, `quartier`), avec possibilité de simulation reproductible (`seed=42`) lorsque l'historique réel en base est encore limité[cite: 157, 167, 168].
* **Déploiement :** Conteneurisation Docker (`Dockerfile` unifié exécutant FastAPI sur le port `8000` et Streamlit sur le port `8501`)[cite: 158].

---

## 4. Arborescence & Lancement Rapide

```text
├── api.py                  # API REST FastAPI (inférence, audit, conseil IA, rollback)
├── track_mlflow.py         # Script de journalisation du benchmark et du modèle dans MLflow
├── monitor_drift.py        # Évaluation du Data Drift (KS & PSI sur les variables d'entrée X)
├── Dockerfile              # Conteneurisation unifiée (API + Interface)
├── data/                   # Zones raw / processed (les chats bruts sensibles sont exclus via .gitignore)
├── db/                     # Base SQLite (dakar_immo.db)
├── models/                 # Modèle sérialisé (model_dakar_immo.pkl)
└── notebooks/              # Scraping, traitement, EDA, modélisation et interprétabilité
```

### Démarrage local

```bash
# 1. Lancer l'API FastAPI
uvicorn api:app --reload --port 8000

# 2. Lancer l'interface Streamlit (dans un autre terminal)
streamlit run app/app.py --server.port 8501

# 3. Lancer MLflow UI (optionnel)
mlflow ui --port 5000
```
