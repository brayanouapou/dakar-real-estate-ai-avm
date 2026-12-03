import json
import os
import shutil
import sqlite3
import time
from datetime import datetime
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel

app = FastAPI(
    title="Dakar Immo AI - API & Plateforme Web",
    description="API REST d'estimation des prix locatifs affichés à Dakar, audit d'annonces Multi-LLM, conseil et journalisation MLOps.",
    version="2.0.0",
)

# Registre des versions pour la procédure de Rollback
MODEL_REGISTRY = {
    "v1.0_champion": "models/model_dakar_immo.pkl",
    "v0.9_backup": "models/model_dakar_immo_backup.pkl",
}
ACTIVE_VERSION = "v1.0_champion"

if os.path.exists("models/model_dakar_immo.pkl") and not os.path.exists("models/model_dakar_immo_backup.pkl"):
    shutil.copy("models/model_dakar_immo.pkl", "models/model_dakar_immo_backup.pkl")

model = joblib.load(MODEL_REGISTRY[ACTIVE_VERSION])

# Chargement du dataset Gold pour les statistiques, la carte et le contexte IA
DATA_PATH = (
    "data/processed/dataset_dakar_gold.csv"
    if os.path.exists("data/processed/dataset_dakar_gold.csv")
    else "dataset_dakar_gold.csv"
)
df_gold = pd.read_csv(DATA_PATH, sep=";")
df_gold.columns = df_gold.columns.str.strip().str.lower()
if "nb_salles_bain" in df_gold.columns:
    df_gold = df_gold[df_gold["nb_salles_bain"] <= 10].copy()
if "quartier" in df_gold.columns:
    df_gold["quartier"] = df_gold["quartier"].fillna("Inconnu")

quartiers_coords = (
    df_gold.groupby("quartier")[["latitude", "longitude"]].mean().to_dict(orient="index")
)
quartiers_medians = df_gold.groupby("quartier")["prix_fcfa"].median().to_dict()
quartiers_q25 = df_gold.groupby("quartier")["prix_fcfa"].quantile(0.25).to_dict()
quartiers_q75 = df_gold.groupby("quartier")["prix_fcfa"].quantile(0.75).to_dict()
quartiers_liste = sorted([q for q in df_gold["quartier"].unique() if q != "Inconnu"])

POINTS_INTERET = {
    "plateau": (14.668, -17.435),
    "vdn": (14.720, -17.465),
    "mer": (14.745, -17.518),
}

GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"


def _construire_contexte_quartiers() -> str:
    stats = (
        df_gold[df_gold["quartier"] != "Inconnu"]
        .groupby("quartier")["prix_fcfa"]
        .agg(["count", "median"])
        .sort_values("count", ascending=False)
        .head(25)
    )
    return "\n".join(
        f"- {q}: médiane {int(r['median']):,} FCFA ({int(r['count'])} annonces)".replace(",", " ")
        for q, r in stats.iterrows()
    )


CONTEXTE_QUARTIERS = _construire_contexte_quartiers()


def distance_haversine(lat1, lon1, lat2, lon2):
    if pd.isna(lat1) or pd.isna(lon1):
        return 5.0
    rayon_terre = 6371.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return round(2 * rayon_terre * asin(sqrt(a)), 2)


def _journaliser_prediction(
    quartier: str,
    nb_pieces: int,
    nb_bains: int,
    is_meuble: int,
    has_piscine: int,
    pred_fcfa: int,
):
    db_file = "data/dakar_immo.db" if os.path.exists("data/dakar_immo.db") else "db/dakar_immo.db"
    if os.path.exists(db_file):
        conn = sqlite3.connect(db_file)
        conn.execute(
            """
            INSERT INTO predictions_logs (
                timestamp, quartier, nb_pieces, nb_salles_bain,
                is_meuble, has_piscine, loyer_predit_fcfa, model_version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                quartier,
                nb_pieces,
                nb_bains,
                is_meuble,
                has_piscine,
                pred_fcfa,
                ACTIVE_VERSION,
            ),
        )
        conn.commit()
        conn.close()


def _predire_bien(
    quartier: str,
    nb_pieces: int,
    nb_salles_bain: int,
    type_bien: str = "Appartement",
    is_meuble: int = 0,
    has_piscine: int = 0,
    has_parking: int = 0,
    has_ascenseur: int = 0,
    has_securite: int = 0,
    has_groupe: int = 0,
    has_vue_mer: int = 0,
    has_clim: int = 0,
    has_cuisine_equipee: int = 0,
    has_balcon: int = 0,
    is_agence_pro: int = 0,
    dist_plateau_km: float | None = None,
    dist_vdn_km: float | None = None,
    dist_mer_km: float | None = None,
    description_texte: str = "",
) -> int:
    q_valide = quartier if quartier in quartiers_coords else "Inconnu"
    lat = quartiers_coords.get(q_valide, {}).get("latitude", 14.720)
    lon = quartiers_coords.get(q_valide, {}).get("longitude", -17.465)

    d_plat = dist_plateau_km if dist_plateau_km is not None else distance_haversine(lat, lon, *POINTS_INTERET["plateau"])
    d_vdn = dist_vdn_km if dist_vdn_km is not None else distance_haversine(lat, lon, *POINTS_INTERET["vdn"])
    d_mer = dist_mer_km if dist_mer_km is not None else distance_haversine(lat, lon, *POINTS_INTERET["mer"])

    p_safe = max(1, int(nb_pieces))
    b_safe = max(1, int(nb_salles_bain))
    ratio = round(b_safe / p_safe, 2)
    is_villa = 1 if (type_bien == "Villa" or p_safe >= 5) else 0
    is_studio = 1 if (type_bien == "Studio" or p_safe == 1) else 0

    clim_val = int(bool(has_clim))
    meuble_val = int(bool(is_meuble))
    piscine_val = int(bool(has_piscine))
    parking_val = int(bool(has_parking))
    ascenseur_val = int(bool(has_ascenseur))
    securite_val = int(bool(has_securite))
    groupe_val = int(bool(has_groupe))
    vue_mer_val = int(bool(has_vue_mer))
    cuisine_val = int(bool(has_cuisine_equipee))
    balcon_val = int(bool(has_balcon))
    agence_val = int(bool(is_agence_pro))

    standing_score = (
        piscine_val * 3.0
        + groupe_val * 2.5
        + ascenseur_val * 2.0
        + parking_val * 1.5
        + vue_mer_val * 2.0
        + securite_val * 1.0
        + meuble_val * 1.5
        + clim_val * 1.0
    )
    piscine_mer_interaction = piscine_val / (d_mer + 0.2)
    standing_proximite_plateau = standing_score / (d_plat + 1.0)

    desc = description_texte.strip() or f"{type_bien} {p_safe} pièces à louer à {q_valide}"

    df_in = pd.DataFrame(
        [
            {
                "nb_pieces": p_safe,
                "nb_salles_bain": b_safe,
                "ratio_bains_chambres": ratio,
                "dist_plateau_km": d_plat,
                "dist_vdn_km": d_vdn,
                "dist_mer_km": d_mer,
                "standing_score": standing_score,
                "piscine_mer_interaction": piscine_mer_interaction,
                "standing_proximite_plateau": standing_proximite_plateau,
                "has_groupe": groupe_val,
                "has_reserve_eau": 1 if (piscine_val or is_villa) else 0,
                "is_studio": is_studio,
                "is_villa": is_villa,
                "has_piscine": piscine_val,
                "has_ascenseur": ascenseur_val,
                "has_parking": parking_val,
                "has_securite": securite_val,
                "has_clim": clim_val,
                "has_vue_mer": vue_mer_val,
                "is_meuble": meuble_val,
                "has_cuisine_equipee": cuisine_val,
                "has_balcon": balcon_val,
                "is_agence_pro": agence_val,
                "longueur_description": len(desc),
                "quartier": q_valide,
                "description_complete": desc,
            }
        ]
    )
    return int(model.predict(df_in)[0])


# --- Gestion Multi-LLM (Gemini + Groq) ---
def _appeler_groq(messages: list[dict], api_key: str, json_mode: bool = False) -> str:
    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": 0.1 if json_mode else 0.35,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    resp = requests.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=25,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _generer_llm(messages: list[dict], provider: str = "auto", json_mode: bool = False) -> str:
    gem_key = os.environ.get("GEMINI_API_KEY", "").strip()
    grq_key = os.environ.get("GROQ_API_KEY", "").strip()

    if provider == "groq":
        if not grq_key:
            raise ValueError("GROQ_API_KEY non configurée.")
        return _appeler_groq(messages, grq_key, json_mode=json_mode)

    dernier_err = None
    if gem_key:
        client = genai.Client(api_key=gem_key)
        sys_parts = [m["content"] for m in messages if m["role"] == "system"]
        sys_inst = "\n\n".join(sys_parts) if sys_parts else None
        contents = [
            types.Content(
                role="user" if m["role"] == "user" else "model",
                parts=[types.Part.from_text(text=m["content"])],
            )
            for m in messages
            if m["role"] != "system"
        ]
        cfg = types.GenerateContentConfig(
            system_instruction=sys_inst,
            response_mime_type="application/json" if json_mode else None,
            temperature=0.1 if json_mode else 0.35,
        )
        for modele in GEMINI_MODELS:
            for essai in range(2):
                try:
                    res = client.models.generate_content(model=modele, contents=contents, config=cfg)
                    return res.text
                except APIError as err:
                    dernier_err = err
                    if err.code in (429, 503) and essai == 0:
                        time.sleep(1.2)
                        continue
                    break

    if provider in ("auto", "gemini") and grq_key:
        return _appeler_groq(messages, grq_key, json_mode=json_mode)

    if dernier_err:
        raise dernier_err
    raise ValueError("Aucune clé API (GEMINI_API_KEY ou GROQ_API_KEY) disponible.")


def _scraper_url(url: str) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
    }
    resp = requests.get(url.strip(), headers=headers, timeout=12)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "footer", "nav"]):
        tag.decompose()
    titre = soup.title.string.strip() if soup.title and soup.title.string else ""
    lignes = [l.strip() for l in soup.get_text(separator="\n").splitlines() if len(l.strip()) > 2]
    texte = "\n".join(lignes[:120])[:4500]
    return f"Titre : {titre}\nURL : {url.strip()}\n\n{texte}"


# --- Schémas Pydantic ---
class PropertyInput(BaseModel):
    quartier: str = "Mermoz"
    type_bien: str = "Appartement"
    nb_pieces: int = 3
    nb_salles_bain: int = 2
    dist_plateau_km: float | None = None
    dist_vdn_km: float | None = None
    dist_mer_km: float | None = None
    is_meuble: int = 1
    has_piscine: int = 0
    has_parking: int = 1
    has_ascenseur: int = 1
    has_securite: int = 1
    has_groupe: int = 1
    has_vue_mer: int = 0
    has_clim: int = 0
    has_cuisine_equipee: int = 0
    has_balcon: int = 0
    is_agence_pro: int = 0


class ExplainInput(BaseModel):
    quartier: str
    type_bien: str = "Appartement"
    nb_pieces: int = 2
    nb_salles_bain: int = 1
    is_meuble: int = 0
    equipements: list[str] = []
    loyer_estime_fcfa: int
    provider: str = "auto"


class AuditInput(BaseModel):
    url: str = ""
    texte: str = ""
    provider: str = "auto"


class ChatInput(BaseModel):
    message: str
    history: list[dict] = []
    provider: str = "auto"


# --- Routes MLOps existantes ---
@app.get("/health", tags=["Monitoring & Santé"])
def health_check():
    return {
        "status": "healthy",
        "active_model_version": ACTIVE_VERSION,
        "champion_r2": 0.7154,
        "champion_mae_fcfa": 169995,
        "champion_rmse_fcfa": 321866,
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/predict", tags=["Inférence ML"])
def predict_rent(prop: PropertyInput):
    pred_fcfa = _predire_bien(
        quartier=prop.quartier,
        nb_pieces=prop.nb_pieces,
        nb_salles_bain=prop.nb_salles_bain,
        type_bien=prop.type_bien,
        is_meuble=prop.is_meuble,
        has_piscine=prop.has_piscine,
        has_parking=prop.has_parking,
        has_ascenseur=prop.has_ascenseur,
        has_securite=prop.has_securite,
        has_groupe=prop.has_groupe,
        has_vue_mer=prop.has_vue_mer,
        has_clim=prop.has_clim,
        has_cuisine_equipee=prop.has_cuisine_equipee,
        has_balcon=prop.has_balcon,
        is_agence_pro=prop.is_agence_pro,
        dist_plateau_km=prop.dist_plateau_km,
        dist_vdn_km=prop.dist_vdn_km,
        dist_mer_km=prop.dist_mer_km,
    )
    _journaliser_prediction(
        prop.quartier, prop.nb_pieces, prop.nb_salles_bain, prop.is_meuble, prop.has_piscine, pred_fcfa
    )

    med_q = int(quartiers_medians.get(prop.quartier, 500000))
    q25_q = int(quartiers_q25.get(prop.quartier, int(med_q * 0.7)))
    q75_q = int(quartiers_q75.get(prop.quartier, int(med_q * 1.35)))
    diff_pct = round((pred_fcfa - med_q) / max(med_q, 1) * 100, 1)

    return {
        "quartier": prop.quartier,
        "loyer_estime_fcfa": pred_fcfa,
        # Fourchette empirique asymétrique calibrée sur les quantiles empiriques P15 (-24,0%) et P85 (+38,1%) du jeu de test
        "fourchette_marche_fcfa": [max(35000, int(pred_fcfa * 0.76)), int(pred_fcfa * 1.38)],
        "quartier_median_fcfa": med_q,
        "quartier_q25_fcfa": q25_q,
        "quartier_q75_fcfa": q75_q,
        "ecart_median_pct": diff_pct,
        "model_version": ACTIVE_VERSION,
    }


@app.post("/rollback/{target_version}", tags=["Administration & Rollback"])
def rollback_model(target_version: str):
    global ACTIVE_VERSION, model
    if target_version not in MODEL_REGISTRY:
        raise HTTPException(status_code=404, detail="Version cible absente du registre.")
    ACTIVE_VERSION = target_version
    model = joblib.load(MODEL_REGISTRY[ACTIVE_VERSION])
    return {
        "status": "success",
        "message": f"Rollback effectué avec succès vers la version : {ACTIVE_VERSION}",
    }


# --- Routes Front-End & IA ---
@app.get("/api/meta", tags=["Front-End"])
def get_meta():
    med_global = int(df_gold["prix_fcfa"].median())
    med_meuble = int(df_gold[df_gold["is_meuble"] == 1]["prix_fcfa"].median())
    med_non_meuble = int(df_gold[df_gold["is_meuble"] == 0]["prix_fcfa"].median())
    prime_meuble = round((med_meuble - med_non_meuble) / max(med_non_meuble, 1) * 100)
    top_q_nom = df_gold[df_gold["quartier"] != "Inconnu"]["quartier"].value_counts().idxmax()
    top_q_cnt = int(df_gold[df_gold["quartier"] == top_q_nom].shape[0])
    part_acc = round((df_gold["prix_fcfa"] <= 300000).mean() * 100, 1)

    map_df = (
        df_gold.groupby("quartier")
        .agg(
            prix_median=("prix_fcfa", "median"),
            nb_annonces=("prix_fcfa", "count"),
            lat=("latitude", "mean"),
            lon=("longitude", "mean"),
        )
        .reset_index()
    )
    map_df = map_df[map_df["quartier"] != "Inconnu"].dropna(subset=["lat", "lon"])

    quartiers_payload = [
        {
            "quartier": r["quartier"],
            "prix_median": int(r["prix_median"]),
            "nb_annonces": int(r["nb_annonces"]),
            "lat": float(r["lat"]),
            "lon": float(r["lon"]),
        }
        for _, r in map_df.iterrows()
    ]

    exemples = []
    for q_ex, t_ex, p_ex, m_ex in [
        ("Ouakam", "Studio", 1, 0),
        ("Mermoz", "Appartement", 3, 1),
        ("Almadies", "Villa", 5, 1),
    ]:
        if q_ex in quartiers_coords:
            est_ex = _predire_bien(q_ex, p_ex, 1 if t_ex == "Studio" else 2, t_ex, m_ex)
            exemples.append(
                {
                    "quartier": q_ex,
                    "type_bien": t_ex,
                    "nb_pieces": p_ex,
                    "meuble": bool(m_ex),
                    "loyer_estime": est_ex,
                }
            )

    return {
        "quartiers": quartiers_liste,
        "kpis": {
            "total_annonces": int(len(df_gold)),
            "loyer_median": med_global,
            "prime_meuble_pct": prime_meuble,
            "med_meuble": med_meuble,
            "quartier_top": top_q_nom,
            "quartier_top_count": top_q_cnt,
            "part_accessible_pct": part_acc,
        },
        "map_quartiers": quartiers_payload,
        "exemples": exemples,
    }


@app.post("/api/explain", tags=["IA"])
def explain_estimation(data: ExplainInput):
    med_q = int(quartiers_medians.get(data.quartier, 500000))
    eq_txt = ", ".join(data.equipements) if data.equipements else "standard"
    prompt = f"""
Tu es un conseiller immobilier expert à Dakar. Analyse cette estimation :
- Quartier : {data.quartier}
- Bien : {data.type_bien}, {data.nb_pieces} pièce(s), {data.nb_salles_bain} douche(s), {'meublé' if data.is_meuble else 'non meublé'}
- Équipements : {eq_txt}
- Estimation calculée : {data.loyer_estime_fcfa:,} FCFA/mois (médiane du quartier : {med_q:,} FCFA/mois).

Consigne stricte : réponds en 3 phrases courtes maximum (moins de 65 mots au total), en français clair, SANS astérisques (**) ni puces Markdown :
1. Positionnement du prix par rapport à la médiane locale.
2. Un point d'attention concret lors de la visite à {data.quartier} (finitions, typologie mini-studio/studio/appartement ou charges).
""".replace(",", " ")
    try:
        texte = _generer_llm([{"role": "user", "content": prompt}], provider=data.provider)
        return {"analyse": texte.replace("**", "").strip()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/api/audit", tags=["IA & Audit"])
def audit_listing(data: AuditInput):
    contenu = (data.texte or "").strip()
    if data.url.strip() and not contenu:
        try:
            contenu = _scraper_url(data.url)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Lecture du lien impossible ({exc}). Collez le texte de l'annonce directement.",
            )
    if not contenu:
        raise HTTPException(status_code=400, detail="Fournissez un lien ou le texte de l'annonce.")

    prompt_ext = f"""
Tu es un analyste immobilier à Dakar. Extrais les informations de cette annonce et retourne UNIQUEMENT un JSON valide :
- "quartier": chaîne parmi {quartiers_liste} ou "Inconnu"
- "prix_demande_fcfa": entier ou null
- "nb_pieces": entier (défaut 2)
- "nb_salles_bain": entier (défaut 1)
- "type_bien": "Studio" si mini-studio/studio/chambre, "Villa" si villa/maison, sinon "Appartement"
- "is_meuble": 0 ou 1
- "has_piscine": 0 ou 1
- "has_parking": 0 ou 1
- "has_ascenseur": 0 ou 1
- "has_securite": 0 ou 1
- "has_vue_mer": 0 ou 1
- "has_groupe": 0 ou 1

Annonce :
\"\"\"{contenu[:3500]}\"\"\"
"""
    try:
        raw_json = _generer_llm([{"role": "user", "content": prompt_ext}], provider=data.provider, json_mode=True)
        infos = json.loads(raw_json)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Erreur extraction IA : {exc}")

    q_det = infos.get("quartier", "Inconnu")
    prix_ml = _predire_bien(
        quartier=q_det,
        nb_pieces=infos.get("nb_pieces", 2),
        nb_salles_bain=infos.get("nb_salles_bain", 1),
        type_bien=infos.get("type_bien", "Appartement"),
        is_meuble=infos.get("is_meuble", 0),
        has_piscine=infos.get("has_piscine", 0),
        has_parking=infos.get("has_parking", 0),
        has_ascenseur=infos.get("has_ascenseur", 0),
        has_securite=infos.get("has_securite", 0),
        has_vue_mer=infos.get("has_vue_mer", 0),
        has_groupe=infos.get("has_groupe", 0),
        description_texte=contenu,
    )
    prix_demande = infos.get("prix_demande_fcfa")
    ecart_pct = (
        round((prix_demande - prix_ml) / prix_ml * 100, 1)
        if isinstance(prix_demande, (int, float)) and prix_demande and prix_ml > 0
        else None
    )

    prompt_verdict = f"""
Tu es un expert du marché locatif à Dakar.
- Données extraites : {json.dumps(infos, ensure_ascii=False)}
- Estimation marché : {prix_ml:,} FCFA
- Prix affiché : {prix_demande if prix_demande else 'non précisé'}
- Médiane du quartier ({q_det}) : {int(quartiers_medians.get(q_det, 500000)):,} FCFA

Consigne stricte : réponds en 3 lignes courtes maximum (moins de 75 mots), SANS astérisques (**), avec exactement ces 3 repères :
Verdict : [1 phrase sur la cohérence du loyer]
Vigilance terrain : [1 point précis à vérifier sur place à Dakar]
Négociation : [1 argument ou loyer cible réaliste]
""".replace(",", " ")

    try:
        verdict = _generer_llm([{"role": "user", "content": prompt_verdict}], provider=data.provider)
        verdict = verdict.replace("**", "").strip()
    except Exception as exc:
        verdict = f"Estimation calculée : {prix_ml:,} FCFA. (Conseil IA indisponible : {exc})".replace(",", " ")

    return {
        "infos": infos,
        "loyer_estime_fcfa": prix_ml,
        "prix_demande_fcfa": prix_demande,
        "ecart_pct": ecart_pct,
        "verdict": verdict,
    }


@app.post("/api/chat", tags=["IA & Conseil"])
def chat_advisor(data: ChatInput):
    sys_prompt = f"""
Tu es un conseiller immobilier pragmatique à Dakar (Sénégal), appuyé sur une base de {len(df_gold)} annonces.
- Vocabulaire terrain : mini-studio (chambre + douche), studio (chambre + salon + cuisine + douche), appartement (2 chambres+ + salon + cuisine).
- Usages à l'entrée : prévoir généralement 1 à 2 mois de caution, 1 mois d'avance et 1 mois de commission d'agence/démarcheur.
- Repères observés par quartier (médianes) :
{CONTEXTE_QUARTIERS}

Consigne stricte de présentation (pour lecture rapide devant un jury) :
- Maximum 4 phrases courtes (moins de 85 mots au total).
- Aucun astérisque (**), aucun titre Markdown (#).
- Donne directement 2 à 3 repères concrets de quartiers/loyers et 1 conseil terrain actionnable.
""".replace(",", " ")

    msgs = [{"role": "system", "content": sys_prompt}]
    for m in data.history[-6:]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            msgs.append({"role": m["role"], "content": m["content"]})
    msgs.append({"role": "user", "content": data.message})

    try:
        reply = _generer_llm(msgs, provider=data.provider)
        return {"reply": reply.replace("**", "").strip()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


# --- Service du Front-End Web sur mesure ---
FRONTEND_DIR = Path("frontend")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "API Dakar Immo AI active. Créez le dossier frontend/index.html pour afficher l'interface."}