import json
import os
import time
from math import asin, cos, radians, sin, sqrt

import folium
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from google.genai.errors import APIError
from streamlit_folium import st_folium

# =====================================================================
# 1. CONFIGURATION & DESIGN HAUTE FINITION (#0B1640 / #3DDC97 / #FFFFFF)
# =====================================================================
st.set_page_config(
    page_title="DakarImmo AI — Intelligence Immobilière",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        background-color: #0B1640;
        color: #FFFFFF;
    }

    /* Animation pulsation badge live */
    @keyframes pulse-mint {
        0% { box-shadow: 0 0 0 0 rgba(61, 220, 151, 0.7); }
        70% { box-shadow: 0 0 0 8px rgba(61, 220, 151, 0); }
        100% { box-shadow: 0 0 0 0 rgba(61, 220, 151, 0); }
    }

    /* Barre de navigation supérieure */
    .top-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 6px 0 18px 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 22px;
    }
    .logo-wrap {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .logo-icon {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        background: linear-gradient(135deg, #3DDC97 0%, #10B981 100%);
        color: #0B1640;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 18px;
        box-shadow: 0 4px 14px rgba(61, 220, 151, 0.35);
    }
    .logo-text {
        font-size: 22px;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.5px;
    }
    .logo-text span {
        color: #3DDC97;
    }
    .live-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 30, 84, 0.9);
        border: 1px solid rgba(61, 220, 151, 0.35);
        color: #FFFFFF;
        font-size: 12px;
        font-weight: 600;
        padding: 6px 14px;
        border-radius: 999px;
    }
    .live-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #3DDC97;
        animation: pulse-mint 2s infinite;
    }

    /* Bannière Hero Glassmorphism */
    .hero-section {
        position: relative;
        background:
            radial-gradient(circle at 85% 20%, rgba(61, 220, 151, 0.22), transparent 42%),
            radial-gradient(circle at 15% 80%, rgba(56, 189, 248, 0.14), transparent 45%),
            linear-gradient(135deg, rgba(14, 29, 84, 0.94) 0%, rgba(8, 16, 48, 0.96) 100%),
            url('https://images.unsplash.com/photo-1600585154340-be6161a56a0c?auto=format&fit=crop&w=1600&q=80');
        background-size: cover;
        background-position: center;
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 22px;
        padding: 44px 32px 36px 32px;
        text-align: center;
        box-shadow: 0 20px 50px rgba(4, 9, 28, 0.55);
        margin-bottom: 18px;
    }
    .hero-eyebrow {
        display: inline-block;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.4px;
        color: #3DDC97;
        background: rgba(61, 220, 151, 0.12);
        border: 1px solid rgba(61, 220, 151, 0.3);
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 14px;
    }
    .hero-heading {
        font-size: 38px;
        font-weight: 800;
        color: #FFFFFF;
        line-height: 1.15;
        letter-spacing: -0.8px;
        margin-bottom: 10px;
    }
    .hero-heading span {
        color: #3DDC97;
    }
    .hero-desc {
        font-size: 15px;
        color: rgba(255, 255, 255, 0.75);
        max-width: 600px;
        margin: 0 auto;
        line-height: 1.5;
    }

    /* Zone de recherche centrale mise en valeur */
    .search-hint {
        text-align: center;
        font-size: 12px;
        font-weight: 600;
        color: #3DDC97;
        letter-spacing: 0.4px;
        margin-bottom: 6px;
    }
    div[data-baseweb="select"] > div {
        background-color: #101E54 !important;
        border: 1px solid rgba(61, 220, 151, 0.45) !important;
        border-radius: 12px !important;
        color: #FFFFFF !important;
        box-shadow: 0 6px 20px rgba(6, 13, 40, 0.4);
    }

    /* Conteneurs de cartes avec relief */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(165deg, #11215C 0%, #0D1947 100%) !important;
        border: 1px solid rgba(255, 255, 255, 0.11) !important;
        border-radius: 18px !important;
        padding: 12px !important;
        box-shadow: 0 12px 32px rgba(4, 9, 28, 0.45) !important;
    }

    /* Affichage du prix estimé */
    .est-tag {
        display: inline-block;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #0B1640;
        background-color: #3DDC97;
        padding: 3px 10px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    .est-amount {
        font-size: 42px;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -1px;
        line-height: 1.1;
    }
    .est-amount span {
        color: #3DDC97;
    }
    .est-unit {
        font-size: 15px;
        font-weight: 500;
        color: rgba(255, 255, 255, 0.65);
    }
    .est-subrange {
        font-size: 13px;
        color: rgba(255, 255, 255, 0.78);
        margin-top: 6px;
    }

    /* Carte Copilote IA */
    .copilot-card {
        background: linear-gradient(135deg, rgba(61, 220, 151, 0.12) 0%, rgba(11, 22, 64, 0.92) 100%);
        border: 1px solid rgba(61, 220, 151, 0.4);
        border-radius: 14px;
        padding: 16px 18px;
        margin-top: 12px;
        font-size: 14px;
        line-height: 1.6;
        color: #FFFFFF;
        box-shadow: 0 8px 24px rgba(61, 220, 151, 0.08);
    }
    .copilot-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 11px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: #3DDC97;
        margin-bottom: 6px;
    }

    /* Cartes KPI interactives avec survol */
    .kpi-card {
        background: linear-gradient(160deg, #11215C 0%, #0D1947 100%);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 16px;
        padding: 18px 20px;
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
        height: 100%;
    }
    .kpi-card:hover {
        transform: translateY(-4px);
        border-color: rgba(61, 220, 151, 0.55);
        box-shadow: 0 12px 28px rgba(61, 220, 151, 0.14);
    }
    .kpi-label {
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.7px;
        color: rgba(255, 255, 255, 0.62);
    }
    .kpi-val {
        font-size: 26px;
        font-weight: 800;
        color: #FFFFFF;
        margin: 6px 0 4px 0;
        letter-spacing: -0.4px;
    }
    .kpi-foot {
        font-size: 12px;
        font-weight: 600;
        color: #3DDC97;
    }

    /* Onglets modernes */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #081030;
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.09);
        margin-bottom: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: rgba(255, 255, 255, 0.70);
        border-radius: 10px;
        padding: 9px 18px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #FFFFFF;
        background-color: rgba(255, 255, 255, 0.05);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #3DDC97 0%, #22C55E 100%) !important;
        color: #0B1640 !important;
        font-weight: 800 !important;
        box-shadow: 0 4px 14px rgba(61, 220, 151, 0.3);
    }

    /* Boutons */
    .stButton > button {
        border-radius: 11px;
        font-weight: 700;
        border: 1px solid rgba(61, 220, 151, 0.5);
        background: rgba(61, 220, 151, 0.14);
        color: #3DDC97;
        padding: 8px 16px;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background: #3DDC97;
        color: #0B1640;
        border-color: #3DDC97;
        box-shadow: 0 6px 18px rgba(61, 220, 151, 0.28);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #3DDC97 0%, #22C55E 100%);
        color: #0B1640;
        border: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"


# =====================================================================
# 2. CHARGEMENT DU MODÈLE, DES DONNÉES GOLD & GESTION MULTI-LLM
# =====================================================================
@st.cache_resource
def load_ml_model():
    model_path = "models/model_dakar_immo.pkl"
    if not os.path.exists(model_path):
        st.error(f"Fichier modèle '{model_path}' introuvable.")
        st.stop()
    return joblib.load(model_path)


@st.cache_data
def load_gold_data():
    data_path = "data/processed/dataset_dakar_gold.csv"
    if not os.path.exists(data_path):
        data_path = "dataset_dakar_gold.csv"

    df = pd.read_csv(data_path, sep=";")
    df.columns = df.columns.str.strip().str.lower()
    if "nb_salles_bain" in df.columns:
        df = df[df["nb_salles_bain"] <= 10].copy()
    if "quartier" in df.columns:
        df["quartier"] = df["quartier"].fillna("Inconnu")
    return df


def get_gemini_client():
    api_key = (os.environ.get("GEMINI_API_KEY") or st.session_state.get("gemini_api_key", "")).strip()
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def get_groq_key() -> str:
    return (os.environ.get("GROQ_API_KEY") or st.session_state.get("groq_api_key", "")).strip()


model_pipeline = load_ml_model()
df_gold = load_gold_data()

with st.sidebar:
    st.markdown("### ⚙️ Paramètres IA")
    fournisseur_llm = st.selectbox(
        "Moteur IA actif",
        ["Auto (Gemini → Groq)", "Gemini", "Groq"],
        index=0,
    )

    if not os.environ.get("GEMINI_API_KEY"):
        cle_gem = st.text_input(
            "Clé API Gemini",
            type="password",
            value=st.session_state.get("gemini_api_key", ""),
        )
        if cle_gem:
            st.session_state["gemini_api_key"] = cle_gem.strip()
    else:
        st.success("Clé Gemini active")

    if not os.environ.get("GROQ_API_KEY"):
        cle_grq = st.text_input(
            "Clé API Groq",
            type="password",
            value=st.session_state.get("groq_api_key", ""),
        )
        if cle_grq:
            st.session_state["groq_api_key"] = cle_grq.strip()
    else:
        st.success("Clé Groq active")


# =====================================================================
# 3. FONCTIONS MÉTIER, GÉOGRAPHIE, SCRAPING & APPELS LLM
# =====================================================================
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


def distance_haversine(lat1, lon1, lat2, lon2):
    if pd.isna(lat1) or pd.isna(lon1):
        return 5.0
    rayon_terre = 6371.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return round(2 * rayon_terre * asin(sqrt(a)), 2)


def construire_features_bien(
    quartier_sel,
    nb_pieces,
    nb_bains,
    is_meuble,
    type_bien,
    has_piscine,
    has_parking,
    has_ascenseur,
    has_securite,
    has_vue_mer,
    has_groupe,
    description_texte="",
):
    quartier_valide = quartier_sel if quartier_sel in quartiers_coords else "Inconnu"
    lat = quartiers_coords.get(quartier_valide, {}).get("latitude", 14.720)
    lon = quartiers_coords.get(quartier_valide, {}).get("longitude", -17.465)

    dist_p = distance_haversine(lat, lon, *POINTS_INTERET["plateau"])
    dist_v = distance_haversine(lat, lon, *POINTS_INTERET["vdn"])
    dist_m = distance_haversine(lat, lon, *POINTS_INTERET["mer"])

    nb_pieces_safe = max(1, int(nb_pieces))
    nb_bains_safe = max(1, int(nb_bains))
    meuble_int = int(bool(is_meuble))
    piscine_int = int(bool(has_piscine))
    parking_int = int(bool(has_parking))
    ascenseur_int = int(bool(has_ascenseur))
    securite_int = int(bool(has_securite))
    vue_mer_int = int(bool(has_vue_mer))
    groupe_int = int(bool(has_groupe))

    ratio_bains = round(nb_bains_safe / nb_pieces_safe, 2)
    is_villa = 1 if type_bien == "Villa" else 0
    is_studio = 1 if (type_bien == "Studio" or nb_pieces_safe == 1) else 0
    has_clim_val = 1 if (meuble_int or piscine_int) else 0

    standing_score = (
        piscine_int * 3.0
        + groupe_int * 2.5
        + ascenseur_int * 2.0
        + parking_int * 1.5
        + vue_mer_int * 2.0
        + securite_int * 1.0
        + meuble_int * 1.5
        + has_clim_val * 1.0
    )
    piscine_mer_interaction = piscine_int / (dist_m + 0.2)
    standing_proximite_plateau = standing_score / (dist_p + 1.0)

    desc = description_texte.strip() or (
        f"{type_bien} {nb_pieces_safe} pièces à louer à {quartier_valide} avec {nb_bains_safe} salles de bain."
    )

    return pd.DataFrame(
        [
            {
                "nb_pieces": nb_pieces_safe,
                "nb_salles_bain": nb_bains_safe,
                "ratio_bains_chambres": ratio_bains,
                "dist_plateau_km": dist_p,
                "dist_vdn_km": dist_v,
                "dist_mer_km": dist_m,
                "standing_score": standing_score,
                "piscine_mer_interaction": piscine_mer_interaction,
                "standing_proximite_plateau": standing_proximite_plateau,
                "has_groupe": groupe_int,
                "has_reserve_eau": 1 if (piscine_int or is_villa) else 0,
                "is_studio": is_studio,
                "is_villa": is_villa,
                "has_piscine": piscine_int,
                "has_ascenseur": ascenseur_int,
                "has_parking": parking_int,
                "has_securite": securite_int,
                "has_clim": has_clim_val,
                "has_vue_mer": vue_mer_int,
                "is_meuble": meuble_int,
                "has_cuisine_equipee": 1 if meuble_int else 0,
                "has_balcon": 1,
                "is_agence_pro": 1,
                "longueur_description": len(desc),
                "quartier": quartier_valide,
                "description_complete": desc,
            }
        ]
    )


def creer_jauge_prix(pred_prix: int, med_local: int, q25_local: int, q75_local: int) -> go.Figure:
    max_axis = max(pred_prix * 1.3, q75_local * 1.5, 300000)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pred_prix,
            number={
                "suffix": " F",
                "valueformat": ",.0f",
                "font": {"size": 28, "color": "#FFFFFF", "family": "Plus Jakarta Sans"},
            },
            gauge={
                "axis": {
                    "range": [0, max_axis],
                    "tickwidth": 1,
                    "tickcolor": "rgba(255,255,255,0.4)",
                    "tickfont": {"color": "rgba(255,255,255,0.65)", "size": 11},
                },
                "bar": {"color": "#3DDC97", "thickness": 0.32},
                "bgcolor": "rgba(255,255,255,0.06)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, q25_local], "color": "rgba(61, 220, 151, 0.14)"},
                    {"range": [q25_local, q75_local], "color": "rgba(56, 189, 248, 0.16)"},
                    {"range": [q75_local, max_axis], "color": "rgba(245, 158, 11, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": "#FFFFFF", "width": 3},
                    "thickness": 0.8,
                    "value": med_local,
                },
            },
        )
    )
    fig.update_layout(
        height=190,
        margin=dict(l=20, r=20, t=22, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#FFFFFF"},
    )
    return fig


def recuperer_texte_annonce_url(url: str) -> tuple[str, str | None]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
    }
    try:
        resp = requests.get(url.strip(), headers=headers, timeout=12)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for balise in soup(["script", "style", "noscript", "svg", "footer", "nav"]):
            balise.decompose()

        titre = soup.title.string.strip() if soup.title and soup.title.string else ""
        lignes = [l.strip() for l in soup.get_text(separator="\n").splitlines() if len(l.strip()) > 2]
        texte_propre = "\n".join(lignes[:120])[:4500]
        if len(texte_propre) < 40:
            return "", "Le contenu extrait de la page est trop court (site protégé ou rendu dynamique)."
        return f"Titre : {titre}\nURL : {url.strip()}\n\n{texte_propre}", None
    except Exception as exc:
        return "", f"Impossible de lire directement ce lien ({exc}). Collez le texte de l'annonce ci-dessous."


def appeler_groq_messages(messages: list[dict], api_key: str, json_mode: bool = False) -> str:
    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": 0.1 if json_mode else 0.35,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    resp = requests.post(
        GROQ_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=25,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def generer_reponse_multi_llm(
    messages: list[dict],
    fournisseur: str,
    json_mode: bool = False,
) -> tuple[str, str]:
    gemini_client = get_gemini_client()
    groq_key = get_groq_key()

    if fournisseur == "Groq":
        if not groq_key:
            raise ValueError("Clé API Groq manquante dans les paramètres avancés.")
        return appeler_groq_messages(messages, groq_key, json_mode=json_mode), f"Groq ({GROQ_MODEL})"

    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    system_instruction = "\n\n".join(system_parts) if system_parts else None

    contents = []
    for m in messages:
        if m["role"] == "system":
            continue
        role_gemini = "user" if m["role"] == "user" else "model"
        contents.append(types.Content(role=role_gemini, parts=[types.Part.from_text(text=m["content"])]))

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json" if json_mode else None,
        temperature=0.1 if json_mode else 0.35,
    )

    dernier_err = None
    if gemini_client:
        for modele in GEMINI_MODELS:
            for essai in range(2):
                try:
                    res = gemini_client.models.generate_content(
                        model=modele,
                        contents=contents,
                        config=config,
                    )
                    return res.text, f"Gemini ({modele})"
                except APIError as err:
                    dernier_err = err
                    if err.code in (429, 503) and essai == 0:
                        time.sleep(1.2)
                        continue
                    break

    if fournisseur == "Auto (Gemini → Groq)" and groq_key:
        texte = appeler_groq_messages(messages, groq_key, json_mode=json_mode)
        return texte, f"Groq ({GROQ_MODEL})"

    if dernier_err:
        raise dernier_err
    raise ValueError("Aucune clé API valide trouvée. Ouvrez la barre latérale à gauche pour configurer Gemini ou Groq.")


def extraire_infos_annonce(texte_annonce: str, fournisseur: str) -> tuple[dict, str]:
    prompt = f"""
Tu es un analyste immobilier spécialisé sur le marché locatif de Dakar (Sénégal).
Analyse l'annonce suivante et retourne UNIQUEMENT un objet JSON valide avec ces clés exactes :
- "quartier": chaîne parmi {quartiers_liste} ou "Inconnu"
- "prix_demande_fcfa": entier ou null si non trouvé (loyer mensuel en FCFA ; si un prix est écrit "150k" ou "150 mille", convertis en 150000)
- "nb_pieces": entier (par défaut 2)
- "nb_salles_bain": entier (par défaut 1)
- "type_bien": "Studio" si mini-studio / studio / chambre seule, "Villa" si villa / maison, sinon "Appartement"
- "typologie_terrain": brève description du vocabulaire local (ex: "mini-studio", "studio", "appartement", "villa")
- "is_meuble": entier 0 ou 1
- "has_piscine": entier 0 ou 1
- "has_parking": entier 0 ou 1
- "has_ascenseur": entier 0 ou 1
- "has_securite": entier 0 ou 1
- "has_vue_mer": entier 0 ou 1
- "has_groupe": entier 0 ou 1
- "resume_court": résumé en une phrase

Annonce :
\"\"\"{texte_annonce[:3500]}\"\"\"
"""
    texte_json, moteur = generer_reponse_multi_llm(
        [{"role": "user", "content": prompt}],
        fournisseur=fournisseur,
        json_mode=True,
    )
    return json.loads(texte_json), moteur


@st.cache_data
def construire_contexte_marche(df: pd.DataFrame) -> str:
    stats_quartiers = (
        df[df["quartier"] != "Inconnu"]
        .groupby("quartier")["prix_fcfa"]
        .agg(["count", "median", "min", "max"])
        .sort_values("count", ascending=False)
    )
    lignes = []
    for q, row in stats_quartiers.head(30).iterrows():
        lignes.append(
            f"- {q}: {int(row['count'])} annonces | médiane {int(row['median']):,} FCFA "
            f"(min {int(row['min']):,} - max {int(row['max']):,})".replace(",", " ")
        )
    return "\n".join(lignes)


CONTEXTE_MARCHE = construire_contexte_marche(df_gold)


# =====================================================================
# 4. BARRE SUPÉRIEURE & NAVIGATION
# =====================================================================
st.markdown(
    """
    <div class="top-header">
        <div class="logo-wrap">
            <div class="logo-icon">D</div>
            <div class="logo-text">Dakar<span>Immo</span> AI</div>
        </div>
        <div class="live-badge">
            <span class="live-dot"></span>
            Intelligence Immobilière • Dakar
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "✨ Estimation & Marché",
        "🔗 Vérifier une annonce",
        "💬 Conseiller IA & Budget",
        "🗺️ Carte des loyers",
    ]
)

# =====================================================================
# ONGLET 1 : ACCUEIL HAUTE FINITION
# =====================================================================
with tab1:
    st.markdown(
        """
        <div class="hero-section">
            <div class="hero-eyebrow">Plateforme d'évaluation locative • Dakar</div>
            <div class="hero-heading">Estimez le <span>juste loyer</span> en quelques secondes</div>
            <div class="hero-desc">
                Choisissez un quartier de Dakar pour simuler le loyer mensuel d'un bien,
                le situer sur le marché local et obtenir l'analyse de notre copilote IA.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, col_search, _ = st.columns([0.55, 2.3, 0.55])
    with col_search:
        st.markdown('<div class="search-hint">📍 COMMENCEZ PAR SÉLECTIONNER UN QUARTIER</div>', unsafe_allow_html=True)
        options_accueil = ["Sélectionner un quartier (ex. Ouakam, Almadies, Point E...)"] + quartiers_liste
        quartier_choisi = st.selectbox(
            "Quartier",
            options=options_accueil,
            index=0,
            label_visibility="collapsed",
            key="hero_quartier",
        )

    if quartier_choisi != "Sélectionner un quartier (ex. Ouakam, Almadies, Point E...)":
        st.write("")
        col_cfg, col_res = st.columns([1.02, 0.98], gap="large")

        with col_cfg:
            with st.container(border=True):
                st.markdown(f"#### Configuration du bien • **{quartier_choisi}**")
                st.caption("Chaque critère ajuste instantanément l'évaluation.")

                c1, c2 = st.columns(2)
                with c1:
                    type_bien = st.selectbox(
                        "Type de logement",
                        ["Appartement", "Studio", "Villa"],
                        key="est_t",
                    )
                    nb_pieces = st.number_input(
                        "Nombre de pièces",
                        min_value=1,
                        max_value=10,
                        value=1 if type_bien == "Studio" else 2,
                        key="est_p",
                    )
                with c2:
                    is_meuble = st.selectbox(
                        "Ameublement",
                        [0, 1],
                        format_func=lambda x: "Meublé" if x == 1 else "Non meublé",
                        key="est_m",
                    )
                    nb_bains = st.number_input(
                        "Salles de bain",
                        min_value=1,
                        max_value=8,
                        value=1,
                        key="est_b",
                    )

                st.write("")
                st.markdown("**Équipements & standing**")
                eq1, eq2, eq3 = st.columns(3)
                with eq1:
                    has_parking = st.checkbox("🅿️ Parking", value=False, key="est_park")
                    has_piscine = st.checkbox("🏊 Piscine", value=False, key="est_pisc")
                with eq2:
                    has_securite = st.checkbox("🛡️ Sécurité H24", value=False, key="est_sec")
                    has_ascenseur = st.checkbox("🛗 Ascenseur", value=False, key="est_asc")
                with eq3:
                    has_groupe = st.checkbox("⚡ Groupe élec.", value=False, key="est_grp")
                    has_vue_mer = st.checkbox("🌊 Vue mer", value=False, key="est_mer")

        df_in = construire_features_bien(
            quartier_choisi,
            nb_pieces,
            nb_bains,
            is_meuble,
            type_bien,
            has_piscine,
            has_parking,
            has_ascenseur,
            has_securite,
            has_vue_mer,
            has_groupe,
        )
        pred_prix = int(model_pipeline.predict(df_in)[0])
        med_local = int(quartiers_medians.get(quartier_choisi, 400000))
        q25_local = int(quartiers_q25.get(quartier_choisi, max(50000, int(med_local * 0.7))))
        q75_local = int(quartiers_q75.get(quartier_choisi, int(med_local * 1.35)))

        fourchette_basse = max(35000, int(pred_prix * 0.85))
        fourchette_haute = int(pred_prix * 1.15)

        with col_res:
            with st.container(border=True):
                st.markdown('<span class="est-tag">Estimation en direct</span>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="est-amount"><span>{pred_prix:,}</span> FCFA <span class="est-unit">/ mois</span></div>'.replace(
                        ",", " "
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="est-subrange">Fourchette selon état et finitions : <b>{fourchette_basse:,} F</b> — <b>{fourchette_haute:,} F</b></div>'.replace(
                        ",", " "
                    ),
                    unsafe_allow_html=True,
                )

                # Jauge Plotly interactive situant le bien face à la médiane (trait blanc)
                fig_jauge = creer_jauge_prix(pred_prix, med_local, q25_local, q75_local)
                st.plotly_chart(fig_jauge, use_container_width=True, config={"displayModeBar": False})
                st.caption(
                    f"Trait blanc = médiane observée à {quartier_choisi} ({med_local:,} F) • "
                    f"Zone centrale : {q25_local:,} F à {q75_local:,} F".replace(",", " ")
                )

                equipements_actifs = [
                    nom
                    for nom, actif in [
                        ("meublé", is_meuble),
                        ("parking", has_parking),
                        ("piscine", has_piscine),
                        ("sécurité H24", has_securite),
                        ("ascenseur", has_ascenseur),
                        ("groupe électrogène", has_groupe),
                        ("vue mer", has_vue_mer),
                    ]
                    if actif
                ]
                cle_scenario = (
                    quartier_choisi,
                    type_bien,
                    nb_pieces,
                    nb_bains,
                    is_meuble,
                    tuple(equipements_actifs),
                )

                if st.button("✨ Générer l'analyse du Copilote IA", key="btn_note_ia", use_container_width=True):
                    with st.spinner("Analyse contextuelle en cours..."):
                        prompt_expl = f"""
Tu es un conseiller immobilier à Dakar. Analyse brièvement cette estimation :
- Quartier : {quartier_choisi}
- Bien : {type_bien}, {nb_pieces} pièce(s), {nb_bains} douche(s), {'meublé' if is_meuble else 'non meublé'}
- Équipements : {', '.join(equipements_actifs) if equipements_actifs else 'standard'}
- Estimation : {pred_prix:,} FCFA/mois (médiane quartier : {med_local:,} FCFA/mois).

Réponds en 2 à 3 phrases courtes, fluides et directes (sans liste à puces ni jargon technique) :
1. Positionnement du prix par rapport au quartier.
2. Point d'attention terrain (finitions, typologie locale mini-studio/studio/appartement ou négociation).
"""
                        try:
                            avis_ia, _ = generer_reponse_multi_llm(
                                [{"role": "user", "content": prompt_expl}],
                                fournisseur=fournisseur_llm,
                                json_mode=False,
                            )
                            st.session_state["avis_ia_courant"] = (cle_scenario, avis_ia)
                        except Exception as exc:
                            st.warning(f"Assistant momentanément indisponible : {exc}")

                avis_stocke = st.session_state.get("avis_ia_courant")
                if avis_stocke and avis_stocke[0] == cle_scenario:
                    st.markdown(
                        f"""
                        <div class="copilot-card">
                            <div class="copilot-badge">✨ Copilote Immobilier • {quartier_choisi}</div>
                            {avis_stocke[1]}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # Baromètre du marché dakarois (KPIs + Graphique comparatif)
    st.write("")
    st.markdown("### 📊 Baromètre du marché locatif dakarois")

    med_globale = int(df_gold["prix_fcfa"].median())
    med_meuble = int(df_gold[df_gold["is_meuble"] == 1]["prix_fcfa"].median())
    med_non_meuble = int(df_gold[df_gold["is_meuble"] == 0]["prix_fcfa"].median())
    prime_meuble_pct = round((med_meuble - med_non_meuble) / max(med_non_meuble, 1) * 100)
    quartier_top_vol = df_gold[df_gold["quartier"] != "Inconnu"]["quartier"].value_counts().idxmax()
    nb_offres_top = int(df_gold[df_gold["quartier"] == quartier_top_vol].shape[0])
    part_accessible = round((df_gold["prix_fcfa"] <= 300000).mean() * 100, 1)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Loyer médian Dakar</div>
                <div class="kpi-val">{med_globale:,} F</div>
                <div class="kpi-foot">{len(df_gold):,} offres analysées</div>
            </div>
            """.replace(",", " "),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Prime au meublé</div>
                <div class="kpi-val">+{prime_meuble_pct}%</div>
                <div class="kpi-foot">Médiane meublé : {med_meuble:,} F</div>
            </div>
            """.replace(",", " "),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Quartier le plus actif</div>
                <div class="kpi-val">{quartier_top_vol}</div>
                <div class="kpi-foot">{nb_offres_top} annonces recensées</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Segment ≤ 300 000 F</div>
                <div class="kpi-val">{part_accessible}%</div>
                <div class="kpi-foot">Des offres disponibles</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    with st.container(border=True):
        st.markdown("#### Comparatif des loyers médians sur les quartiers les plus représentés")
        top_q_stats = (
            df_gold[df_gold["quartier"] != "Inconnu"]
            .groupby("quartier")
            .agg(loyer_median=("prix_fcfa", "median"), offres=("prix_fcfa", "count"))
            .sort_values("offres", ascending=False)
            .head(8)
            .sort_values("loyer_median", ascending=True)
            .reset_index()
        )
        fig_bar = px.bar(
            top_q_stats,
            x="loyer_median",
            y="quartier",
            orientation="h",
            text=top_q_stats["loyer_median"].apply(lambda v: f"{int(v):,} F".replace(",", " ")),
        )
        fig_bar.update_traces(
            marker_color="#3DDC97",
            textposition="outside",
            textfont=dict(color="#FFFFFF", size=12),
        )
        fig_bar.update_layout(
            height=300,
            margin=dict(l=10, r=60, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.08)", title="", showticklabels=False),
            yaxis=dict(title="", tickfont=dict(color="#FFFFFF", size=13)),
        )
        st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})


# =====================================================================
# ONGLET 2 : AUDIT D'ANNONCE PAR LIEN URL (AVEC REPLI TEXTE + MULTI-LLM)
# =====================================================================
with tab2:
    st.subheader("Vérifier le prix d'une annonce")
    st.caption(
        "Collez un lien d'annonce (Expat-Dakar, CoinAfrique, etc.) ou son texte complet "
        "pour comparer le loyer demandé au marché local."
    )

    col_u1, col_u2 = st.columns([2.2, 0.8])
    with col_u1:
        url_annonce = st.text_input(
            "Lien de l'annonce (URL)",
            placeholder="https://www.expat-dakar.com/annonce/... ou https://sn.coinafrique.com/annonce/...",
        )
    with col_u2:
        st.write("")
        st.write("")
        lancer_url = st.button("Charger le lien", use_container_width=True)

    if lancer_url and url_annonce.strip():
        with st.spinner("Lecture du lien en cours..."):
            texte_recupere, err_url = recuperer_texte_annonce_url(url_annonce)
            if err_url:
                st.warning(err_url)
            else:
                st.session_state["texte_annonce_audit"] = texte_recupere
                st.success("Contenu récupéré.")

    texte_audit = st.text_area(
        "Contenu de l'annonce (rempli via le lien ou collable depuis WhatsApp / Facebook)",
        value=st.session_state.get("texte_annonce_audit", ""),
        height=150,
        key="texte_annonce_audit",
    )

    if st.button("Analyser cette annonce", type="primary"):
        if not texte_audit.strip():
            st.warning("Ajoutez d'abord un lien ou le texte d'une annonce.")
        else:
            with st.spinner("Analyse de l'annonce en cours..."):
                try:
                    infos, _ = extraire_infos_annonce(texte_audit, fournisseur_llm)
                    df_audit = construire_features_bien(
                        quartier_sel=infos.get("quartier", "Inconnu"),
                        nb_pieces=infos.get("nb_pieces", 2),
                        nb_bains=infos.get("nb_salles_bain", 1),
                        is_meuble=infos.get("is_meuble", 0),
                        type_bien=infos.get("type_bien", "Appartement"),
                        has_piscine=infos.get("has_piscine", 0),
                        has_parking=infos.get("has_parking", 0),
                        has_ascenseur=infos.get("has_ascenseur", 0),
                        has_securite=infos.get("has_securite", 0),
                        has_vue_mer=infos.get("has_vue_mer", 0),
                        has_groupe=infos.get("has_groupe", 0),
                        description_texte=texte_audit,
                    )
                    prix_ml = int(model_pipeline.predict(df_audit)[0])
                    prix_demande = infos.get("prix_demande_fcfa")

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Quartier détecté", infos.get("quartier", "Inconnu"))
                    m2.metric("Estimation de marché", f"{prix_ml:,} FCFA".replace(",", " "))
                    if isinstance(prix_demande, (int, float)) and prix_demande > 0:
                        ecart_pct = round((prix_demande - prix_ml) / prix_ml * 100, 1)
                        m3.metric(
                            "Prix affiché",
                            f"{int(prix_demande):,} FCFA".replace(",", " "),
                            delta=f"{ecart_pct:+.1f}% vs marché",
                            delta_color="inverse",
                        )
                    else:
                        m3.metric("Prix affiché", "Non détecté")

                    prompt_verdict = f"""
Tu es un expert du marché locatif à Dakar. Voici les données d'une annonce analysée :
- Informations extraites : {json.dumps(infos, ensure_ascii=False)}
- Estimation calculée : {prix_ml:,} FCFA
- Médiane observée dans le quartier ({infos.get('quartier', 'Inconnu')}) : {int(quartiers_medians.get(infos.get('quartier', ''), 500000)):,} FCFA

Rédige une analyse concise et structurée en français :
1. Verdict sur le prix par rapport au marché local.
2. Points de vigilance terrain à Dakar (finitions, typologie mini-studio/studio/appartement, conditions d'entrée / caution).
3. Argumentaire de négociation si nécessaire.
"""
                    verdict_txt, _ = generer_reponse_multi_llm(
                        [{"role": "user", "content": prompt_verdict}],
                        fournisseur=fournisseur_llm,
                        json_mode=False,
                    )
                    st.markdown(
                        f"""
                        <div class="copilot-card">
                            <div class="copilot-badge">✨ Verdict de l'assistant</div>
                            {verdict_txt}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                except Exception as exc:
                    st.error(f"Erreur lors de l'analyse : {exc}")


# =====================================================================
# ONGLET 3 : RECOMMANDATEUR PAR BUDGET + CHAT IA DIRECT
# =====================================================================
with tab3:
    st.subheader("Conseiller IA & Recherche par Budget")

    col_f1, col_f2, col_f3 = st.columns([1, 1, 1])
    with col_f1:
        budget_min = st.number_input(
            "Budget minimum (FCFA)", min_value=25000, max_value=5000000, value=120000, step=25000, key="b_min"
        )
    with col_f2:
        budget_max = st.number_input(
            "Budget maximum (FCFA)", min_value=30000, max_value=10000000, value=350000, step=25000, key="b_max"
        )
    with col_f3:
        filtre_meuble = st.selectbox(
            "Ameublement",
            ["Tous", "Non meublé", "Meublé"],
            key="b_meuble",
        )

    df_budget = df_gold[(df_gold["prix_fcfa"] >= budget_min) & (df_gold["prix_fcfa"] <= budget_max)].copy()
    if filtre_meuble == "Non meublé":
        df_budget = df_budget[df_budget["is_meuble"] == 0]
    elif filtre_meuble == "Meublé":
        df_budget = df_budget[df_budget["is_meuble"] == 1]

    col_left, col_right = st.columns([1, 1.35])

    with col_left:
        st.markdown(f"**{len(df_budget)} annonces** dans cette tranche.")
        if not df_budget.empty:
            top_q = df_budget["quartier"].value_counts().head(8).reset_index()
            top_q.columns = ["Quartier", "Offres"]
            st.dataframe(top_q, use_container_width=True, hide_index=True)

            cols_apercu = [c for c in ["quartier", "prix_fcfa", "nb_pieces", "source"] if c in df_budget.columns]
            apercu = df_budget[cols_apercu].head(8).copy()
            apercu["prix_fcfa"] = apercu["prix_fcfa"].apply(lambda x: f"{int(x):,} F".replace(",", " "))
            st.dataframe(apercu, use_container_width=True, hide_index=True)
        else:
            st.info("Aucune annonce dans cette plage exacte ; élargissez le budget ou demandez conseil dans le chat.")

    with col_right:
        c_chat_hdr, c_chat_btn = st.columns([3, 1])
        with c_chat_hdr:
            st.markdown("#### Discuter avec le conseiller")
        with c_chat_btn:
            if st.button("Effacer", key="reset_chat"):
                st.session_state.messages_immo = [
                    {
                        "role": "assistant",
                        "content": (
                            "Conversation réinitialisée. Posez-moi vos questions sur votre budget, "
                            "les quartiers de Dakar ou les typologies de logements."
                        ),
                    }
                ]
                st.rerun()

        if "messages_immo" not in st.session_state:
            st.session_state.messages_immo = [
                {
                    "role": "assistant",
                    "content": (
                        "Bonjour ! Posez-moi vos questions sur votre budget, les quartiers de Dakar, "
                        "les différences entre *mini-studio*, *studio* et *appartement* sur le terrain, ou les offres disponibles."
                    ),
                }
            ]

        for msg in st.session_state.messages_immo:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        question_chat = st.chat_input("Ex. : Avec 200 000 FCFA, quels quartiers privilégier à Dakar ?")
        if question_chat:
            st.session_state.messages_immo.append({"role": "user", "content": question_chat})
            with st.chat_message("user"):
                st.markdown(question_chat)

            top_quartiers_budget = (
                df_budget["quartier"].value_counts().head(6).to_dict() if not df_budget.empty else {}
            )
            system_instruction = f"""
Tu es un conseiller immobilier pragmatique et transparent sur le marché locatif de Dakar (Sénégal).
Tu t'appuies sur les statistiques réelles du dataset ({len(df_gold)} annonces) et sur les réalités du terrain :
- Le vocabulaire des courtiers locaux distingue souvent mini-studio (chambre + douche, parfois cuisine), studio (chambre + salon + cuisine + douche) et appartement (2 chambres ou plus + salon + cuisine + souvent 2 douches).
- Les données en ligne (CoinAfrique, Expat-Dakar, WhatsApp, Facebook) reflètent des offres publiées et peuvent comporter des écarts avec le bouche-à-oreille ou la négociation directe.
- Filtre budgétaire actif de l'utilisateur : {budget_min:,} à {budget_max:,} FCFA ({filtre_meuble}), soit {len(df_budget)} annonces correspondantes.
- Top quartiers dans ce filtre : {top_quartiers_budget}.

Référence par quartier (médianes observées) :
{CONTEXTE_MARCHE}

Sois clair, structuré, honnête sur les limites des annonces en ligne et utile pour orienter l'utilisateur.
""".replace(",", " ")

            messages_api = [{"role": "system", "content": system_instruction}]
            for m in st.session_state.messages_immo[-10:]:
                messages_api.append({"role": m["role"], "content": m["content"]})

            with st.chat_message("assistant"):
                with st.spinner("Réflexion en cours..."):
                    try:
                        reponse_txt, _ = generer_reponse_multi_llm(
                            messages_api,
                            fournisseur=fournisseur_llm,
                            json_mode=False,
                        )
                        st.markdown(reponse_txt)
                    except Exception as exc:
                        reponse_txt = f"Erreur assistant : {exc}"
                        st.error(reponse_txt)

            st.session_state.messages_immo.append({"role": "assistant", "content": reponse_txt})


# =====================================================================
# ONGLET 4 : CARTE INTERACTIVE OPENSTREETMAP
# =====================================================================
with tab4:
    st.subheader("Carte des loyers médians à Dakar")

    c_map1, c_map2 = st.columns([1.2, 1])
    with c_map1:
        segment_carte = st.selectbox(
            "Filtrer par tranche de loyer",
            [
                "Tous les quartiers",
                "Accessible (< 400 000 FCFA)",
                "Intermédiaire (400 000 – 750 000 FCFA)",
                "Haut standing (≥ 750 000 FCFA)",
            ],
        )
    with c_map2:
        fond_carte = st.selectbox(
            "Fond de carte",
            ["OpenStreetMap", "CartoDB dark_matter", "Esri.WorldImagery"],
        )

    df_map = (
        df_gold.groupby("quartier")
        .agg(
            prix_median=("prix_fcfa", "median"),
            nb_annonces=("prix_fcfa", "count"),
            lat=("latitude", "mean"),
            lon=("longitude", "mean"),
        )
        .reset_index()
    )
    df_map = df_map[df_map["quartier"] != "Inconnu"].dropna(subset=["lat", "lon"])

    if segment_carte == "Accessible (< 400 000 FCFA)":
        df_map = df_map[df_map["prix_median"] < 400000]
    elif segment_carte == "Intermédiaire (400 000 – 750 000 FCFA)":
        df_map = df_map[(df_map["prix_median"] >= 400000) & (df_map["prix_median"] < 750000)]
    elif segment_carte == "Haut standing (≥ 750 000 FCFA)":
        df_map = df_map[df_map["prix_median"] >= 750000]

    carte_osm = folium.Map(location=[14.720, -17.465], zoom_start=12, tiles=None)
    if fond_carte == "Esri.WorldImagery":
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri",
            name="Satellite Esri",
        ).add_to(carte_osm)
    elif fond_carte == "CartoDB dark_matter":
        folium.TileLayer("CartoDB dark_matter", name="Sombre").add_to(carte_osm)
    else:
        folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(carte_osm)

    for _, r in df_map.iterrows():
        prix = float(r["prix_median"])
        if prix >= 750000:
            couleur = "#ef4444"
        elif prix >= 400000:
            couleur = "#f59e0b"
        else:
            couleur = "#3DDC97"

        popup_html = (
            f"<div style='font-family:sans-serif;min-width:170px;color:#0B1640;'>"
            f"<b>{r['quartier']}</b><br>"
            f"Loyer médian : <b>{int(prix):,} FCFA</b><br>"
            f"Annonces : <b>{int(r['nb_annonces'])}</b>"
            f"</div>"
        ).replace(",", " ")

        folium.CircleMarker(
            location=[r["lat"], r["lon"]],
            radius=6 + np.log1p(r["nb_annonces"]) * 2.4,
            popup=folium.Popup(popup_html, max_width=240),
            tooltip=f"{r['quartier']} — {int(prix):,} FCFA".replace(",", " "),
            color=couleur,
            fill=True,
            fill_color=couleur,
            fill_opacity=0.82,
        ).add_to(carte_osm)

    st_folium(carte_osm, use_container_width=True, height=520)
    st.caption("🟢 < 400k FCFA | 🟠 400k à 750k FCFA | 🔴 ≥ 750k FCFA — Fond cartographique : OpenStreetMap.")