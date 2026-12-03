import json
import os
import time
from math import asin, cos, radians, sin, sqrt

import folium
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from google.genai.errors import APIError
from streamlit_folium import st_folium

# =====================================================================
# 1. CONFIGURATION & DESIGN MODERNE
# =====================================================================
st.set_page_config(
    page_title="Dakar Immo AI - Intelligence Immobilière",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
    }
    .main-title {
        font-size: 32px;
        color: #38bdf8;
        font-weight: 800;
        margin-bottom: 4px;
    }
    .sub-title {
        font-size: 15px;
        color: #94a3b8;
        margin-bottom: 18px;
    }
    .info-box {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 14px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1e293b;
        color: #cbd5e1;
        border-radius: 8px 8px 0 0;
        padding: 10px 16px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0284c7 !important;
        color: #ffffff !important;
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
    st.markdown("### ⚙️ Moteur IA (Multi-LLM)")
    fournisseur_llm = st.selectbox(
        "Fournisseur actif",
        ["Auto (Gemini → Groq)", "Gemini", "Groq"],
        index=0,
        help="En mode Auto, si Gemini renvoie une erreur 503 ou 429, l'application bascule automatiquement sur Groq.",
    )

    if not os.environ.get("GEMINI_API_KEY"):
        cle_gem = st.text_input(
            "Clé API Gemini (`GEMINI_API_KEY`)",
            type="password",
            value=st.session_state.get("gemini_api_key", ""),
        )
        if cle_gem:
            st.session_state["gemini_api_key"] = cle_gem.strip()
    else:
        st.success("Clé Gemini détectée (env).")

    if not os.environ.get("GROQ_API_KEY"):
        cle_grq = st.text_input(
            "Clé API Groq (`GROQ_API_KEY`)",
            type="password",
            value=st.session_state.get("groq_api_key", ""),
            help="Clé gratuite sur console.groq.com pour utiliser Llama 3.3 70B.",
        )
        if cle_grq:
            st.session_state["groq_api_key"] = cle_grq.strip()
    else:
        st.success("Clé Groq détectée (env).")

    st.divider()
    st.markdown("### 📊 Base Gold Active")
    st.metric("Annonces analysées", f"{len(df_gold):,}".replace(",", " "))
    st.metric("Loyer médian global", f"{int(df_gold['prix_fcfa'].median()):,}".replace(",", " ") + " FCFA")
    st.caption("Modèle champion : LightGBM v2 ($R^2 = 0.7154$, MAE ≈ 170k FCFA)")


# =====================================================================
# 3. FONCTIONS MÉTIER, GÉOGRAPHIE, SCRAPING & APPELS LLM
# =====================================================================
quartiers_coords = (
    df_gold.groupby("quartier")[["latitude", "longitude"]].mean().to_dict(orient="index")
)
quartiers_medians = df_gold.groupby("quartier")["prix_fcfa"].median().to_dict()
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
    """Retourne (texte_genere, moteur_effectivement_utilise)."""
    gemini_client = get_gemini_client()
    groq_key = get_groq_key()

    if fournisseur == "Groq":
        if not groq_key:
            raise ValueError("Clé API Groq manquante (`GROQ_API_KEY`).")
        return appeler_groq_messages(messages, groq_key, json_mode=json_mode), f"Groq ({GROQ_MODEL})"

    # Construction du prompt et système pour Gemini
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
        return texte, f"Groq ({GROQ_MODEL} - repli auto)"

    if dernier_err:
        raise dernier_err
    raise ValueError("Aucune clé API valide trouvée. Ajoutez une clé Gemini ou Groq dans la barre latérale.")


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
# 4. EN-TÊTE & NAVIGATION
# =====================================================================
st.markdown('<p class="main-title">🏠 Dakar Immo AI</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Plateforme d\'estimation ML, d\'audit d\'annonces par lien et de conseil conversationnel sur le marché locatif de Dakar</p>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🔮 Estimateur ML",
        "🔗 Audit d'Annonce par Lien",
        "💬 Recommandateur & Chat IA",
        "🗺️ Carte OpenStreetMap",
    ]
)

# =====================================================================
# ONGLET 1 : ESTIMATEUR ML (LIGHTGBM V2)
# =====================================================================
with tab1:
    col_input, col_results = st.columns([1.1, 0.9])

    with col_input:
        st.subheader("📝 Caractéristiques du Bien")
        default_idx = quartiers_liste.index("Ouakam") if "Ouakam" in quartiers_liste else 0
        quartier_sel = st.selectbox("Quartier", options=quartiers_liste, index=default_idx, key="est_q")

        c1, c2 = st.columns(2)
        with c1:
            nb_pieces = st.number_input("Nombre de Pièces", min_value=1, max_value=10, value=2, key="est_p")
            nb_bains = st.number_input("Salles de Bain", min_value=1, max_value=8, value=1, key="est_b")
        with c2:
            is_meuble = st.selectbox("Meublé ?", [0, 1], format_func=lambda x: "Oui" if x == 1 else "Non", key="est_m")
            type_bien = st.selectbox("Type de Bien", ["Appartement", "Villa", "Studio"], key="est_t")

        st.markdown("**Équipements & Standing :**")
        eq1, eq2, eq3 = st.columns(3)
        with eq1:
            has_piscine = st.checkbox("Piscine", value=False, key="est_pisc")
            has_parking = st.checkbox("Parking / Garage", value=False, key="est_park")
        with eq2:
            has_ascenseur = st.checkbox("Ascenseur", value=False, key="est_asc")
            has_securite = st.checkbox("Sécurité H24", value=False, key="est_sec")
        with eq3:
            has_vue_mer = st.checkbox("Vue sur Mer", value=False, key="est_mer")
            has_groupe = st.checkbox("Groupe Électrogène", value=False, key="est_grp")

    df_in = construire_features_bien(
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
    )
    pred_prix = int(model_pipeline.predict(df_in)[0])
    mae_v2 = 170000
    borne_basse = max(25000, pred_prix - mae_v2)
    borne_haute = pred_prix + mae_v2
    med_local = int(quartiers_medians.get(quartier_sel, 500000))

    with col_results:
        st.subheader("💡 Estimation du Modèle Champion (LightGBM v2)")
        st.metric("Loyer Mensuel Estimé", f"{pred_prix:,} FCFA".replace(",", " "))
        st.caption(
            f"Fourchette d'incertitude indicative (MAE ≈ 170k FCFA) : "
            f"**{borne_basse:,} FCFA** à **{borne_haute:,} FCFA**".replace(",", " ")
        )
        st.divider()
        st.write(f"• Loyer médian observé à **{quartier_sel}** : `{med_local:,} FCFA`".replace(",", " "))

        if med_local > 0:
            diff_pct = round((pred_prix - med_local) / med_local * 100, 1)
            if diff_pct > 0:
                st.info(f"Estimation **+{diff_pct}% au-dessus** de la médiane observée à {quartier_sel}.")
            else:
                st.success(f"Estimation **{diff_pct}% en-dessous** de la médiane observée à {quartier_sel}.")

        st.caption(
            "Rappel terrain : les appellations locales (*mini-studio*, *studio*, *appartement*) et l'état réel de finition "
            "influencent fortement les loyers observés sur place."
        )


# =====================================================================
# ONGLET 2 : AUDIT D'ANNONCE PAR LIEN URL (AVEC REPLI TEXTE + MULTI-LLM)
# =====================================================================
with tab2:
    st.subheader("🔗 Vérifier le Prix d'une Annonce à partir de son Lien")
    st.write(
        "Collez un lien d'annonce (Expat-Dakar, CoinAfrique, etc.) ou son texte complet : "
        "l'IA extrait les critères, estime le loyer avec LightGBM v2 et compare au prix affiché."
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
                st.success("Contenu récupéré (si la description complète manque, complétez-la ci-dessous).")

    texte_audit = st.text_area(
        "Contenu de l'annonce (rempli via le lien ou collable manuellement / depuis WhatsApp)",
        value=st.session_state.get("texte_annonce_audit", ""),
        height=160,
        key="texte_annonce_audit",
    )

    if st.button("Auditer cette annonce avec LightGBM + IA", type="primary"):
        if not texte_audit.strip():
            st.warning("Ajoutez d'abord un lien ou le texte d'une annonce.")
        else:
            with st.spinner("Extraction des critères, prédiction ML et rédaction du verdict..."):
                try:
                    infos, moteur_extract = extraire_infos_annonce(texte_audit, fournisseur_llm)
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
                    m2.metric("Estimation LightGBM v2", f"{prix_ml:,} FCFA".replace(",", " "))
                    if isinstance(prix_demande, (int, float)) and prix_demande > 0:
                        ecart_pct = round((prix_demande - prix_ml) / prix_ml * 100, 1)
                        m3.metric(
                            "Prix affiché sur l'annonce",
                            f"{int(prix_demande):,} FCFA".replace(",", " "),
                            delta=f"{ecart_pct:+.1f}% vs ML",
                            delta_color="inverse",
                        )
                    else:
                        m3.metric("Prix affiché sur l'annonce", "Non détecté")

                    prompt_verdict = f"""
Tu es un expert du marché locatif à Dakar. Voici les données d'une annonce analysée :
- Informations extraites : {json.dumps(infos, ensure_ascii=False)}
- Prix estimé par le modèle LightGBM v2 : {prix_ml:,} FCFA
- Médiane observée dans le quartier ({infos.get('quartier', 'Inconnu')}) : {int(quartiers_medians.get(infos.get('quartier', ''), 500000)):,} FCFA

Rédige une analyse concise en français :
1. Verdict sur le prix (cohérent, élevé ou intéressant par rapport au marché local).
2. Points de vigilance terrain à Dakar (finition, vocabulaire mini-studio/studio/appartement, conditions d'entrée / caution, charges).
3. Argumentaire de négociation si le prix semble au-dessus du marché.
"""
                    verdict_txt, moteur_verdict = generer_reponse_multi_llm(
                        [{"role": "user", "content": prompt_verdict}],
                        fournisseur=fournisseur_llm,
                        json_mode=False,
                    )
                    st.caption(f"Moteur IA utilisé : `{moteur_verdict}`")
                    st.markdown('<div class="info-box">', unsafe_allow_html=True)
                    st.markdown(verdict_txt)
                    st.markdown("</div>", unsafe_allow_html=True)

                except Exception as exc:
                    st.error(f"Erreur lors de l'audit : {exc}")


# =====================================================================
# ONGLET 3 : RECOMMANDATEUR PAR BUDGET + CHAT IA DIRECT
# =====================================================================
with tab3:
    st.subheader("💬 Recommandateur par Budget & Chat Direct avec l'IA")

    col_f1, col_f2, col_f3 = st.columns([1, 1, 1])
    with col_f1:
        budget_min = st.number_input(
            "Budget Minimum (FCFA)", min_value=25000, max_value=5000000, value=120000, step=25000, key="b_min"
        )
    with col_f2:
        budget_max = st.number_input(
            "Budget Maximum (FCFA)", min_value=30000, max_value=10000000, value=350000, step=25000, key="b_max"
        )
    with col_f3:
        filtre_meuble = st.selectbox(
            "Type de location",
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
        st.markdown(f"**{len(df_budget)} annonces** trouvées dans cette tranche.")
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
            st.markdown("#### Discuter avec le Conseiller Immo IA")
        with c_chat_btn:
            if st.button("Réinitialiser", key="reset_chat"):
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
Tu t'appuies sur les statistiques réelles du dataset Gold ({len(df_gold)} annonces) et sur les réalités du terrain :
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
                        reponse_txt, moteur_chat = generer_reponse_multi_llm(
                            messages_api,
                            fournisseur=fournisseur_llm,
                            json_mode=False,
                        )
                        st.markdown(reponse_txt)
                        st.caption(f"Moteur : `{moteur_chat}`")
                    except Exception as exc:
                        reponse_txt = f"Erreur LLM : {exc}"
                        st.error(reponse_txt)

            st.session_state.messages_immo.append({"role": "assistant", "content": reponse_txt})


# =====================================================================
# ONGLET 4 : CARTE INTERACTIVE OPENSTREETMAP
# =====================================================================
with tab4:
    st.subheader("🗺️ Carte Interactive des Loyers Médians à Dakar (OpenStreetMap)")

    c_map1, c_map2 = st.columns([1.2, 1])
    with c_map1:
        segment_carte = st.selectbox(
            "Filtrer les quartiers selon leur loyer médian",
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
            ["OpenStreetMap", "CartoDB positron", "Esri.WorldImagery"],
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
    elif fond_carte == "CartoDB positron":
        folium.TileLayer("CartoDB positron", name="CartoDB Positron").add_to(carte_osm)
    else:
        folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(carte_osm)

    for _, r in df_map.iterrows():
        prix = float(r["prix_median"])
        if prix >= 750000:
            couleur = "#ef4444"
        elif prix >= 400000:
            couleur = "#f59e0b"
        else:
            couleur = "#22c55e"

        popup_html = (
            f"<div style='font-family:sans-serif;min-width:170px;color:#0f172a;'>"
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
            fill_opacity=0.78,
        ).add_to(carte_osm)

    st_folium(carte_osm, use_container_width=True, height=520)
    st.caption("🟢 < 400k FCFA | 🟠 400k à 750k FCFA | 🔴 ≥ 750k FCFA — Fond cartographique : OpenStreetMap.")