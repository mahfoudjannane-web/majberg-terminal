"""
╔══════════════════════════════════════════════════════════════════════════════╗
║      GEOPOLITICAL MACRO STRATEGY — CTA Energy & Gulf Markets               ║
║      Stratégie Global Macro focalisée sur les tensions Israël/Iran/US       ║
║                                                                              ║
║  Architecture :                                                              ║
║    1. NLP Géopolitique  → Score de sentiment VADER + Multiplicateur de crise ║
║    2. Black-Litterman   → Priors marché + Vues IA plafonnées à ±15%          ║
║    3. Optimisation      → Ratio de Sharpe maximum                            ║
║    4. Output            → Allocation CSV pour 100 000 €                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
# BYPASS SSL — OBLIGATOIRE sur macOS (certificats racine non configurés)
# Permet le téléchargement des ressources NLTK/VADER sans erreur SSL
# ─────────────────────────────────────────────────────────────────────────────
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS STANDARD
# ─────────────────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import os
import json
import logging
import datetime
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS FINANCIERS
# ─────────────────────────────────────────────────────────────────────────────
import yfinance as yf
from pypfopt import (
    EfficientFrontier,
    BlackLittermanModel,
    risk_models,
    expected_returns,
    black_litterman,
)
from pypfopt.black_litterman import market_implied_risk_aversion

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS NLP — VADER (téléchargement automatique si absent)
# ─────────────────────────────────────────────────────────────────────────────
import nltk
nltk.download("vader_lexicon", quiet=True)
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION DU LOGGER
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("GeopoliticalMacro")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — PARAMÈTRES GLOBAUX DE LA STRATÉGIE
# ══════════════════════════════════════════════════════════════════════════════

# Univers d'investissement : Energy & Gulf Markets
TICKERS: List[str] = [
    "CL=F",   # Crude Oil WTI  — Référence US, très sensible aux sanctions Iran
    "BZ=F",   # Brent Crude    — Référence mondiale, impact direct détroit d'Ormuz
    "NG=F",   # Natural Gas    — Corrélé aux conflits en Europe de l'Est & Moyen-Orient
    "XLE",    # Energy SPDR    — Actions du secteur (moins volatile que les futures)
    "KSA",    # MSCI Saudi     — Proxy direct du marché du Golfe / géopolitique OPEC+
]

# Capital à allouer (en euros)
CAPITAL_TOTAL_EUR: float = 100_000.0

# Historique de prix pour la matrice de covariance (3 ans)
LOOKBACK_YEARS: int = 3

# Taux sans risque annualisé (proxy : OAT française 10 ans ≈ 3.5%)
RISK_FREE_RATE: float = 0.035

# Aversion au risque de marché (paramètre δ de Black-Litterman)
# Valeur standard = 2.5 ; on monte à 3.0 car les matières premières sont plus volatiles
MARKET_RISK_AVERSION: float = 3.0

# Plafond absolu de l'impact des vues IA sur les retours espérés (±15%)
# Évite la sur-allocation sur un seul signal de presse
VIEW_CAP_ABS: float = 0.15

# Paramètre τ (tau) de Black-Litterman — incertitude sur les priors
# Valeur standard ≈ 0.05 ; légèrement augmentée pour plus de réactivité aux vues
TAU: float = 0.07

# Poids de marché fallback pour les contrats à terme (pas de market cap disponible)
# Représente une pondération équipondérée normalisée
FALLBACK_WEIGHTS: Dict[str, float] = {
    "CL=F": 0.25,   # WTI : plus grande liquidité mondiale
    "BZ=F": 0.25,   # Brent : référence pricing international
    "NG=F": 0.15,   # Gas : marché plus fragmenté
    "XLE":  0.20,   # ETF actions : plus stable
    "KSA":  0.15,   # ETF Golfe : liquidité moindre
}

# ──────────────────────────────────────────────────────────────────────────────
# DICTIONNAIRE DU MULTIPLICATEUR GÉOPOLITIQUE
# Chaque mot-clé augmente le poids du signal de sentiment.
# Logique : une news mentionnant "Hormuz" + "strike" est BIEN plus impactante
# pour le prix du pétrole qu'une news générique sur la demande énergétique.
# ──────────────────────────────────────────────────────────────────────────────
GEOPOLITICAL_KEYWORDS: Dict[str, float] = {
    # Acteurs directs — fort impact
    "iran":          2.5,
    "israel":        2.5,
    "iranian":       2.5,
    "israeli":       2.5,
    "irgc":          3.0,   # Corps des gardiens de la révolution islamique
    "hezbollah":     2.8,
    "hamas":         2.8,
    "houthi":        2.5,
    "houthis":       2.5,

    # Actions militaires — impact maximal
    "strike":        3.0,
    "airstrike":     3.0,
    "attack":        2.8,
    "missile":       3.0,
    "missiles":      3.0,
    "drone":         2.5,
    "nuclear":       3.5,   # Toute mention nucléaire = signal extrême
    "warhead":       3.5,
    "war":           3.0,
    "conflict":      2.5,
    "escalation":    2.8,
    "retaliation":   2.8,

    # Géographie stratégique — impact sur l'approvisionnement
    "hormuz":        3.5,   # Détroit d'Ormuz : 20% du pétrole mondial passe ici
    "strait":        2.5,
    "gulf":          2.0,
    "persian":       2.0,
    "red sea":       2.5,
    "suez":          2.5,

    # Politique énergétique — impact modéré
    "sanctions":     2.5,
    "embargo":       2.5,
    "opec":          2.0,
    "opec+":         2.2,
    "production cut":2.0,
    "supply":        1.5,
    "disruption":    2.2,

    # Acteurs américains / internationaux
    "pentagon":      2.0,
    "nato":          1.8,
    "us troops":     2.3,
    "us military":   2.3,
    "white house":   1.5,
    "benjamin netanyahu": 2.0,
    "khamenei":      2.5,

    # Mots de crise générale
    "crisis":        2.0,
    "tension":       1.8,
    "tensions":      1.8,
    "ceasefire":    -1.5,   # Négatif car réduit la prime de risque
    "deal":         -1.2,   # Accord = réduction des tensions
    "agreement":    -1.2,
    "negotiation":  -1.0,
}

# Multiplicateur par défaut (texte sans mot-clé géopolitique)
DEFAULT_MULTIPLIER: float = 1.0

# Multiplicateur maximum (évite les valeurs aberrantes avec cumul de mots-clés)
MAX_MULTIPLIER: float = 5.0


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — MOTEUR NLP GÉOPOLITIQUE
# ══════════════════════════════════════════════════════════════════════════════

def compute_geopolitical_multiplier(text: str) -> float:
    """
    Calcule le multiplicateur géopolitique d'un texte.

    Algorithme :
        - Normalise le texte en minuscules
        - Cherche chaque mot-clé géopolitique dans le texte
        - Cumule les multiplicateurs trouvés
        - Plafonne à MAX_MULTIPLIER pour éviter les valeurs extrêmes

    Les multiplicateurs négatifs (ex: "ceasefire") RÉDUISENT l'impact global,
    capturant la logique économique : un accord de paix réduit la prime de risque
    sur le pétrole.

    Args:
        text: Titre ou résumé de l'article de presse

    Returns:
        Multiplicateur flottant (1.0 = neutre, >1.0 = signal géopolitique fort)
    """
    if not text or not isinstance(text, str):
        return DEFAULT_MULTIPLIER

    text_lower = text.lower()
    cumulated_multiplier = DEFAULT_MULTIPLIER

    for keyword, multiplier in GEOPOLITICAL_KEYWORDS.items():
        if keyword in text_lower:
            if multiplier > 0:
                cumulated_multiplier += (multiplier - 1.0)
            else:
                # Les mots-clés apaisants réduisent le multiplicateur
                cumulated_multiplier += multiplier

    # Clamp entre 0.1 et MAX_MULTIPLIER
    return float(np.clip(cumulated_multiplier, 0.1, MAX_MULTIPLIER))


def extract_article_title(article: dict) -> Optional[str]:
    """
    Extrait le titre d'un article Yahoo Finance de manière robuste.

    Yahoo Finance modifie parfois sa structure JSON entre les versions :
        - Ancienne API : article['title']
        - Nouvelle API : article['content']['title']

    Args:
        article: Dictionnaire brut retourné par yfinance

    Returns:
        Titre de l'article ou None si introuvable
    """
    try:
        # Format 1 — Ancienne structure (la plus courante)
        if "title" in article:
            return str(article["title"])
    except (KeyError, TypeError):
        pass

    try:
        # Format 2 — Nouvelle structure imbriquée
        if "content" in article and isinstance(article["content"], dict):
            if "title" in article["content"]:
                return str(article["content"]["title"])
    except (KeyError, TypeError):
        pass

    try:
        # Format 3 — Structure via 'body' (parfois utilisé pour les résumés)
        if "summary" in article:
            return str(article["summary"])[:200]  # Tronqué à 200 chars
    except (KeyError, TypeError):
        pass

    return None


def analyze_sentiment_for_ticker(
    ticker: str,
    sia: SentimentIntensityAnalyzer,
    max_articles: int = 20,
) -> Tuple[float, int, float]:
    """
    Analyse le sentiment géopolitique des actualités pour un ticker donné.

    Pipeline :
        1. Récupère les news via yfinance
        2. Extrait les titres avec gestion d'erreur robuste
        3. Calcule le score VADER (compound : -1 très négatif → +1 très positif)
        4. Applique le multiplicateur géopolitique
        5. Moyenne les scores pondérés

    Args:
        ticker:       Symbole Yahoo Finance (ex: "CL=F")
        sia:          Instance de SentimentIntensityAnalyzer VADER
        max_articles: Nombre max d'articles à analyser

    Returns:
        Tuple (score_moyen_pondéré, nb_articles_analysés, multiplicateur_moyen)
    """
    log.info(f"  📰 Récupération des news pour {ticker}...")

    try:
        ticker_obj = yf.Ticker(ticker)
        news_list = ticker_obj.news

        if not news_list:
            log.warning(f"  ⚠️  Aucune news trouvée pour {ticker}")
            return 0.0, 0, 1.0

    except Exception as e:
        log.error(f"  ❌ Erreur récupération news {ticker}: {e}")
        return 0.0, 0, 1.0

    weighted_scores: List[float] = []
    multipliers: List[float] = []
    articles_processed = 0

    for article in news_list[:max_articles]:
        # Extraction robuste du titre
        title = extract_article_title(article)

        if not title:
            log.debug(f"     Titre introuvable dans: {list(article.keys())}")
            continue

        try:
            # Score VADER : compound ∈ [-1, 1]
            vader_scores = sia.polarity_scores(title)
            compound_score = vader_scores["compound"]

            # Multiplicateur géopolitique basé sur le titre
            geo_multiplier = compute_geopolitical_multiplier(title)

            # Score pondéré = sentiment × impact géopolitique
            # Note : on préserve le signe du sentiment (négatif = bearish)
            weighted_score = compound_score * geo_multiplier

            weighted_scores.append(weighted_score)
            multipliers.append(geo_multiplier)
            articles_processed += 1

            if geo_multiplier > 2.0:
                log.info(
                    f"  🚨 Signal géopolitique FORT détecté | "
                    f"Mult={geo_multiplier:.1f} | "
                    f"Sentiment={compound_score:+.3f} | "
                    f"\"{title[:80]}...\""
                )

        except Exception as e:
            log.debug(f"     Erreur analyse article: {e}")
            continue

    if not weighted_scores:
        return 0.0, 0, 1.0

    avg_weighted_score = float(np.mean(weighted_scores))
    avg_multiplier = float(np.mean(multipliers))

    log.info(
        f"  ✅ {ticker}: {articles_processed} articles | "
        f"Score moyen={avg_weighted_score:+.4f} | "
        f"Multiplicateur moyen={avg_multiplier:.2f}x"
    )

    return avg_weighted_score, articles_processed, avg_multiplier


def generate_nlp_views(
    tickers: List[str],
    sia: SentimentIntensityAnalyzer,
) -> Dict[str, float]:
    """
    Génère les "Vues" (Views) pour Black-Litterman à partir de l'analyse NLP.

    Logique de conversion sentiment → view :
        - Score NLP pondéré (ex: +0.8 pour WTI après news de frappe iranienne)
        - Conversion en retour annuel espéré : score × 30% (scaling factor)
          Justification : un score maximal (+1.0 × mult 5.0 = 5.0) → 30% de retour
          semble réaliste pour un choc géopolitique extrême sur le pétrole.
        - Plafonnement à VIEW_CAP_ABS (±15%) pour la robustesse

    Args:
        tickers: Liste des tickers à analyser
        sia:     Analyseur VADER initialisé

    Returns:
        Dictionnaire {ticker: vue_retour_annualisé}
    """
    log.info("\n" + "─" * 60)
    log.info("🔍 ANALYSE NLP GÉOPOLITIQUE — GÉNÉRATION DES VUES")
    log.info("─" * 60)

    views: Dict[str, float] = {}

    # Facteur de scaling : convertit score NLP → retour annualisé
    # Calibré sur données historiques : chocs géopolitiques majeurs
    # (ex: attaque sur Aramco 2019 → +15% WTI en 1 jour)
    SCALING_FACTOR = 0.30

    for ticker in tickers:
        avg_score, n_articles, avg_mult = analyze_sentiment_for_ticker(ticker, sia)

        if n_articles == 0:
            log.warning(f"  ⚠️  {ticker}: Aucun article — vue neutre assignée (0%)")
            views[ticker] = 0.0
            continue

        # Conversion en view de retour
        raw_view = avg_score * SCALING_FACTOR

        # Plafonnement à ±VIEW_CAP_ABS pour éviter les sur-allocations
        capped_view = float(np.clip(raw_view, -VIEW_CAP_ABS, VIEW_CAP_ABS))

        if abs(raw_view) > VIEW_CAP_ABS:
            log.warning(
                f"  ⚡ Vue pour {ticker} plafonnée: "
                f"{raw_view:+.2%} → {capped_view:+.2%}"
            )

        views[ticker] = capped_view

        log.info(
            f"  📊 Vue finale {ticker}: {capped_view:+.2%} "
            f"(brute={raw_view:+.2%}, articles={n_articles})"
        )

    return views


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — MOTEUR QUANTITATIF BLACK-LITTERMAN
# ══════════════════════════════════════════════════════════════════════════════

def fetch_price_history(tickers: List[str], years: int) -> pd.DataFrame:
    """
    Récupère l'historique de prix ajustés sur N années.

    Traitement des données manquantes :
        - Forward fill puis backward fill pour les jours fériés
        - Suppression des colonnes avec >20% de NaN (actif trop illiquide)

    Args:
        tickers: Liste des tickers
        years:   Nombre d'années d'historique

    Returns:
        DataFrame des prix de clôture ajustés (colonnes = tickers)
    """
    log.info("\n" + "─" * 60)
    log.info(f"📈 RÉCUPÉRATION DES PRIX — {years} ans d'historique")
    log.info("─" * 60)

    end_date = datetime.datetime.today()
    start_date = end_date - datetime.timedelta(days=years * 365)

    try:
        raw_data = yf.download(
            tickers,
            start=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d"),
            auto_adjust=True,
            progress=False,
        )

        # Extraction des prix de clôture
        if isinstance(raw_data.columns, pd.MultiIndex):
            prices = raw_data["Close"]
        else:
            prices = raw_data[["Close"]]
            prices.columns = tickers

        # Traitement des données manquantes
        prices = prices.ffill().bfill()

        # Suppression des colonnes trop lacunaires (>20% NaN)
        nan_pct = prices.isna().mean()
        valid_tickers = nan_pct[nan_pct < 0.20].index.tolist()
        if len(valid_tickers) < len(tickers):
            removed = set(tickers) - set(valid_tickers)
            log.warning(f"  ⚠️  Tickers exclus (trop de NaN): {removed}")

        prices = prices[valid_tickers].dropna()

        log.info(f"  ✅ Données récupérées: {len(prices)} jours | {len(prices.columns)} actifs")
        log.info(f"     Période: {prices.index[0].date()} → {prices.index[-1].date()}")

        return prices

    except Exception as e:
        log.error(f"  ❌ Erreur téléchargement données: {e}")
        raise


def compute_market_weights(tickers: List[str]) -> pd.Series:
    """
    Calcule les poids de marché pour les priors Black-Litterman.

    Problème spécifique aux CTA :
        Les contrats à terme (CL=F, BZ=F, NG=F) n'ont pas de 'marketCap'
        car ce sont des dérivés, pas des actions. On applique alors une logique
        de fallback :
            1. Tenter de récupérer la capitalisation boursière (pour XLE, KSA)
            2. Fallback sur FALLBACK_WEIGHTS prédéfinis pour les futures
            3. Normalisation pour que la somme = 1

    Args:
        tickers: Liste des tickers actifs

    Returns:
        Series des poids de marché normalisés
    """
    log.info("\n" + "─" * 60)
    log.info("⚖️  CALCUL DES POIDS DE MARCHÉ (Prior Black-Litterman)")
    log.info("─" * 60)

    weights = {}

    for ticker in tickers:
        try:
            ticker_obj = yf.Ticker(ticker)
            info = ticker_obj.info

            market_cap = info.get("marketCap", None)

            if market_cap and market_cap > 0:
                weights[ticker] = float(market_cap)
                log.info(f"  📊 {ticker}: Market Cap = ${market_cap / 1e9:.1f}B")
            else:
                # Fallback pour les contrats à terme
                fallback = FALLBACK_WEIGHTS.get(ticker, 1.0 / len(tickers))
                weights[ticker] = fallback * 1e10  # Normalisation fictive
                log.info(f"  🔄 {ticker}: Fallback weight = {fallback:.2%}")

        except Exception as e:
            log.warning(f"  ⚠️  {ticker}: Erreur récupération info ({e}) → Fallback")
            fallback = FALLBACK_WEIGHTS.get(ticker, 1.0 / len(tickers))
            weights[ticker] = fallback * 1e10

    # Normalisation → somme = 1
    weights_series = pd.Series(weights)
    weights_normalized = weights_series / weights_series.sum()

    log.info("\n  Poids de marché normalisés:")
    for ticker, w in weights_normalized.items():
        log.info(f"    {ticker:8s}: {w:.4%}")

    return weights_normalized


def run_black_litterman(
    prices: pd.DataFrame,
    market_weights: pd.Series,
    nlp_views: Dict[str, float],
) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Exécute le modèle Black-Litterman complet.

    Étapes :
        1. Calcul de la matrice de covariance (méthode Ledoit-Wolf pour stabilité)
        2. Calcul des retours implicites du marché (Prior π)
        3. Construction de la matrice P et du vecteur Q (views NLP)
        4. Intégration des views avec le modèle BL
        5. Retour des retours ajustés et de la covariance

    Note sur Ledoit-Wolf :
        Les matières premières ont des covariances très instables.
        Ledoit-Wolf applique un "shrinkage" pour stabiliser la matrice,
        évitant les allocations extrêmes dues à des corrélations spurieuses.

    Args:
        prices:         DataFrame des prix historiques
        market_weights: Poids de marché normalisés
        nlp_views:      Vues générées par le NLP (retours annualisés)

    Returns:
        Tuple (retours_BL, covariance)
    """
    log.info("\n" + "─" * 60)
    log.info("🧮 MODÈLE BLACK-LITTERMAN")
    log.info("─" * 60)

    # ── Étape 1 : Matrice de covariance (Ledoit-Wolf Shrinkage) ──────────────
    cov_matrix = risk_models.CovarianceShrinkage(prices).ledoit_wolf()
    log.info("  ✅ Matrice de covariance calculée (Ledoit-Wolf Shrinkage)")

    # ── Étape 2 : Retours implicites du marché (Prior π) ────────────────────
    # π = δ × Σ × w_market  (formule standard Black-Litterman)
    prior_returns = black_litterman.market_implied_prior_returns(
        market_weights,
        MARKET_RISK_AVERSION,
        cov_matrix,
        risk_free_rate=RISK_FREE_RATE,
    )
    log.info("\n  Prior Returns (retours implicites du marché):")
    for ticker, ret in prior_returns.items():
        log.info(f"    {ticker:8s}: {ret:+.4%}")

    # ── Étape 3 : Construction des vues NLP ─────────────────────────────────
    # Filtrage des vues sur les tickers disponibles dans les prix
    available_tickers = prices.columns.tolist()
    filtered_views = {t: v for t, v in nlp_views.items() if t in available_tickers}

    # Vues absolues : on prédit un retour spécifique pour chaque actif
    # (alternative : vues relatives "A surperformera B")
    # Matrice P (identité car vues absolues sur chaque actif séparément)
    # Vecteur Q (les retours prédits par le NLP)

    log.info("\n  Views NLP (retours prédits par l'algorithme géopolitique):")
    view_dict = {}
    for ticker in available_tickers:
        view = filtered_views.get(ticker, 0.0)
        view_dict[ticker] = view
        log.info(f"    {ticker:8s}: {view:+.4%}")

    # ── Étape 4 : Modèle Black-Litterman ────────────────────────────────────
    bl_model = BlackLittermanModel(
        cov_matrix,
        pi=prior_returns,
        absolute_views=view_dict,
        tau=TAU,
        risk_free_rate=RISK_FREE_RATE,
    )

    # Retours posteriori (fusion Prior + Views)
    bl_returns = bl_model.bl_returns()
    bl_cov = bl_model.bl_cov()

    log.info("\n  Retours Black-Litterman (Prior ajusté par les Views NLP):")
    for ticker, ret in bl_returns.items():
        prior = prior_returns.get(ticker, 0)
        delta = ret - prior
        log.info(
            f"    {ticker:8s}: {ret:+.4%}  "
            f"(Prior: {prior:+.4%}, ΔView: {delta:+.4%})"
        )

    return bl_returns, bl_cov


def optimize_portfolio(
    bl_returns: pd.Series,
    bl_cov: pd.DataFrame,
) -> Dict[str, float]:
    """
    Optimise le portefeuille pour le ratio de Sharpe maximum.

    Contraintes :
        - Long-only (pas de ventes à découvert sur les futures sans broker adapté)
        - Somme des poids = 1
        - Poids individuels ∈ [0%, 60%] pour éviter la concentration excessive
          (60% max sur une seule position est déjà agressif pour un CTA)

    Args:
        bl_returns: Retours espérés issus de Black-Litterman
        bl_cov:     Matrice de covariance Black-Litterman

    Returns:
        Dictionnaire {ticker: poids_optimal}
    """
    log.info("\n" + "─" * 60)
    log.info("🎯 OPTIMISATION — RATIO DE SHARPE MAXIMUM")
    log.info("─" * 60)

    ef = EfficientFrontier(
        bl_returns,
        bl_cov,
        weight_bounds=(0, 0.60),   # Long-only, max 60% par position
    )

    # Optimisation pour le Sharpe maximum
    try:
        # On essaie d'abord la stratégie offensive (Max Sharpe) avec un taux sans risque à 0%
        optimal_weights = ef.max_sharpe(risk_free_rate=0.0)
    except ValueError:
        # Si le marché s'effondre (tout est dans le rouge), on passe en mode Survie
        print("\n⚠️ ALERTE : Marché extrêmement baissier détecté.")
        print("⚠️ Impossible de battre le taux sans risque. Passage en stratégie de survie (Min Volatilité).")
        optimal_weights = ef.min_volatility()

    # Nettoyage des poids proches de 0 (< 1% → 0 pour lisibilité)
    cleaned_weights = ef.clean_weights(cutoff=0.01, rounding=4)

    # Performance du portefeuille
    perf = ef.portfolio_performance(
        risk_free_rate=RISK_FREE_RATE,
        verbose=False,
    )

    log.info(f"\n  📈 Performance du portefeuille optimisé:")
    log.info(f"    Retour espéré annuel : {perf[0]:+.2%}")
    log.info(f"    Volatilité annuelle  : {perf[1]:.2%}")
    log.info(f"    Ratio de Sharpe      : {perf[2]:.4f}")

    return dict(cleaned_weights)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — GÉNÉRATION DU RAPPORT D'ALLOCATION
# ══════════════════════════════════════════════════════════════════════════════

# Mapping des tickers vers des descriptions lisibles
TICKER_DESCRIPTIONS = {
    "CL=F": "Crude Oil WTI Futures",
    "BZ=F": "Brent Crude Oil Futures",
    "NG=F": "Natural Gas Futures",
    "XLE":  "Energy Select Sector SPDR Fund",
    "KSA":  "iShares MSCI Saudi Arabia ETF",
}

def generate_allocation_report(
    weights: Dict[str, float],
    nlp_views: Dict[str, float],
    capital: float,
    output_path: str = "allocation_geopolitique.csv",
) -> pd.DataFrame:
    """
    Génère le rapport d'allocation finale en CSV.

    Format du CSV :
        - Séparateur : point-virgule (;) pour compatibilité Excel FR
        - Encodage : UTF-8-BOM pour affichage correct des accents dans Excel
        - Trié par montant décroissant
        - Actifs à 0% exclus

    Args:
        weights:     Poids optimisés {ticker: poids}
        nlp_views:   Vues NLP {ticker: vue_retour}
        capital:     Capital total à allouer (en EUR)
        output_path: Chemin du fichier CSV de sortie

    Returns:
        DataFrame du rapport (aussi affiché dans les logs)
    """
    log.info("\n" + "═" * 60)
    log.info("📋 GÉNÉRATION DU RAPPORT D'ALLOCATION FINALE")
    log.info("═" * 60)

    rows = []
    for ticker, weight in weights.items():
        if weight <= 0:
            continue

        montant_eur = weight * capital
        view = nlp_views.get(ticker, 0.0)

        rows.append({
            "Ticker":             ticker,
            "Description":        TICKER_DESCRIPTIONS.get(ticker, ticker),
            "Poids (%)":          round(weight * 100, 2),
            "Montant (EUR)":      round(montant_eur, 2),
            "Vue NLP (%/an)":     round(view * 100, 2),
            "Signal Géopolitique": "🚨 FORT" if abs(view) > 0.08 else (
                                   "⚡ MODÉRÉ" if abs(view) > 0.03 else
                                   "📊 FAIBLE"
            ),
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("Montant (EUR)", ascending=False).reset_index(drop=True)

    # ── Affichage console ────────────────────────────────────────────────────
    log.info(f"\n  Capital total : {capital:,.0f} EUR")
    log.info(f"  Nombre de positions : {len(df)}\n")

    header = f"  {'Ticker':<10} {'Description':<35} {'Poids':>8} {'Montant EUR':>14} {'Vue NLP':>10}"
    log.info(header)
    log.info("  " + "─" * (len(header) - 2))

    for _, row in df.iterrows():
        log.info(
            f"  {row['Ticker']:<10} "
            f"{row['Description']:<35} "
            f"{row['Poids (%)']:>7.2f}% "
            f"{row['Montant (EUR)']:>13,.2f}€ "
            f"{row['Vue NLP (%/an)']:>+9.2f}%"
        )

    capital_alloue = df["Montant (EUR)"].sum()
    log.info("  " + "─" * (len(header) - 2))
    log.info(f"  {'TOTAL':<10} {'':<35} {df['Poids (%)'].sum():>7.2f}% {capital_alloue:>13,.2f}€")

    # ── Export CSV ───────────────────────────────────────────────────────────
    # Métadonnées dans les premières lignes pour traçabilité
    metadata_rows = [
        {"Ticker": "# RAPPORT D'ALLOCATION GÉOPOLITIQUE", "Description": "", "Poids (%)": "", "Montant (EUR)": "", "Vue NLP (%/an)": "", "Signal Géopolitique": ""},
        {"Ticker": f"# Généré le : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", "Description": "", "Poids (%)": "", "Montant (EUR)": "", "Vue NLP (%/an)": "", "Signal Géopolitique": ""},
        {"Ticker": f"# Capital total : {capital:,.0f} EUR", "Description": "", "Poids (%)": "", "Montant (EUR)": "", "Vue NLP (%/an)": "", "Signal Géopolitique": ""},
        {"Ticker": f"# Stratégie : Global Macro — Tensions Israël/Iran/US", "Description": "", "Poids (%)": "", "Montant (EUR)": "", "Vue NLP (%/an)": "", "Signal Géopolitique": ""},
        {"Ticker": "# ─────────────────────────────────────────────────────", "Description": "", "Poids (%)": "", "Montant (EUR)": "", "Vue NLP (%/an)": "", "Signal Géopolitique": ""},
    ]

    meta_df = pd.DataFrame(metadata_rows)
    final_df = pd.concat([meta_df, df], ignore_index=True)

    final_df.to_csv(
        output_path,
        sep=";",
        index=False,
        encoding="utf-8-sig",  # BOM pour Excel français
    )

    log.info(f"\n  ✅ Rapport exporté : {output_path}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — POINT D'ENTRÉE PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def main():
    """
    Pipeline principal d'exécution de la stratégie géopolitique.

    Ordre d'exécution :
        1. Initialisation VADER
        2. Analyse NLP géopolitique → génération des vues
        3. Récupération des données de marché (3 ans)
        4. Calcul des poids de marché (avec fallback pour les futures)
        5. Modèle Black-Litterman (fusion Prior + Views)
        6. Optimisation Sharpe maximum
        7. Export CSV de l'allocation finale
    """
    log.info("═" * 60)
    log.info("🌍 GEOPOLITICAL MACRO STRATEGY — CTA Energy & Gulf")
    log.info("   Tensions Israël / Iran / États-Unis")
    log.info(f"   Capital : {CAPITAL_TOTAL_EUR:,.0f} EUR")
    log.info(f"   Univers : {', '.join(TICKERS)}")
    log.info("═" * 60)

    # ── Étape 1 : Initialisation du moteur NLP ───────────────────────────────
    log.info("\n🔧 Initialisation de VADER SentimentIntensityAnalyzer...")
    sia = SentimentIntensityAnalyzer()

    # ── Étape 2 : Analyse NLP → Vues géopolitiques ──────────────────────────
    nlp_views = generate_nlp_views(TICKERS, sia)

    # ── Étape 3 : Données de marché ─────────────────────────────────────────
    prices = fetch_price_history(TICKERS, LOOKBACK_YEARS)

    # Synchronisation des tickers disponibles (certains peuvent avoir échoué)
    available_tickers = prices.columns.tolist()
    nlp_views_filtered = {t: v for t, v in nlp_views.items() if t in available_tickers}

    # ── Étape 4 : Poids de marché (avec fallback futures) ───────────────────
    market_weights = compute_market_weights(available_tickers)

    # ── Étape 5 : Modèle Black-Litterman ────────────────────────────────────
    bl_returns, bl_cov = run_black_litterman(prices, market_weights, nlp_views_filtered)

    # ── Étape 6 : Optimisation ──────────────────────────────────────────────
    optimal_weights = optimize_portfolio(bl_returns, bl_cov)

    # ── Étape 7 : Rapport final ─────────────────────────────────────────────
    output_file = "allocation_geopolitique.csv"
    allocation_df = generate_allocation_report(
        optimal_weights,
        nlp_views_filtered,
        CAPITAL_TOTAL_EUR,
        output_path=output_file,
    )

    log.info("\n" + "═" * 60)
    log.info("✅ PIPELINE TERMINÉ AVEC SUCCÈS")
    log.info(f"   Fichier généré : {output_file}")
    log.info("═" * 60)

    return allocation_df


# ══════════════════════════════════════════════════════════════════════════════
# POINT D'ENTRÉE
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    allocation = main()
