import yfinance as yf
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from pypfopt import black_litterman, risk_models, BlackLittermanModel
from pypfopt import EfficientFrontier
import matplotlib.pyplot as plt
import ssl
import warnings

warnings.filterwarnings("ignore")

# --- SÉCURITÉ SSL ---
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download('vader_lexicon', quiet=True)
sia = SentimentIntensityAnalyzer()

tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

print("\n=== ÉTAPE 1 : LECTURE DES NEWS ET CRÉATION DES VUES (IA) ===")
views_dict = {}

for ticker in tickers:
    news_data = yf.Ticker(ticker).news
    scores = []
    
    if news_data:
        for article in news_data:
            title = article.get('title', '')
            if not title and 'content' in article and isinstance(article['content'], dict):
                title = article['content'].get('title', '')
            
            if title:
                scores.append(sia.polarity_scores(title)['compound'])
                
    if scores:
        avg_score = sum(scores) / len(scores)
        view = avg_score * 0.10 
        views_dict[ticker] = view
    else:
        views_dict[ticker] = 0.0

print("✅ News analysées avec succès.")

print("\n=== ÉTAPE 2 : TÉLÉCHARGEMENT DES DONNÉES ===")
data = pd.DataFrame()
for t in tickers:
    data[t] = yf.Ticker(t).history(period="3y")["Close"]

mcaps = {t: yf.Ticker(t).info.get("marketCap", 1e12) for t in tickers}
S = risk_models.sample_cov(data)
prior_returns = black_litterman.market_implied_prior_returns(mcaps, risk_aversion=3.0, cov_matrix=S)

print("✅ Données de marché récupérées.")

print("\n=== ÉTAPE 3 : OPTIMISATION BLACK-LITTERMAN ===")
bl = BlackLittermanModel(S, pi=prior_returns, absolute_views=views_dict)
rets_bl = bl.bl_returns()
ef = EfficientFrontier(rets_bl, S)
weights = ef.max_sharpe()
cleaned_weights = ef.clean_weights()

print("✅ Optimisation terminée.")

print("\n=== ÉTAPE 4 : CRÉATION DU RAPPORT EXCEL/CSV ===")
CAPITAL = 10000 # Ton budget en Euros ou Dollars

# On prépare les données pour le fichier
portfolio_data = []
for ticker, weight in cleaned_weights.items():
    amount = weight * CAPITAL
    portfolio_data.append({
        "Action": ticker,
        "Poids (%)": round(weight * 100, 2),
        "Montant à investir (€)": round(amount, 2)
    })

# Création du tableau de données (DataFrame)
df_portfolio = pd.DataFrame(portfolio_data)

# On retire les actions à 0% pour nettoyer le rapport
df_portfolio = df_portfolio[df_portfolio["Poids (%)"] > 0]

# On trie de l'investissement le plus gros au plus petit
df_portfolio = df_portfolio.sort_values(by="Montant à investir (€)", ascending=False)

# Sauvegarde du fichier (avec un point-virgule pour que le Excel français le lise bien)
fichier_csv = "mon_portefeuille_ia.csv"
df_portfolio.to_csv(fichier_csv, index=False, sep=";")

print(f"\n💰 Résultat pour un capital de {CAPITAL} € :")
print("-" * 40)
print(df_portfolio.to_string(index=False))
print("-" * 40)
print(f"📁 Fichier sauvegardé avec succès sous le nom : {fichier_csv}")

# Optionnel : Afficher le graphique
pd.Series(cleaned_weights).plot.pie(figsize=(6,6), autopct='%1.1f%%', title="Allocation IA")
plt.show()
