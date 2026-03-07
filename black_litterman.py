import yfinance as yf
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# 1. Télécharger le dictionnaire de mots positifs/négatifs (une seule fois)
print("Téléchargement du modèle NLP...")
nltk.download('vader_lexicon', quiet=True)

# Initialiser l'analyseur de sentiment
sia = SentimentIntensityAnalyzer()

# 2. Choisir une action à analyser
ticker = "NVDA"
print(f"\n--- Récupération des news pour {ticker} ---")
news_data = yf.Ticker(ticker).news

# 3. Analyser chaque titre d'article
scores = []
for article in news_data:
    title = article['title']
    # Le 'compound' est un score global entre -1 (très négatif) et +1 (très positif)
    sentiment = sia.polarity_scores(title)['compound']
    scores.append(sentiment)
    print(f"Score: {sentiment:+.2f} | Titre: {title}")

# 4. Calculer la moyenne et créer la "Vue" Black-Litterman
if scores:
    avg_score = sum(scores) / len(scores)
    # On convertit ce score en pourcentage financier.
    # Exemple : un score parfait de +1.0 donnera une vue de +10% (0.10)
    bl_view = avg_score * 0.10

    print(f"\n=> Sentiment moyen du marché : {avg_score:+.2f}")
    print(f"=> Vue générée pour Black-Litterman : {bl_view*100:+.2f}%")
else:
    print("Aucune news trouvée aujourd'hui.")
