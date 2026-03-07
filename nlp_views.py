import yfinance as yf
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import ssl

# --- PASS SSL ---
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download('vader_lexicon', quiet=True)
sia = SentimentIntensityAnalyzer()

ticker = "NVDA"
print(f"\n--- Récupération des news pour {ticker} ---")
news_data = yf.Ticker(ticker).news

scores = []
if news_data:
    for article in news_data:
        # Recherche robuste du titre
        title = article.get('title', '')
        if not title and 'content' in article and isinstance(article['content'], dict):
            title = article['content'].get('title', '')
        
        if title:
            sentiment = sia.polarity_scores(title)['compound']
            scores.append(sentiment)
            print(f"[{sentiment:+.2f}] {title}")
else:
    print("Aucune news.")

if scores:
    avg_score = sum(scores) / len(scores)
    bl_view = avg_score * 0.10
    print(f"\n=> Sentiment moyen global : {avg_score:+.2f}")
    print(f"=> Vue générée (Black-Litterman) : {bl_view*100:+.2f}%")
