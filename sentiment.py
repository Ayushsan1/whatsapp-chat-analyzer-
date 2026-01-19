import math
import pandas as pd
from collections import Counter
from analyzer import tokenize_words

POSITIVE_WORDS = set(
    [
        "good",
        "CONGRATS",
        "great",
        "love",
        "happy",
        "nice",
        "awesome",
        "excellent",
        "amazing",
        "fun",
        "cool",
        "thanks",
        "thank",
        "fantastic",
        "yay",
        "positive",
        "sweet",
        "accha",
        "achha",
        "shukriya",
        "dhanyavad",
        "pyaar",
        "khush",
        "khushi",
        "mast",
        "badhiya",
        "badiya",
        "sahi",
        "theek",
        "thik",
        "maza",
        "mazza",
        "बहुत अच्छा",
        "अच्छा",
        "धन्यवाद",
        "प्यार",
        "खुश",
        "खुशी",
        "सही",
        "ठीक",
        "मज़ा",
        "joy",
        "smile",
    ]
)

NEGATIVE_WORDS = set(
    [
        "bad",
        "sad",
        "hate",
        "angry",
        "terrible",
        "awful",
        "annoying",
        "worst",
        "problem",
        "issue",
        "pain",
        "cry",
        "negative",
        "mad",
        "upset",
        "bura",
        "dukhi",
        "nafrat",
        "gussa",
        "bhayanak",
        "ghatiya",
        "pareeshani",
        "taklif",
        "rona",
        "रोना",
        "बुरा",
        "नफरत",
        "गुस्सा",
        "घटिया",
        "परेशानी",
        "तकलीफ",
        "खराब",
        "बुरा लगा",
        "sorry",
        "no",
    ]
)

POSITIVE_EMOJIS = set(["😀", "😃", "😄", "😁", "😊", "🙂", "😍", "🥰", "👍", "🎉"])
NEGATIVE_EMOJIS = set(["😞", "😡", "😢", "😭", "👎", "☹️", "🙁"])

def day_features(group):
    pos = 0
    neg = 0
    for _, row in group.iterrows():
        toks = tokenize_words(row["message"])
        pos += sum(1 for t in toks if t in POSITIVE_WORDS)
        neg += sum(1 for t in toks if t in NEGATIVE_WORDS)
        pos += sum(1 for e in row.get("emojis", []) if e in POSITIVE_EMOJIS)
        neg += sum(1 for e in row.get("emojis", []) if e in NEGATIVE_EMOJIS)
    length = int(group["message"].str.len().mean() or 0)
    return (pos, neg, length)

def label_by_heuristic(feat, margin=1):
    pos, neg, _ = feat
    if pos - neg > margin:
        return "positive"
    if neg - pos > margin:
        return "negative"
    return "uncertain"

def distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def knn_classify(train_X, train_y, x, k=5):
    dists = [(distance(x, tx), ty) for tx, ty in zip(train_X, train_y)]
    dists.sort(key=lambda t: t[0])
    k_neigh = dists[: max(1, min(k, len(dists)))]
    votes = Counter([ty for _, ty in k_neigh])
    if not votes:
        return "uncertain"
    top = votes.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return "uncertain"
    return top[0][0]

def evaluate_last_10_days_sentiment(df):
    grouped = df.groupby("date")
    per_day = {}
    for date, g in grouped:
        per_day[date] = day_features(g)
    if not per_day:
        return {"positive_days": 0, "negative_days": 0, "uncertain_days": 0}, pd.Series([], dtype=object)
    dates_sorted = sorted(per_day.keys())
    last_10 = dates_sorted[-10:]
    train_dates = dates_sorted[:-10] if len(dates_sorted) > 10 else []
    train_X = []
    train_y = []
    for d in train_dates:
        feat = per_day[d]
        lab = label_by_heuristic(feat, margin=1)
        train_X.append(feat)
        train_y.append(lab)
    results = {}
    for d in last_10:
        feat = per_day[d]
        if train_X:
            lab = knn_classify(train_X, train_y, feat, k=5)
        else:
            lab = label_by_heuristic(feat, margin=1)
        results[d] = lab
    series = pd.Series(results).sort_index()
    summary = {
        "positive_days": int((series == "positive").sum()),
        "negative_days": int((series == "negative").sum()),
        "uncertain_days": int((series == "uncertain").sum()),
    }
    return summary, series
