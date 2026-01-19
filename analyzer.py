import re
import pandas as pd
import numpy as np
from datetime import datetime
from collections import Counter, defaultdict
import emoji
import unicodedata

DATE_PATTERNS = [
    r"^(\d{1,2})/(\d{1,2})/(\d{2,4}),\s+(\d{1,2}):(\d{2})\s?([APap][Mm])?\s*-\s*([^:]+):\s(.*)$",
    r"^(\d{1,2})/(\d{1,2})/(\d{2,4}),\s+(\d{1,2}):(\d{2})\s?([APap][Mm])?\s*-\s*(.+)$",
    r"^\[(\d{1,2})/(\d{1,2})/(\d{2,4}),\s+(\d{1,2}):(\d{2})\s?([APap][Mm])?\]\s([^:]+):\s(.*)$",
    r"^\[(\d{1,2})/(\d{1,2})/(\d{2,4}),\s+(\d{1,2}):(\d{2})\s?([APap][Mm])?\]\s(.+)$",
    r"^(\d{1,2})\.(\d{1,2})\.(\d{2,4}),\s+(\d{1,2}):(\d{2})\s?([APap][Mm])?\s*-\s*([^:]+):\s(.*)$",
    r"^(\d{1,2})\.(\d{1,2})\.(\d{2,4}),\s+(\d{1,2}):(\d{2})\s?([APap][Mm])?\s*-\s*(.+)$",
    r"^(\d{1,2})-(\d{1,2})-(\d{2,4}),\s+(\d{1,2}):(\d{2})\s?([APap][Mm])?\s*-\s*([^:]+):\s(.*)$",
    r"^(\d{1,2})-(\d{1,2})-(\d{2,4}),\s+(\d{1,2}):(\d{2})\s?([APap][Mm])?\s*-\s*(.+)$",
]
DATE_PATTERNS_COMPILED = [re.compile(p) for p in DATE_PATTERNS]

MEDIA_HINTS = {
    "image": ["image omitted", "<image omitted>", "photo", "media omitted", "<media omitted>"],
    "video": ["video omitted", "<video omitted>"],
    "audio": ["audio omitted", "<audio omitted>", "voice message", "voice note"],
    "sticker": ["sticker omitted", "<sticker omitted>", "sticker"],
    "gif": ["gif omitted", "<gif omitted>", "gif"],
    "document": ["document omitted", "<document omitted>"],
}

STOPWORDS = set(
    [
        "the",
        "and",
        "a",
        "to",
        "of",
        "in",
        "is",
        "it",
        "you",
        "for",
        "on",
        "my",
        "that",
        "with",
        "me",
        "was",
        "at",
        "be",
        "this",
        "have",
        "so",
        "we",
        "but",
        "not",
        "are",
        "your",
        "i",
        "u",
        "im",
        "youre",
        "its",
        "hai",
        "tha",
        "thi",
        "kya",
        "se",
        "mein",
        "me",
        "mai",
        "aur",
        "par",
        "toh",
        "ho",
    ]
)

def normalize_line(s):
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u202f", " ").replace("\xa0", " ")
    s = s.replace("–", "-").replace("—", "-")
    return s

def try_parse_datetime(m, d, y, hh, mm, ampm):
    try:
        year = int(y)
        if year < 100:
            year += 2000
        hour = int(hh)
        minute = int(mm)
        if ampm:
            ampm = ampm.upper()
            if ampm == "PM" and hour != 12:
                hour += 12
            if ampm == "AM" and hour == 12:
                hour = 0
        return datetime(year, int(d), int(m), hour, minute)
    except Exception:
        return None

def try_parse_datetime_dual(m, d, y, hh, mm, ampm):
    dt = try_parse_datetime(m, d, y, hh, mm, ampm)
    if dt is not None:
        return dt
    return try_parse_datetime(d, m, y, hh, mm, ampm)

def extract_emojis(s):
    try:
        lst = emoji.emoji_list(s)
        return [d["emoji"] for d in lst]
    except Exception:
        return []

def detect_media_type(text):
    t = text.lower()
    for k, hints in MEDIA_HINTS.items():
        for h in hints:
            if h in t:
                return k
    return None

def parse_chat(content):
    lines = [normalize_line(l) for l in content.splitlines()]
    records = []
    buf = []
    current = None
    for line in lines:
        matched = None
        for pat in DATE_PATTERNS_COMPILED:
            m = pat.match(line)
            if m:
                matched = m
                break
        if matched:
            if current:
                if buf:
                    current["message"] = (current["message"] + "\n" + "\n".join(buf)).strip()
                records.append(current)
                buf = []
            groups = matched.groups()
            m, d, y, hh, mm = groups[0], groups[1], groups[2], groups[3], groups[4]
            ampm = groups[5]
            dt = try_parse_datetime_dual(m, d, y, hh, mm, ampm)
            if len(groups) == 8:
                sender = groups[6]
                msg = groups[7]
            else:
                sender = None
                msg = groups[-1]
            current = {"datetime": dt, "sender": sender, "message": msg}
            buf = []
        else:
            if current:
                buf.append(line)
    if current:
        if buf:
            current["message"] = (current["message"] + "\n" + "\n".join(buf)).strip()
        records.append(current)
    df = pd.DataFrame(records)
    if df.empty or "datetime" not in df.columns:
        return pd.DataFrame(
            columns=["datetime", "sender", "message", "date", "media_type", "emojis"]
        )
    df = df.dropna(subset=["datetime"]).copy()
    df["date"] = df["datetime"].dt.date
    df["media_type"] = df["message"].apply(detect_media_type)
    df["emojis"] = df["message"].apply(extract_emojis)
    return df

def tokenize_words(text):
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^A-Za-z\u0900-\u097F\s]", " ", text)
    toks = [t.lower() for t in text.split() if t]
    toks = [t for t in toks if t not in STOPWORDS and len(t) > 1]
    return toks

def compute_metrics(df):
    total_messages = len(df)
    per_day_counts = df.groupby("date").size()
    avg_msgs_per_day = float(per_day_counts.mean()) if not per_day_counts.empty else 0.0
    all_emojis = []
    for e in df["emojis"]:
        all_emojis.extend(e)
    emoji_counts = Counter(all_emojis)
    top_emojis = emoji_counts.most_common(10)
    words = []
    for _, row in df.iterrows():
        mt = row["media_type"]
        if mt is None:
            words.extend(tokenize_words(row["message"]))
    word_counts = Counter(words)
    top_words = word_counts.most_common(10)
    media_counts = defaultdict(int)
    for mt in df["media_type"].dropna():
        media_counts[mt] += 1
    return {
        "total_messages": total_messages,
        "avg_msgs_per_day": avg_msgs_per_day,
        "top_emojis": top_emojis,
        "messages_per_day": per_day_counts,
        "top_words": top_words,
        "media_counts": dict(media_counts),
    }
