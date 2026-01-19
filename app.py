import io
import os
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from analyzer import parse_chat, compute_metrics
from sentiment import evaluate_last_10_days_sentiment
from matplotlib import font_manager as fm
from matplotlib.font_manager import FontProperties

sns.set_theme(style="whitegrid")

st.set_page_config(page_title="WhatsApp Chat Analyzer", layout="wide")
st.title("WhatsApp Chat Analyzer")
st.caption("Upload a WhatsApp chat .txt export to see KPIs, charts, and sentiment insights.")

uploaded = st.file_uploader("Upload WhatsApp chat .txt", type=["txt"])

def choose_emoji_font():
    candidates = [
        "Apple Color Emoji",
        "Noto Emoji",
        "Segoe UI Emoji",
        "Twitter Color Emoji",
        "Symbola",
    ]
    available = {f.name: f for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return FontProperties(fname=available[name].fname)
    return None

if uploaded:
    content = uploaded.read().decode("utf-8", errors="ignore")
    df = parse_chat(content)
    if df.empty:
        st.error("Could not parse any messages from the uploaded file.")
    else:
        metrics = compute_metrics(df)

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Total Messages", str(metrics["total_messages"]))
        kpi2.metric("Avg Messages/Day", f"{metrics['avg_msgs_per_day']:.2f}")
        kpi3.metric("Total Images", str(metrics["media_counts"].get("image", 0)))
        kpi4.metric("Total Voice Notes", str(metrics["media_counts"].get("audio", 0)))

        row1_left, row1_right = st.columns([2, 1])
        with row1_left:
            st.subheader("Timeline: Messages Per Day")
            per_day = metrics["messages_per_day"]
            fig_timeline, ax = plt.subplots(figsize=(10, 4))
            if not per_day.empty:
                ax.plot(per_day.index, per_day.values, marker="o", linewidth=1.5)
                ax.set_xlabel("Date")
                ax.set_ylabel("Messages")
            else:
                ax.text(0.5, 0.5, "No daily data", ha="center", va="center")
                ax.axis("off")
            st.pyplot(fig_timeline)
        with row1_right:
            st.subheader("Shared Media Counts")
            media_counts = metrics["media_counts"]
            fig_media, ax = plt.subplots(figsize=(6, 4))
            if media_counts:
                labels = list(media_counts.keys())
                counts = list(media_counts.values())
                sns.barplot(x=labels, y=counts, ax=ax, palette="cubehelix")
                ax.set_xlabel("Media Type")
                ax.set_ylabel("Count")
                ax.tick_params(axis="x", rotation=0)
            else:
                ax.text(0.5, 0.5, "No media messages found", ha="center", va="center")
                ax.axis("off")
            st.pyplot(fig_media)

        row2_left, row2_right = st.columns(2)
        with row2_left:
            st.subheader("Top 10 Most Used Words")
            fig_words, ax = plt.subplots(figsize=(8, 4))
            top_words = metrics["top_words"]
            if top_words:
                labels = [w for w, _ in top_words]
                counts = [c for _, c in top_words]
                sns.barplot(x=labels, y=counts, ax=ax, palette="magma")
                ax.set_xlabel("Word")
                ax.set_ylabel("Count")
                ax.tick_params(axis="x", rotation=45)
            else:
                ax.text(0.5, 0.5, "No words available", ha="center", va="center")
                ax.axis("off")
            st.pyplot(fig_words)
        with row2_right:
            st.subheader("Most Used Emojis")
            fig_emoji, ax = plt.subplots(figsize=(6, 4))
            top_emojis = metrics["top_emojis"]
            emoji_fp = choose_emoji_font()
            if top_emojis:
                labels = [e for e, _ in top_emojis]
                counts = [c for _, c in top_emojis]
                sns.barplot(x=labels, y=counts, ax=ax, palette="viridis")
                ax.set_xlabel("Emoji")
                ax.set_ylabel("Count")
                if emoji_fp:
                    for label in ax.get_xticklabels():
                        label.set_fontproperties(emoji_fp)
                        label.set_fontsize(14)
            else:
                ax.text(0.5, 0.5, "No emojis found", ha="center", va="center")
                ax.axis("off")
            st.pyplot(fig_emoji)

        st.subheader("Sentiment (Last 10 Days) using KNN")
        sentiment_summary, sentiment_per_day = evaluate_last_10_days_sentiment(df)
        s1, s2, s3 = st.columns(3)
        s1.metric("Positive Days", str(sentiment_summary["positive_days"]))
        s2.metric("Negative Days", str(sentiment_summary["negative_days"]))
        s3.metric("Uncertain Days", str(sentiment_summary["uncertain_days"]))

        if not sentiment_per_day.empty:
            fig_sent, ax = plt.subplots(figsize=(10, 3))
            vals = sentiment_per_day.map({"positive": 1, "negative": -1, "uncertain": 0})
            ax.plot(sentiment_per_day.index, vals.values, marker="o", linestyle="-")
            ax.set_yticks([-1, 0, 1])
            ax.set_yticklabels(["Negative", "Uncertain", "Positive"])
            ax.set_xlabel("Date")
            ax.set_ylabel("Sentiment")
            st.pyplot(fig_sent)
        else:
            st.info("Insufficient recent data to evaluate last 10 days sentiment.")
