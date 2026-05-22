import sys

print(sys.executable)


import os
import re
import time
import pickle
import requests

import numpy as np
import pandas as pd
import librosa
import torch
import networkx as nx
import musicbrainzngs as mbz
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import pearsonr, ttest_ind, ttest_rel, f_oneway, kruskal, shapiro
from datetime import date, timedelta
from rapidfuzz import fuzz
from collections import Counter, defaultdict, deque
from tqdm.auto import tqdm
from ipysigma import Sigma

from lrclib import LrcLibAPI

api = LrcLibAPI(user_agent="my-app/0.0.1")

import torch
from transformers import pipeline

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

classifier = pipeline(
    "zero-shot-classification",
    model="MoritzLaurer/deberta-v3-base-zeroshot-v2.0",
    device=device
)

CANDIDATE_TOPICS = [
    "romantic love",          
    "heartbreak",             
    "mental health struggles",
    "self-empowerment",       
    "nostalgia and regret",   
    "friendship and loyalty",
    "anger and defiance",     
    "violence and crime",
    "wealth and success",     
    "partying and celebration",
    "spirituality and faith",
    "sex and desire",         
    "political and social commentary",
]

def get_topic_probs(lyrics: str):
    result = classifier(lyrics, candidate_labels=CANDIDATE_TOPICS, multi_label=True)
    return {label: score for label, score in zip(result["labels"], result["scores"])}


# Pass the lyrics csv as input
def compute_song_topics(path_to_csv: str, output_path: str) -> pd.DataFrame:
    df = pd.read_csv(path_to_csv)
    topic_probs_list = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        topic_probs_list.append(get_topic_probs(row['lyrics']))

    probs_df = pd.DataFrame(topic_probs_list)
    df = pd.concat([df, probs_df], axis=1)
    df = df.drop(columns=['lyrics'])
    df.to_csv(output_path, index=False)
    return df

# Pass the topic probabilities csv as input
# Adds the topics sorted from most to least likely to a new column
def extract_most_likely_topics(path_to_csv: str, output_path: str, threshold: int = 0.9) -> pd.DataFrame:
    df = pd.read_csv(path_to_csv)
    top_topics = []
    for _, row in df.iterrows():
        probs = []
        for topic in CANDIDATE_TOPICS:
            probs.append((topic, float(row[topic])))
        
        probs.sort(key=lambda x: x[1], reverse=True)
        most_likely = [t for t, p in probs if p >= threshold]
        top_topics.append('|'.join(most_likely) if most_likely else None)
        
    df = df.drop(columns=CANDIDATE_TOPICS)
    df["topics"] = top_topics
    df = df.dropna(subset='topics').reset_index(drop=True)
    df.to_csv(output_path, index=False)
    return df

extract_most_likely_topics("data/lyrics/topics_probs.csv", "data/lyrics/topics.csv")