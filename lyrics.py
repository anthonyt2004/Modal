from transformers import pipeline
from lrclib import LrcLibAPI
from tqdm.auto import tqdm
import pandas as pd

api = LrcLibAPI(user_agent="my-app/0.0.1")
classifier = pipeline(
    "zero-shot-classification",
    model="MoritzLaurer/deberta-v3-base-zeroshot-v2.0",
    # model="MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
    device="mps",
    # device="cuda"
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

def get_lyrics(track_title: str, artist_name: str) -> str:
    results = api.search_lyrics(track_name=track_title, artist_name=artist_name)
    if not results:
        return None
    return results[0].plain_lyrics

def get_topic_probs(lyrics: str):
    result = classifier(lyrics, candidate_labels=CANDIDATE_TOPICS, multi_label=True)
    return {label: score for label, score in zip(result["labels"], result["scores"])}


df = pd.read_csv("data/clean_data.csv").sample(n=3).reset_index(drop=True)

lyrics_list = []
topic_probs_list = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    lyrics = get_lyrics(row["track_title"], row["artist_name"])
    lyrics_list.append(lyrics)
    topic_probs_list.append(get_topic_probs(lyrics))
    
df_lyrics = df.copy()
df_lyrics["lyrics"] = lyrics_list
df_lyrics.to_csv("data/lyrics.csv", index=False)

df_topics = df.copy()
probs_df = pd.DataFrame(topic_probs_list)
df_topics = pd.concat([df_topics, probs_df], axis=1)
df_topics.to_csv("data/topics.csv", index=False)