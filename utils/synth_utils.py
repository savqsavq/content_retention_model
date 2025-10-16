import numpy as np
import random

def add_noise(df, cols, scale=0.02):
    for c in cols:
        df[c] += np.random.normal(0, scale, len(df))
    return df

def tag_segments(df):
    df["segment"] = df["duration_sec"].apply(lambda x: "short" if x < 300 else "long")
    df["high_energy"] = (df["energy_level"] > 0.75).astype(int)
    return df

def jitter_topics(df):
    df["topic_code"] = df["topic_code"].apply(lambda x: x + random.choice([-1,0,1]))
    df["topic_code"] = df["topic_code"].clip(1,4)
    return df