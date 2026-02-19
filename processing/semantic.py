import numpy as np

def compute_semantic_score(transcript):
    text = transcript["text"]

    important_keywords = [
        "important",
        "amazing",
        "critical",
        "shocking",
        "breaking",
        "exclusive",
        "viral"
    ]

    score = 0
    for word in important_keywords:
        if word in text.lower():
            score += 1

    return score / len(important_keywords)
