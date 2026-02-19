def compute_final_score(audio_score, motion_score, semantic_score):
    # Normalize rough scaling
    audio_norm = min(audio_score * 10, 1)
    motion_norm = min(motion_score / 50, 1)

    final_score = (
        0.3 * audio_norm +
        0.3 * motion_norm +
        0.4 * semantic_score
    )

    return round(final_score, 3)
