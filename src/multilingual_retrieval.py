"""Parent ranking from window scores and reciprocal rank fusion, testable without ML inference."""
import math


def rank_parents(window_scores, windows, top_k=50):
    if len(window_scores) != len(windows) or top_k < 1:
        raise ValueError('Scores/window mismatch or invalid top_k')
    best = {}
    for score, window in zip(window_scores, windows):
        score = float(score)
        if not math.isfinite(score):
            raise ValueError('Non-finite similarity')
        cid = window['chunk_id']
        best[cid] = max(best.get(cid, -math.inf), score)
    return [{'chunk_id': cid, 'score': best[cid]}
            for cid in sorted(best, key=lambda cid: (-best[cid], cid))[:top_k]]


def reciprocal_rank_fusion(rankings, top_k=10, rank_constant=60):
    if top_k < 1 or rank_constant < 1:
        raise ValueError('Invalid RRF parameters')
    scores = {}
    for ranked in rankings:
        if len(ranked) != len(set(ranked)):
            raise ValueError('Duplicate ID within ranked list')
        for rank, cid in enumerate(ranked, 1):
            scores[cid] = scores.get(cid, 0) + 1 / (rank_constant + rank)
    return [{'chunk_id': cid, 'score': scores[cid]}
            for cid in sorted(scores, key=lambda cid: (-scores[cid], cid))[:top_k]]
