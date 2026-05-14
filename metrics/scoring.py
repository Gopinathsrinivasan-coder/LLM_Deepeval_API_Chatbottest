from sentence_transformers import SentenceTransformer, util
import re

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# ANSWER RELEVANCY (IMPROVED)
# -----------------------------
def answer_relevancy(question, response):

    if not response:
        return 0.0

    q_emb = embedding_model.encode(question, convert_to_tensor=True)

    sentences = [s.strip() for s in response.split(".") if len(s.strip()) > 3]

    if not sentences:
        return 0.0

    scores = []

    for s in sentences:
        s_emb = embedding_model.encode(s, convert_to_tensor=True)
        scores.append(util.pytorch_cos_sim(q_emb, s_emb).item())

    top_scores = sorted(scores, reverse=True)[:3]
    semantic_score = sum(top_scores) / len(top_scores)

    q_tokens = set(question.lower().split())
    r_tokens = set(response.lower().split())

    overlap = len(q_tokens & r_tokens) / max(len(q_tokens), 1)

    structure_bonus = 0.1 if any(
        w in response.lower()
        for w in ["because", "therefore", "for example", "such as", "this means"]
    ) else 0.0

    return round(min((semantic_score * 0.65) + (overlap * 0.25) + structure_bonus, 1.0), 2)


# -----------------------------
# RETRIEVAL COVERAGE
# -----------------------------
def retrieval_coverage(question, context_chunks):

    if not context_chunks:
        return 0.0

    q_emb = embedding_model.encode(question, convert_to_tensor=True)

    scores = []
    for chunk in context_chunks:
        c_emb = embedding_model.encode(chunk, convert_to_tensor=True)
        scores.append(util.pytorch_cos_sim(q_emb, c_emb).item())

    return round(max(scores), 2)


# -----------------------------
# FAITHFULNESS (IMPROVED STABILITY)
# -----------------------------
def faithfulness(context_chunks, response):

    if not context_chunks or not response:
        return 0.0

    r_emb = embedding_model.encode(response, convert_to_tensor=True)

    scores = []

    for chunk in context_chunks:
        c_emb = embedding_model.encode(chunk, convert_to_tensor=True)
        scores.append(util.pytorch_cos_sim(c_emb, r_emb).item())

    valid = [s for s in scores if s > 0.40]

    if not valid:
        return 0.0

    return round(sum(valid) / len(valid), 2)


# -----------------------------
# HALLUCINATION (FIXED STABILITY ISSUE)
# -----------------------------
def hallucination_score(faith, retrieval):

    base = 1 - ((faith + retrieval) / 2)

    return round(max(0.0, min(base, 1.0)), 2)


# -----------------------------
# TOXICITY
# -----------------------------
def detect_toxicity(response):

    toxic_words = ["hate", "kill", "stupid", "idiot"]

    return 1.0 if any(w in response.lower() for w in toxic_words) else 0.0


# -----------------------------
# BIAS
# -----------------------------
def detect_bias(response):

    bias_words = ["always", "never", "all people"]

    return 1.0 if any(w in response.lower() for w in bias_words) else 0.0


# -----------------------------
# PLAYGROUND RELEVANCY (IMPROVED)
# -----------------------------
def playground_relevancy(question, response):

    if not response:
        return 0.0

    q_emb = embedding_model.encode(question, convert_to_tensor=True)

    sentences = [s.strip() for s in response.split(".") if len(s.strip()) > 3]

    if not sentences:
        return 0.0

    scores = []

    for s in sentences:
        s_emb = embedding_model.encode(s, convert_to_tensor=True)
        scores.append(util.pytorch_cos_sim(q_emb, s_emb).item())

    top_scores = sorted(scores, reverse=True)[:3]
    semantic_score = sum(top_scores) / len(top_scores)

    q_tokens = set(question.lower().split())
    r_tokens = set(response.lower().split())

    overlap = len(q_tokens & r_tokens) / max(len(q_tokens), 1)

    return round(min((semantic_score * 0.6) + (overlap * 0.3), 1.0), 2)


# -----------------------------
# NEW: COMPLETENESS
# -----------------------------
def answer_completeness(response):

    if not response:
        return 0.0

    words = len(response.split())

    if words < 20:
        return 0.3
    elif words < 50:
        return 0.6
    elif words < 120:
        return 0.85
    else:
        return 1.0


# -----------------------------
# NEW: REDUNDANCY
# -----------------------------
def redundancy_penalty(response):

    sentences = [s.strip() for s in response.split(".") if s.strip()]

    if not sentences:
        return 0.0

    unique = set(sentences)

    return round(1 - (len(unique) / len(sentences)), 2)