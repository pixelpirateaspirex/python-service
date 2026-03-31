import os
import pickle
import glob
import gdown
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np

app = Flask(__name__)
CORS(app)

# ── Paste your Google Drive file IDs here ──
DRIVE_MODELS = {
    "movie_model.pkl":     "1MZ4DOAI2cXwb_KZlbu0A1wipoIv55FZu",
    "song_model.pkl":      "1wELhARWLR_JapKEAXFVKtGlUtGCRL_2A",
    "game_model.pkl":      "1gIKKbOtiYfV7L8L-UsvBOLk98Z6bQb-J",
    "audiobook_model.pkl": "1Ku233YZKiyX4sB3bwUhwdQ3zKQwze-lw",
}

def download_models():
    os.makedirs("models", exist_ok=True)
    for filename, file_id in DRIVE_MODELS.items():
        path = os.path.join("models", filename)
        if not os.path.exists(path):
            print(f"Downloading {filename}...")
            gdown.download(
                f"https://drive.google.com/uc?id={file_id}",
                path,
                quiet=False
            )
        else:
            print(f"Already exists: {filename}")

download_models()  # runs at startup

# ── your existing load_models() stays exactly the same ──
MODELS = {}

def load_models():
    pkl_files = glob.glob(os.path.join("models", "*.pkl"))
    for path in pkl_files:
        with open(path, "rb") as f:
            model = pickle.load(f)
        model_type = model.get("type")
        if model_type:
            MODELS[model_type] = model
            print(f"Loaded: {model_type}")
    print(f"Registry ready: {list(MODELS.keys())}")

load_models()

# ── Health check ──
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models": list(MODELS.keys())})

# ── Genre/tag-based recommendations (React app calls this) ──
@app.route("/recommend/<model_type>", methods=["POST"])
def recommend(model_type):
    if model_type not in MODELS:
        return jsonify({"error": f"Model '{model_type}' not found",
                        "available": list(MODELS.keys())}), 404

    model = MODELS[model_type]
    body  = request.get_json()
    n     = body.get("n", 20)

    df         = model["df"]
    tag_col    = model["tag_col"]
    rating_col = model["rating_col"]
    disp_cols  = model["display_cols"]

    # ── audiobooks use filter dict ──
    if model_type == "audiobooks":
        filters = body.get("filters", {})
        filtered = df.copy()

        if filters.get("duration"):
            filtered = filtered[
                filtered["duration_bucket"].isin(filters["duration"])
            ]
        if filters.get("price_tier"):
            filtered = filtered[
                filtered["price_tier"].isin(filters["price_tier"])
            ]
        if filters.get("language"):
            filtered = filtered[
                filtered["language"].isin(filters["language"])
            ]

        if filtered.empty:
            return jsonify({"recommendations": []})

        top = filtered.sort_values(rating_col, ascending=False).head(n)
        return jsonify({"recommendations": top[disp_cols].to_dict("records")})

    # ── movies, songs, games use genre list ──
    genres = body.get("genres", [])
    if not genres:
        return jsonify({"error": "genres array is required"}), 400

    genres_lower = [g.lower().strip() for g in genres]

    def tag_match(val):
        if isinstance(val, (set, list)):
            return any(g in " ".join(str(v) for v in val).lower()
                       for g in genres_lower)
        return any(g in str(val).lower() for g in genres_lower)

    mask     = df[tag_col].apply(tag_match)
    filtered = df[mask]

    if filtered.empty:
        return jsonify({"recommendations": []})

    top = filtered.sort_values(rating_col, ascending=False).head(n)

    # convert sets to lists so JSON can serialize
    result = top[disp_cols].copy()
    for col in result.columns:
        result[col] = result[col].apply(
            lambda x: list(x) if isinstance(x, set) else x
        )

    return jsonify({"recommendations": result.to_dict("records")})


# ── Content-based: similar items given a title ──
@app.route("/similar/<model_type>", methods=["POST"])
def similar(model_type):
    if model_type not in MODELS:
        return jsonify({"error": f"Model '{model_type}' not found"}), 404

    model  = MODELS[model_type]
    body   = request.get_json()
    title  = body.get("title", "")
    n      = body.get("n", 10)

    df      = model["df"]
    indices = model["indices"]
    id_col  = model["id_col"]

    title_lower = title.lower().strip()

    # handle both string and lowercase indices
    if title_lower not in indices.index:
        # try case-insensitive match
        match = df[df[id_col].str.lower() == title_lower]
        if match.empty:
            return jsonify({"error": f"'{title}' not found"}), 404
        idx = match.index[0]
    else:
        idx = indices[title_lower]

    # audiobooks use reduced_matrix_norm
    if model_type == "audiobooks":
        from sklearn.metrics.pairwise import cosine_similarity
        matrix = model["reduced_matrix_norm"]
        query  = matrix[idx].reshape(1, -1)
        scores = cosine_similarity(query, matrix).flatten()
    else:
        cosine_sim = model["cosine_sim"]
        scores = cosine_sim[idx]

    scores[idx] = -1  # exclude self
    top_idx = scores.argsort()[::-1][:n]

    disp_cols = model["display_cols"]
    result    = df.iloc[top_idx][disp_cols].copy()
    for col in result.columns:
        result[col] = result[col].apply(
            lambda x: list(x) if isinstance(x, set) else x
        )

    return jsonify({"similar": result.to_dict("records")})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port, debug=False)