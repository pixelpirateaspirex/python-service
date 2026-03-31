import os
import pickle
import gdown
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ── Google Drive file IDs ──
DRIVE_MODELS = {
    "movie_model.pkl":     "1MZ4DOAI2cXwb_KZlbu0A1wipoIv55FZu",
    "song_model.pkl":      "1wELhARWLR_JapKEAXFVKtGlUtGCRL_2A",
    "game_model.pkl":      "1gIKKbOtiYfV7L8L-UsvBOLk98Z6bQb-J",
    "audiobook_model.pkl": "1Ku233YZKiyX4sB3bwUhwdQ3zKQwze-lw",
}

MODELS = {}

def download_and_load(model_type):
    """Download model from Drive if missing, then load it into MODELS."""
    path = os.path.join("models", f"{model_type}_model.pkl")
    if not os.path.exists(path):
        file_id = DRIVE_MODELS.get(f"{model_type}_model.pkl")
        if not file_id:
            raise RuntimeError(f"No Drive ID configured for {model_type}")
        print(f"[startup] Downloading {model_type} model from Google Drive...")
        os.makedirs("models", exist_ok=True)
        gdown.download(
            f"https://drive.google.com/uc?id={file_id}",
            path, quiet=False
        )
    print(f"[startup] Loading {model_type} model...")
    with open(path, "rb") as f:
        MODELS[model_type] = pickle.load(f)
    print(f"[startup] {model_type} model ready.")

# ✅ FIX: Load ALL models at startup, not lazily on first request.
# This prevents the 12-15s timeout that occurs when a cold-start download
# happens mid-request. Render will show download logs during deploy/start.
for model_type in ["movies", "songs", "games", "audiobooks"]:
    try:
        download_and_load(model_type)
    except Exception as e:
        print(f"[startup] WARNING: Could not load {model_type} model: {e}")

# ── Health check ──
@app.route("/health", methods=["GET"])
def health():
    loaded = list(MODELS.keys())
    return jsonify({"status": "ok", "models_loaded": loaded})

# ── Genre/tag-based recommendations ──
@app.route("/recommend/<model_type>", methods=["POST"])
def recommend(model_type):
    valid = ["movies", "songs", "games", "audiobooks"]
    if model_type not in valid:
        return jsonify({"error": f"Model '{model_type}' not found",
                        "available": valid}), 404

    if model_type not in MODELS:
        return jsonify({"error": f"{model_type} model failed to load at startup."}), 503

    model = MODELS[model_type]
    body  = request.get_json()
    n     = body.get("n", 20)

    df         = model["df"]
    tag_col    = model["tag_col"]
    rating_col = model["rating_col"]
    disp_cols  = model["display_cols"]

    if model_type == "audiobooks":
        filters  = body.get("filters", {})
        filtered = df.copy()
        if filters.get("duration"):
            filtered = filtered[filtered["duration_bucket"].isin(filters["duration"])]
        if filters.get("price_tier"):
            filtered = filtered[filtered["price_tier"].isin(filters["price_tier"])]
        if filters.get("language"):
            filtered = filtered[filtered["language"].isin(filters["language"])]
        if filtered.empty:
            return jsonify({"recommendations": []})
        top = filtered.sort_values(rating_col, ascending=False).head(n)
        return jsonify({"recommendations": top[disp_cols].to_dict("records")})

    genres = body.get("genres", [])
    if not genres:
        return jsonify({"error": "genres array is required"}), 400

    genres_lower = [g.lower().strip() for g in genres]

    def tag_match(val):
        if isinstance(val, (set, list)):
            return any(g in " ".join(str(v) for v in val).lower() for g in genres_lower)
        return any(g in str(val).lower() for g in genres_lower)

    mask     = df[tag_col].apply(tag_match)
    filtered = df[mask]

    if filtered.empty:
        return jsonify({"recommendations": []})

    top    = filtered.sort_values(rating_col, ascending=False).head(n)
    result = top[disp_cols].copy()
    for col in result.columns:
        result[col] = result[col].apply(lambda x: list(x) if isinstance(x, set) else x)

    return jsonify({"recommendations": result.to_dict("records")})


# ── Content-based: similar items ──
@app.route("/similar/<model_type>", methods=["POST"])
def similar(model_type):
    valid = ["movies", "songs", "games", "audiobooks"]
    if model_type not in valid:
        return jsonify({"error": f"Model '{model_type}' not found"}), 404

    if model_type not in MODELS:
        return jsonify({"error": f"{model_type} model failed to load at startup."}), 503

    model  = MODELS[model_type]
    body   = request.get_json()
    title  = body.get("title", "")
    n      = body.get("n", 10)

    df      = model["df"]
    indices = model["indices"]
    id_col  = model["id_col"]

    title_lower = title.lower().strip()
    if title_lower not in indices.index:
        match = df[df[id_col].str.lower() == title_lower]
        if match.empty:
            return jsonify({"error": f"'{title}' not found"}), 404
        idx = match.index[0]
    else:
        idx = indices[title_lower]

    if model_type == "audiobooks":
        from sklearn.metrics.pairwise import cosine_similarity
        matrix = model["reduced_matrix_norm"]
        query  = matrix[idx].reshape(1, -1)
        scores = cosine_similarity(query, matrix).flatten()
    else:
        cosine_sim = model["cosine_sim"]
        scores = cosine_sim[idx]

    scores[idx] = -1
    top_idx   = scores.argsort()[::-1][:n]
    disp_cols = model["display_cols"]
    result    = df.iloc[top_idx][disp_cols].copy()
    for col in result.columns:
        result[col] = result[col].apply(lambda x: list(x) if isinstance(x, set) else x)

    return jsonify({"similar": result.to_dict("records")})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port, debug=False)
