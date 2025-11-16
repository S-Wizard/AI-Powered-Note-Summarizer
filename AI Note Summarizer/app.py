from flask import Flask, render_template, request, jsonify, send_file
from transformers import pipeline
import json, os, uuid
from io import BytesIO
from rouge_score import rouge_scorer
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
app = Flask(__name__, template_folder='templates', static_folder='static')

# ---------- ROUGE helpers ----------
def compute_rouge(reference: str, hypothesis: str):
    """
    Returns a dict with ROUGE-1, ROUGE-2, ROUGE-L F1 scores (0..100)
    """
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, hypothesis)
    return {
        'rouge1': round(scores['rouge1'].fmeasure * 100, 2),
        'rouge2': round(scores['rouge2'].fmeasure * 100, 2),
        'rougeL': round(scores['rougeL'].fmeasure * 100, 2)
    }

# ---------- Files ----------
FEEDBACK_FILE = "feedback.json"
HISTORY_FILE = "summaries.json"
for f in (FEEDBACK_FILE, HISTORY_FILE):
    if not os.path.exists(f):
        with open(f, "w") as fh:
            json.dump([], fh)

# ---------- Model ----------
MODEL_NAME = "sshleifer/distilbart-cnn-12-6"  # change if desired
logging.info("Loading summarization pipeline (may download model)...")
SUMMARIZER = pipeline("summarization", model=MODEL_NAME)
logging.info("Model ready.")

# ---------- Helpers ----------
def save_summary_record(original, summary, length_label):
    rec = {
        "id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "original_snippet": original[:800],
        "summary": summary,
        "length": length_label
    }
    with open(HISTORY_FILE, "r+") as f:
        data = json.load(f)
        data.insert(0, rec)
        data = data[:200]
        f.seek(0); f.truncate()
        json.dump(data, f, indent=2)

def generate_variants(text, length_label):
    """Return several candidate summaries using different decoding strategies."""
    if length_label == "short":
        max_len, min_len = 60, 10
    elif length_label == "medium":
        max_len, min_len = 120, 30
    else:
        max_len, min_len = 250, 60

    variants = []
    # default (greedy/beam with default)
    try:
        v = SUMMARIZER(text, max_length=max_len, min_length=min_len, do_sample=False)[0]['summary_text']
        variants.append({"mode":"default","text":v})
    except Exception as e:
        app.logger.exception("Default summary failed: %s", e)

    # beam search
    try:
        v2 = SUMMARIZER(text, max_length=max_len, min_length=min_len, num_beams=4, early_stopping=True)[0]['summary_text']
        if v2 and (not variants or v2 != variants[0]["text"]):
            variants.append({"mode":"beam4","text":v2})
    except Exception:
        pass

    # sampling (paraphrase)
    try:
        v3 = SUMMARIZER(text, max_length=max_len, min_length=min_len, do_sample=True, top_k=50, top_p=0.95, num_return_sequences=1)[0]['summary_text']
        if v3:
            variants.append({"mode":"sample","text":v3})
    except Exception:
        pass

    return variants

# ---------- Routes ----------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/summarize", methods=["POST"])
def summarize():
    text = request.form.get("text", "")
    length = request.form.get("length", "short")  # short/medium/long
    preserve_lists = request.form.get("preserve_lists", "false") == "true"

    if not text or len(text.strip()) < 20:
        return jsonify({"error":"Please provide at least 20 characters of text."}), 400

    # set length params
    if length == "short":
        max_len, min_len = 60, 10
    elif length == "medium":
        max_len, min_len = 120, 30
    else:
        max_len, min_len = 250, 60

    try:
        summary_list = SUMMARIZER(text, max_length=max_len, min_length=min_len, do_sample=False)
        summary = summary_list[0]['summary_text']
    except Exception as e:
        return jsonify({"error": f"Model failed: {str(e)}"}), 500

    save_summary_record(text, summary, length)
    return jsonify({"summary": summary})

@app.route("/variants", methods=["POST"])
def variants():
    payload = request.get_json() or {}
    text = payload.get("text", "")
    length = payload.get("length", "medium")
    if not text or len(text.strip()) < 20:
        return jsonify({"error":"Please provide at least 20 characters of text."}), 400
    try:
        vars = generate_variants(text, length)
        return jsonify({"variants": vars})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/history")
def history():
    with open(HISTORY_FILE, "r") as f:
        return jsonify(json.load(f))

@app.route("/download", methods=["POST"])
def download():
    payload = request.get_json() or {}
    summary = payload.get("summary", "")
    buf = BytesIO()
    buf.write(summary.encode("utf-8"))
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="summary.txt", mimetype="text/plain")

@app.route("/evaluate", methods=["POST"])
def evaluate():
    payload = request.get_json() or {}
    reference = payload.get("reference", "").strip()
    summary = payload.get("summary", "").strip()
    if not reference or not summary:
        return jsonify({"error": "Both 'reference' and 'summary' fields are required."}), 400

    scores = compute_rouge(reference, summary)
    return jsonify({"scores": scores})

@app.route("/feedback", methods=["POST"])
def feedback():
    payload = request.get_json() or {}
    original = payload.get("original", "")
    generated = payload.get("generated", "")
    corrected = payload.get("corrected", "")
    notes = payload.get("notes", "")

    if not corrected.strip():
        return jsonify({"error": "Corrected summary is required."}), 400

    rec = {
        "id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "original": original,
        "generated": generated,
        "corrected": corrected,
        "notes": notes
    }

    with open(FEEDBACK_FILE, "r+") as f:
        data = json.load(f)
        data.insert(0, rec)
        data = data[:10000]
        f.seek(0); f.truncate()
        json.dump(data, f, indent=2)

    scores = compute_rouge(corrected, generated)
    return jsonify({"status": "saved", "scores_vs_corrected": scores})

if __name__ == "__main__":
    app.run(debug=True)
