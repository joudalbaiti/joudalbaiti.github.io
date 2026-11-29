"""
Kalbunyan: Arabic text -> Arabic Sign Language video.
Live version of https://github.com/joudalbaiti/kalbunyan running the original trained models:

  1. Clean and tokenize (Alef / Teh Marbuta / Alef Maksura normalization, diacritics,
     elongation, punctuation), keeping known multi-word dataset phrases as one token
  2. Embed each token with the fine-tuned AraBERT (mean pooled, 768-d)
  3. Predict its cluster with the trained Bidirectional LSTM
  4. Pick the closest dataset entry inside that cluster by cosine similarity
  5. If the token and the entry's sign name are >= 50% alike, play that sign's video,
     otherwise fingerspell the token letter by letter
  6. Join the clips into one video

AraBERT and the SSHI videos are fetched once from Google Drive; the LSTM weights
(float16, same 93% cluster agreement) and the dataset index ship with this file. The
dataset embeddings are recomputed once at start-up. The LSTM runs in plain numpy
(same math as Keras: gates i, f, c, o; sigmoid / tanh; bidirectional concat), so no
TensorFlow is needed on the Space.
"""

import html
import os
import re
import subprocess
import tempfile
import threading
import uuid
from difflib import SequenceMatcher

import gradio as gr
import numpy as np

MODEL_FOLDER_ID = "1i2DeimtFiixVEhY5BtI7axv4MIm6DRCX"   # fine_tuned_arabert
VIDEO_FOLDER_ID = "112H561sX161ut8ls5PxLpRdFfRWzEzqH"   # SSHI sign videos

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("KALBUNYAN_CACHE", "/tmp/kalbunyan")
MODEL_DIR = os.path.join(CACHE, "fine_tuned_arabert")
VIDEO_DIR = os.path.join(CACHE, "videos")
OUT_DIR = os.path.join(CACHE, "out")
SIMILARITY_THRESHOLD = 0.50
MAX_TOKENS = 12

_lock = threading.Lock()
_state = {}


# ------------------------------------------------------------------ Google Drive helpers
def _list_drive_folder(folder_id):
    """name -> file id for a link-shared Drive folder."""
    import requests
    r = requests.get(f"https://drive.google.com/embeddedfolderview?id={folder_id}", timeout=60)
    r.raise_for_status()
    out = {}
    for m in re.finditer(r'id="entry-([\w-]+)".*?class="flip-entry-title">(.*?)</div>', r.text, re.S):
        out[html.unescape(m.group(2)).strip()] = m.group(1)
    return out


def _download(file_id, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    import gdown
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    gdown.download(id=file_id, output=tmp, quiet=True)
    os.replace(tmp, dest)
    return dest


# ------------------------------------------------------------------ text cleaning (paper / df_generator.py)
_DIAC = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")


def normalize_arabic(text):
    text = re.sub("[إأآٱ]", "ا", text)          # camel_tools normalize_alef_ar
    text = text.replace("ى", "ي")                # normalize_alef_maksura_ar
    text = text.replace("ة", "ه")                # normalize_teh_marbuta_ar
    text = _DIAC.sub("", text)                   # dediac_ar
    text = text.replace("وو", "و").replace("يي", "ي").replace("ييي", "ي").replace("اا", "ا")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(.)\1+", r"\1\1", text)
    return text


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = normalize_arabic(text)
    text = re.sub(r"\؟", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


def clean_user_input(text, phrases):
    text = re.sub(r"[A-Za-z]+", " ", text)
    text = "".join(ch for ch in text if not ch.isdigit())
    text = clean_text(text)
    for phrase in phrases:                       # longest first, keep phrases whole
        if phrase in text:
            text = text.replace(phrase, phrase.replace(" ", "_"))
    return [t.replace("_", " ") for t in text.split()]


# ------------------------------------------------------------------ BiLSTM in numpy
def _load_lstm(path):
    import base64
    import io
    with open(path) as f:
        w = dict(np.load(io.BytesIO(base64.b64decode(f.read()))))
    w = {k: v.astype(np.float32) for k, v in w.items()}
    names = sorted({k.split("__")[0] for k in w if k.startswith("bidirectional")})

    def part(layer, direction, suffix):
        for k, v in w.items():
            if k.startswith(names[layer]) and f"{direction}_lstm" in k and k.endswith("__" + suffix):
                return v
        raise KeyError((layer, direction, suffix))

    cells = {(layer, d): (part(layer, d, "kernel"), part(layer, d, "recurrent_kernel"), part(layer, d, "bias"))
             for layer in (0, 1) for d in ("forward", "backward")}
    dense_k = next(v for k, v in w.items() if k.startswith("dense") and k.endswith("__kernel"))
    dense_b = next(v for k, v in w.items() if k.startswith("dense") and k.endswith("__bias"))
    return cells, dense_k, dense_b


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def _lstm(X, cell, reverse=False, return_seq=False):
    K, R, b = cell
    units = R.shape[0]
    h = np.zeros((X.shape[0], units), np.float32)
    c = np.zeros_like(h)
    steps = range(X.shape[1])
    if reverse:
        steps = reversed(list(steps))
    outs = []
    for t in steps:
        z = X[:, t] @ K + h @ R + b
        i, f, g, o = np.split(z, 4, axis=1)
        c = _sig(f) * c + _sig(i) * np.tanh(g)
        h = _sig(o) * np.tanh(c)
        outs.append(h)
    if reverse:
        outs = outs[::-1]
    return np.stack(outs, 1) if return_seq else h


def lstm_predict(X):
    cells, dk, db = _state["lstm"]
    a = np.concatenate([_lstm(X, cells[(0, "forward")], False, True),
                        _lstm(X, cells[(0, "backward")], True, True)], 2)
    b = np.concatenate([_lstm(a, cells[(1, "forward")]),
                        _lstm(a, cells[(1, "backward")], True)], 1)
    return b @ dk + db


# ------------------------------------------------------------------ loading
def _ensure_loaded():
    with _lock:
        if "ready" in _state:
            return
        import pandas as pd
        import torch
        from transformers import AutoModel, AutoTokenizer

        files = _list_drive_folder(MODEL_FOLDER_ID)
        for name in ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                     "special_tokens_map.json", "vocab.txt"]:
            _download(files[name], os.path.join(MODEL_DIR, name))

        torch.set_num_threads(max(1, os.cpu_count() or 1))
        _state["tok"] = AutoTokenizer.from_pretrained(MODEL_DIR)
        _state["bert"] = AutoModel.from_pretrained(MODEL_DIR).eval()
        _state["lstm"] = _load_lstm(os.path.join(HERE, "kalbunyan_lstm.b64"))

        idx = pd.read_csv(os.path.join(HERE, "kalbunyan_index.csv"), encoding="utf-8")
        _state["cluster"] = idx["cluster"].to_numpy()
        _state["text"] = idx["text"].astype(str).tolist()
        _state["video"] = idx["video"].astype(str).tolist()
        _state["emb"] = _dataset_embeddings([clean_text(t) for t in _state["text"]])
        _state["emb_norm"] = _state["emb"] / np.linalg.norm(_state["emb"], axis=1, keepdims=True)
        # multi-word dataset phrases (cleaned) stay one token, longest first
        _state["phrases"] = sorted({clean_text(t) for t in _state["text"] if len(clean_text(t).split()) > 1},
                                   key=len, reverse=True)
        _state["video_ids"] = _list_drive_folder(VIDEO_FOLDER_ID)
        _state["has_video"] = np.array([v in _state["video_ids"] for v in _state["video"]])
        _state["ready"] = True


def embed(text):
    import torch
    with torch.no_grad():
        inputs = _state["tok"](text, return_tensors="pt", truncation=True, padding=True)
        out = _state["bert"](**inputs)
        return out.last_hidden_state.mean(dim=1).numpy().astype(np.float32)


def _dataset_embeddings(texts):
    """Same embeddings as the paper's df.pkl: one text at a time, mean over all tokens.
    Texts with the same token count are batched together, so there is no padding."""
    import torch
    cache = os.path.join(CACHE, "dataset_emb.npy")
    if os.path.exists(cache):
        arr = np.load(cache)
        if arr.shape[0] == len(texts):
            return arr
    tok = _state["tok"]
    ids = [tok(t, truncation=True)["input_ids"] for t in texts]
    groups = {}
    for i, x in enumerate(ids):
        groups.setdefault(len(x), []).append(i)
    out = np.zeros((len(texts), _state["bert"].config.hidden_size), np.float32)
    with torch.no_grad():
        for _, members in groups.items():
            for s in range(0, len(members), 128):
                chunk = members[s:s + 128]
                batch = torch.tensor([ids[i] for i in chunk])
                h = _state["bert"](input_ids=batch).last_hidden_state.mean(dim=1).numpy()
                out[chunk] = h
    os.makedirs(CACHE, exist_ok=True)
    np.save(cache, out)
    return out


def _video_path(name):
    vid = _state["video_ids"].get(name)
    if not vid:
        return None
    try:
        return _download(vid, os.path.join(VIDEO_DIR, vid + ".mp4"))
    except Exception:
        return None


# ------------------------------------------------------------------ prediction
def translate(text):
    _ensure_loaded()
    tokens = clean_user_input(text or "", _state["phrases"])[:MAX_TOKENS]
    steps, clips = [], []
    for token in tokens:
        e = embed(token)
        cluster = int(np.argmax(lstm_predict(e[None, :, :])))
        # only entries whose sign video is available (the Drive set is a subset of the dataset)
        idx = np.where((_state["cluster"] == cluster) & _state["has_video"])[0]
        if len(idx):
            q = e[0] / np.linalg.norm(e[0])
            best = idx[int(np.argmax(_state["emb_norm"][idx] @ q))]
            video = _state["video"][best]
            sign = video.replace(".mp4", "")
            score = SequenceMatcher(None, token, sign).ratio()
        else:
            video, sign, score = None, None, 0.0
        path = _video_path(video) if video and score >= SIMILARITY_THRESHOLD else None
        if path:
            clips.append(path)
            steps.append({"token": token, "mode": "sign", "sign": sign, "score": score, "cluster": cluster})
        else:
            letters = [c for c in token if c.strip()]
            got = [p for p in (_video_path(f"{c}.mp4") for c in letters) if p]
            clips += got
            steps.append({"token": token, "mode": "spell", "sign": sign, "score": score,
                          "cluster": cluster, "letters": letters})
    return steps, clips


def concat(clips):
    if not clips:
        return None
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"{uuid.uuid4().hex}.mp4")
    args = [ff, "-y", "-loglevel", "error"]
    for c in clips:
        args += ["-i", c]
    n = len(clips)
    chains = "".join(f"[{i}:v]scale=480:-2,fps=25,setsar=1,format=yuv420p[v{i}];" for i in range(n))
    chains += "".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[out]"
    args += ["-filter_complex", chains, "-map", "[out]", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "26", "-movflags", "+faststart", out]
    subprocess.run(args, check=True, timeout=180)
    return out


def run(text):
    if not text or not text.strip():
        return None, "<p class='kb-muted'>اكتب جملة عربية لترجمتها إلى لغة الإشارة</p>"
    try:
        steps, clips = translate(text)
        video = concat(clips)
    except Exception as e:
        return None, f"<p class='kb-muted'>حدث خطأ أثناء الترجمة: {html.escape(type(e).__name__)}</p>"
    rows = []
    for s in steps:
        if s["mode"] == "sign":
            how = f"إشارة: <b>{html.escape(s['sign'])}</b>"
        else:
            how = "تهجئة بالأحرف: " + " ".join(html.escape(c) for c in s["letters"])
        rows.append(f"<tr><td><b>{html.escape(s['token'])}</b></td><td>{how}</td>"
                    f"<td dir='ltr'>{s['score']*100:.0f}% · C{s['cluster']}</td></tr>")
    table = ("<table class='kb-tbl'><tr><th>الكلمة</th><th>الترجمة</th><th>التشابه · المجموعة</th></tr>"
             + "".join(rows) + "</table>")
    if not video:
        table += "<p class='kb-muted'>لم يتم العثور على فيديوهات لهذه الكلمات</p>"
    return video, table


# ------------------------------------------------------------------ UI
EXAMPLES = ["السلام عليكم", "شكرا لك", "أريد كأساً من الماء", "أين المستشفى؟", "جود"]

STYLE = """<style>
.kb {direction: rtl; text-align: right;}
.kb textarea {direction: rtl; text-align: right;}
.kb .kb-tbl {width:100%; border-collapse:collapse; font-size:0.95rem;}
.kb .kb-tbl th, .kb .kb-tbl td {padding:8px 10px; border-bottom:1px solid var(--border-color-primary); text-align:right;}
.kb .kb-muted {opacity:.7;}
</style>"""

HEADER = """
<div style="text-align:center">
<h2 style="margin-bottom:4px">كالبنيان — من النص العربي إلى لغة الإشارة</h2>
<p style="margin:0">AraBERT معدَّل + Bidirectional LSTM بدقة 92%، والتهجئة بالأحرف للكلمات غير الموجودة في البيانات</p>
<p class="kb-muted" style="margin-top:6px">أول تشغيل يحتاج دقيقة لتحميل النموذج. فيديوهات الإشارة من الجمعية السعودية للإعاقة السمعية.</p>
</div>
"""


def ui():
    with gr.Column(elem_classes="kb"):
        gr.HTML(STYLE + HEADER)
        inp = gr.Textbox(label="النص العربي", lines=2, rtl=True, placeholder="مثال: السلام عليكم")
        btn = gr.Button("ترجم إلى لغة الإشارة", variant="primary")
        with gr.Row():
            out_video = gr.Video(label="الترجمة بلغة الإشارة", autoplay=True)
            out_steps = gr.HTML()
        gr.Examples(EXAMPLES, inputs=inp, label="أمثلة")
        btn.click(run, inputs=inp, outputs=[out_video, out_steps], api_name="kalbunyan")
        inp.submit(run, inputs=inp, outputs=[out_video, out_steps], api_name=False)


if __name__ == "__main__":
    with gr.Blocks() as demo:
        ui()
    demo.launch()
