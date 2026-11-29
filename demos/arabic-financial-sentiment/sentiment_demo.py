"""
Live demo of the pipeline in:
  "LLM-Based Financial Sentiment Analysis in Arabic: Evidence from Saudi Markets"
  Albaqawi, Albalkhi, Albaiti, Lopedoto — OSACT7 @ LREC 2026 (arXiv:2605.19714)

Pipeline (Section 3 of the paper):
  1. Arabic text cleaning (noise removal, letter-variant unification)
  2. Entity linking: CAMeLBERT NER + curated company alias lexicon, fuzzy match >= 0.80
  3. Length routing: texts over 100 words are summarized first (Appendix B.1 prompt)
  4. Five-class sentiment labeling by three LLMs (GPT-4o Mini and Gemini 2.5 Flash
     from the paper's consensus set, plus GPT-5, the paper's best model, in place of the
     retired GPT-4 Turbo), temperature 0, Appendix B.2 prompt.
     Summarization uses GPT-4o Mini at temperature 0.1, the configuration given in Appendix B.1.
  5. Multi-model consensus: a label is high-confidence when >= 2/3 models agree
"""

import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import gradio as gr
from rapidfuzz import fuzz

from companies import COMPANIES

PAPER_URL = "https://arxiv.org/abs/2605.19714"

# ------------------------------------------------------------------ labels
LABELS = ["إيجابي جداً", "إيجابي", "حيادي", "سلبي", "سلبي جداً"]
LABEL_EN = {
    "إيجابي جداً": "Strongly Positive",
    "إيجابي": "Positive",
    "حيادي": "Neutral",
    "سلبي": "Negative",
    "سلبي جداً": "Strongly Negative",
}
LABEL_COLOR = {
    "إيجابي جداً": "#0f7b3f",
    "إيجابي": "#3aa76d",
    "حيادي": "#6b7280",
    "سلبي": "#d9534f",
    "سلبي جداً": "#a11d1d",
}

# ------------------------------------------------------------------ 1. cleaning
_DIACRITICS = re.compile(r"[ؗ-ًؚ-ْٰ]")
_TATWEEL = re.compile(r"ـ")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\U0000FE0F]",
    flags=re.UNICODE,
)
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Noise removal used before the LLM sees the text."""
    t = _URL.sub(" ", text)
    t = _MENTION.sub(" ", t)
    t = t.replace("#", " ").replace("_", " ")
    t = _EMOJI.sub(" ", t)
    t = _DIACRITICS.sub("", t)
    t = _TATWEEL.sub("", t)
    t = t.replace("،", "، ").replace("؟", "؟ ")
    return _SPACES.sub(" ", t).strip()


def normalize(text: str) -> str:
    """Letter-variant unification used for matching."""
    t = re.sub("[إأآٱ]", "ا", text)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = re.sub(r"[^\w\s]", " ", t)
    return _SPACES.sub(" ", t).strip().lower()


# ------------------------------------------------------------------ 2. entity linking
ALIASES = []  # (normalized alias, canonical name, ticker)
for name, ticker, aliases in COMPANIES:
    for a in set(aliases + [name]):
        ALIASES.append((normalize(a), name, ticker))

_ner = None


def get_ner():
    global _ner
    if _ner is None:
        from transformers import pipeline
        _ner = pipeline(
            "ner",
            model="CAMeL-Lab/bert-base-arabic-camelbert-msa-ner",
            aggregation_strategy="simple",
        )
    return _ner


def _best_alias(span: str):
    s = normalize(span)
    if not s:
        return None
    best = None
    for alias, name, ticker in ALIASES:
        # short aliases must match exactly to avoid false hits
        if len(alias) <= 4:
            score = 100.0 if s == alias else 0.0
        else:
            score = fuzz.ratio(s, alias)
            # every word of the alias must also be close to the span's words,
            # so "X السعودية" never matches "Y السعودية"
            if score >= 80:
                sw, aw = s.split(), alias.split()
                if len(sw) != len(aw) or any(fuzz.ratio(x, y) < 75 for x, y in zip(sw, aw)):
                    score = 0.0
        if score >= 80 and (best is None or score > best[0]):
            best = (score, name, ticker)
    return best


def link_entities(text: str):
    """CAMeLBERT ORG spans + lexicon scan, matched to aliases at >= 0.80."""
    candidates = []
    try:
        for ent in get_ner()(text):
            if ent.get("entity_group") == "ORG":
                candidates.append((ent["word"].replace(" ##", "").replace("##", ""), "NER"))
    except Exception:
        pass

    # lexicon-assisted detection over word n-grams
    words = normalize(text).split()
    for n in (1, 2, 3, 4):
        for i in range(len(words) - n + 1):
            gram = " ".join(words[i : i + n])
            # also try without a leading conjunction/preposition (و، ب، ل، ف)
            candidates.append((gram, "Lexicon"))
            if gram[:1] in "وبلف" and len(gram) > 4:
                candidates.append((gram[1:], "Lexicon"))

    found = {}
    for span, source in candidates:
        hit = _best_alias(span)
        if hit:
            score, name, ticker = hit
            prev = found.get(ticker)
            if prev is None or score > prev["score"] or (source == "NER" and prev["source"] != "NER"):
                found[ticker] = {"name": name, "ticker": ticker, "mention": span,
                                 "score": score, "source": source}
    return list(found.values())


# ------------------------------------------------------------------ prompts (Appendix B)
SUM_SYSTEM = (
    "أنت نظام تلخيص مالي دقيق. استخرج المعلومات المالية الأساسية فقط "
    "دون أي تفسير أو إعادة صياغة غير ضرورية أو إضافة معلومات."
)
SUM_PROMPT = (
    "لخّص النص المالي التالي بدقة وإيجاز ودون إضافة أي معلومات أو أرقام جديدة غير مذكورة فيه. "
    "ركّز على استخراج المعلومات الأساسية باستخدام الأرقام الفعلية المذكورة.\n"
    "قبل التلخيص: تجاهل تماماً أي عبارات ترحيبية أو دعائية أو تحيات أو اقتباسات دينية "
    "أو أدعية لا علاقة لها بالمحتوى المالي.\n"
    "لا تضف أي عبارات ختامية أو تعليقات خارج النص المالي.\n\n"
    "النص: {input_text}\n\nالتلخيص:"
)

CLS_SYSTEM = (
    "أنت خبير في تصنيف المشاعر المالية باللغة العربية. "
    "أجب فقط بإحدى الفئات الخمس المحددة."
)
CLS_PROMPT = """صنّف النص المالي العربي التالي إلى واحدة فقط من الفئات الخمس:
إيجابي جداً، إيجابي، حيادي، سلبي، سلبي جداً.

استخدم الكلمات المفتاحية التالية للمساعدة على تحديد التصنيف بدقة:
إيجابي جداً: ارتفاع الأرباح، تحسن الأداء المالي، زيادة الأرباح، عائد ممتاز، نجاح مبيعات، تحقيق أرباح كبيرة، ارتفاع السوق، مضاعفة العائد، صفقة رابحة، زيادة رأس المال، اكتتاب ناجح، توسع استثماري، عائد استثماري مرتفع، تقدم مستمر في التداول
إيجابي: تحسن، زيادة، نمو، ربح معتدل، تقدم في التداول، فائدة مالية، سوق مستقر، خطوة جيدة، تحسن المؤشرات، عائد استثماري
حيادي: ثبات، مستقر، محايد، لا تغيير ملحوظ، تداول معتدل، سوق بدون اتجاه واضح، استقرار الأسعار، عدم وجود تقلبات
سلبي: تراجع، خسارة، هبوط الأسهم، مشكلة مالية، مخاطر السوق، انخفاض الأرباح، تراجع المؤشرات، تراجع العوائد، انخفاض التداول، خسارة صغيرة
سلبي جداً: انهيار السوق، خسائر فادحة، فشل المشروع، أزمة مالية، خسارة كبيرة في التداول، مخاطر عالية، إفلاس، تراجع حاد، هبوط قياسي، خسائر متكررة، انخفاض حاد في الأسهم

النص:
{input_text}

أعد فقط الكلمة التي تمثل التصنيف. لا تضف أي شروحات أو مقدمات."""


def parse_label(raw: str):
    t = normalize(raw or "")
    if "جدا" in t:
        if "ايجابي" in t:
            return "إيجابي جداً"
        if "سلبي" in t:
            return "سلبي جداً"
    for lab in ("ايجابي", "سلبي", "حيادي", "محايد"):
        if lab in t:
            return {"ايجابي": "إيجابي", "سلبي": "سلبي", "حيادي": "حيادي", "محايد": "حيادي"}[lab]
    low = (raw or "").lower()
    for en, ar in (("strongly positive", "إيجابي جداً"), ("strongly negative", "سلبي جداً"),
                   ("positive", "إيجابي"), ("negative", "سلبي"), ("neutral", "حيادي")):
        if en in low:
            return ar
    return None


# ------------------------------------------------------------------ model clients
# The three labeling models from the paper. On this Space they are reached through
# OpenRouter (one key); direct OpenAI / Gemini keys work too.
# GPT-4 Turbo (one of the paper's three labelers) has since been retired by OpenAI,
# so its seat goes to GPT-5, the best model in the paper's benchmark (Macro-F1 0.829).
MODELS = {
    "GPT-5": ("openai/gpt-5", "openai", "gpt-5"),
    "GPT-4o Mini": ("openai/gpt-4o-mini", "openai", "gpt-4o-mini"),
    "Gemini 2.5 Flash": ("google/gemini-2.5-flash", "gemini", "gemini-2.5-flash"),
}


def _has_key(provider):
    if os.environ.get("OPENROUTER_API_KEY"):
        return True
    if provider == "openai":
        return bool(os.environ.get("OPENAI_API_KEY"))
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def llm(name, system, user, max_tokens=50, temperature=0.0):
    router_id, provider, direct_id = MODELS[name]
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if os.environ.get("OPENROUTER_API_KEY"):
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
                        base_url="https://openrouter.ai/api/v1")
        if name == "GPT-5":
            r = client.chat.completions.create(model=router_id, messages=msgs, max_tokens=400,
                                               extra_body={"reasoning": {"effort": "minimal"}})
            return (r.choices[0].message.content or "").strip()
        extra = {"reasoning": {"enabled": False}} if provider == "gemini" else {}
        r = client.chat.completions.create(model=router_id, messages=msgs, temperature=temperature,
                                           max_tokens=max_tokens, extra_body=extra or None)
        return (r.choices[0].message.content or "").strip()
    if name == "GPT-5":
        from openai import OpenAI
        r = OpenAI(api_key=os.environ["OPENAI_API_KEY"]).chat.completions.create(
            model=direct_id, messages=msgs, max_completion_tokens=400, reasoning_effort="minimal")
        return (r.choices[0].message.content or "").strip()
    if provider == "openai":
        from openai import OpenAI
        r = OpenAI(api_key=os.environ["OPENAI_API_KEY"]).chat.completions.create(
            model=direct_id, messages=msgs, temperature=temperature, max_tokens=max_tokens)
        return (r.choices[0].message.content or "").strip()
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"])
    r = client.models.generate_content(
        model=direct_id, contents=user,
        config=types.GenerateContentConfig(system_instruction=system, temperature=temperature, top_k=1,
                                           thinking_config=types.ThinkingConfig(thinking_budget=0)))
    return (r.text or "").strip()


LABELERS = list(MODELS)

# simple daily cap so a public demo can't run up the API bill
import datetime as _dt
_usage = {"day": None, "n": 0}
DAILY_CAP = int(os.environ.get("SENTIMENT_RUNS_PER_DAY", "300"))


def _allow_run():
    today = _dt.date.today()
    if _usage["day"] != today:
        _usage.update(day=today, n=0)
    if _usage["n"] >= DAILY_CAP:
        return False
    _usage["n"] += 1
    return True


def run_labeler(name, text):
    if not _has_key(MODELS[name][1]):
        return name, None, "مفتاح API غير مضبوط"
    try:
        raw = llm(name, CLS_SYSTEM, CLS_PROMPT.format(input_text=text))
        lab = parse_label(raw)
        return name, lab, None if lab else f"رد غير صالح: {raw[:40]}"
    except Exception as e:
        return name, None, f"خطأ: {type(e).__name__}"


# ------------------------------------------------------------------ full pipeline
def run_pipeline(text):
    """Runs the paper's steps and returns a plain dict (used by the UI and the JSON API)."""
    if not text or not text.strip():
        return {"error": "empty"}
    if not _allow_run():
        return {"error": "cap"}

    cleaned = clean_text(text[:4000])
    n_words = len(cleaned.split())
    ents = sorted(link_entities(cleaned), key=lambda x: -x["score"])

    summarized, model_input = False, cleaned
    if n_words > 100 and _has_key("openai"):
        try:
            model_input = llm("GPT-4o Mini", SUM_SYSTEM, SUM_PROMPT.format(input_text=cleaned),
                              max_tokens=150, temperature=0.1)
            summarized = True
        except Exception:
            model_input = cleaned

    with ThreadPoolExecutor(max_workers=3) as ex:
        votes = list(ex.map(lambda n: run_labeler(n, model_input), LABELERS))

    valid = [lab for _, lab, _ in votes if lab]
    out = {
        "cleaned": cleaned, "words": n_words, "summarized": summarized,
        "summary": model_input if summarized else None,
        "votes": [{"model": n, "label": lab, "label_en": LABEL_EN.get(lab), "error": err}
                  for n, lab, err in votes],
        "entities": ents, "label": None, "label_en": None, "agree": 0, "total": len(LABELERS),
    }
    if valid:
        top, count = Counter(valid).most_common(1)[0]
        out.update(label=top, label_en=LABEL_EN[top], agree=count, color=LABEL_COLOR[top],
                   high_conf=count >= 2)
    return out


def analyze(text):
    r = run_pipeline(text)
    if r.get("error") == "empty":
        return ("<p style='text-align:center'>اكتب نصاً مالياً للتحليل</p>", "", "", "")
    if r.get("error") == "cap":
        return ("<div class='res'><div class='sub'>وصل الديمو للحد اليومي من التحليلات، جرّب بكرة</div></div>", "", "", "")

    if not r["label"]:
        result_html = ("<div class='res'><div class='lab' style='color:#a11d1d'>تعذّر التصنيف</div>"
                       "<div class='sub'>تحقق من إعداد مفاتيح النماذج</div></div>")
    else:
        count, total = r["agree"], r["total"]
        if count == total:
            agree, conf = f"إجماع كامل {count}/{total}", "ثقة عالية"
        elif count >= 2:
            agree, conf = f"اتفاق {count}/{total}", "ثقة عالية (≥ 2/3 كما في الورقة)"
        else:
            agree, conf = "لا يوجد اتفاق بين النماذج", "ثقة منخفضة — حالة حدّية"
        result_html = (f"<div class='res'><div class='lab' style='color:{r['color']}'>{r['label']}</div>"
                       f"<div class='en'>{r['label_en']}</div><div class='sub'>{agree} · {conf}</div></div>")

    rows = []
    for v in r["votes"]:
        cell = (f"<span style='color:{LABEL_COLOR[v['label']]};font-weight:600'>{v['label']}</span>"
                if v["label"] else f"<span style='color:#999'>{v['error']}</span>")
        rows.append(f"<tr><td dir='ltr'>{v['model']}</td><td>{cell}</td></tr>")
    votes_html = "<table class='tbl'><tr><th>النموذج</th><th>التصنيف</th></tr>" + "".join(rows) + "</table>"

    if r["entities"]:
        erows = "".join(f"<tr><td>{e['name']}</td><td dir='ltr'>{e['ticker']}</td><td>{e['mention']}</td>"
                        f"<td dir='ltr'>{e['score']:.0f}% · {e['source']}</td></tr>" for e in r["entities"])
        ents_html = ("<table class='tbl'><tr><th>الشركة</th><th>الرمز</th><th>الذكر في النص</th>"
                     "<th>التطابق</th></tr>" + erows + "</table>")
    else:
        ents_html = "<p class='muted'>لم يتم التعرف على شركة مدرجة في النص</p>"

    steps = [f"<li><b>التنظيف:</b> {r['cleaned']}</li>",
             f"<li><b>عدد الكلمات:</b> {r['words']} — "
             + ("أطول من 100 كلمة، تم التلخيص قبل التصنيف</li>" if r["summarized"]
                else "أقل من 100 كلمة، يذهب مباشرة للتصنيف</li>")]
    if r["summarized"]:
        steps.append(f"<li><b>الملخص:</b> {r['summary']}</li>")
    return result_html, votes_html, ents_html, "<ol class='steps'>" + "".join(steps) + "</ol>"


def analyze_json(text: str) -> str:
    """JSON endpoint used by the portfolio site (joudalbaiti.github.io)."""
    import json
    return json.dumps(run_pipeline(text), ensure_ascii=False)


# ------------------------------------------------------------------ UI
EXAMPLES = [
    "أعلنت أرامكو السعودية عن ارتفاع صافي أرباحها في الربع الثالث بنسبة 15% مقارنة بالفترة نفسها من العام الماضي، مدعومة بزيادة الإنتاج وتحسن أسعار النفط.",
    "سهم الراجحي يمر بتصحيح فني بعد موجة الصعود الأخيرة",
    "سهم المراعي مرتاح اليوم والسيولة داخله بقوة 🔥",
    "ممتاز، خسارة جديدة لسهم الكهرباء!",
    "استقر مؤشر السوق الرئيسية تاسي عند مستوى 11,200 نقطة وسط تداولات هادئة",
    "تكبدت الشركة خسائر فادحة للربع الرابع على التوالي وسط مخاوف من أزمة سيولة حادة",
]

STYLE = """<style>
.afsa {direction: rtl; text-align: right;}
.afsa textarea {direction: rtl; text-align: right;}
.afsa .res {text-align:center; padding:18px 8px; border-radius:14px; background:var(--block-background-fill); border:1px solid var(--border-color-primary);}
.afsa .res .lab {font-size:2.2rem; font-weight:700;}
.afsa .res .en {font-size:0.95rem; opacity:.7; direction:ltr;}
.afsa .res .sub {margin-top:6px; font-size:0.95rem;}
.afsa .tbl {width:100%; border-collapse:collapse; font-size:0.95rem;}
.afsa .tbl th, .afsa .tbl td {padding:8px 10px; border-bottom:1px solid var(--border-color-primary); text-align:right;}
.afsa .steps li {margin-bottom:6px;}
.afsa .muted {opacity:.65;}
</style>"""

HEADER = f"""
<div style="text-align:center">
<h2 style="margin-bottom:4px">تحليل المشاعر المالية العربية — السوق السعودي</h2>
<p style="margin:0">ديمو حي لمنهجية ورقتي المنشورة
<a href="{PAPER_URL}" target="_blank" dir="ltr">LLM-Based Financial Sentiment Analysis in Arabic: Evidence from Saudi Markets</a>
— OSACT7 @ LREC 2026</p>
<p class="muted" style="margin-top:6px">تنظيف النص ← ربط الشركات (CAMeLBERT NER + قاموس الشركات) ← تلخيص النصوص الطويلة ← تصنيف خماسي بإجماع ثلاثة نماذج لغوية (GPT-5، GPT-4o Mini، Gemini 2.5 Flash)</p>
</div>
"""

FOOTER = """<p class="muted" style="text-align:center;font-size:.85rem">لأغراض بحثية وتوضيحية فقط، وليس توصية استثمارية.</p>"""


def ui():
    with gr.Column(elem_classes="afsa"):
        gr.HTML(STYLE + HEADER)
        inp = gr.Textbox(label="النص المالي (خبر أو تغريدة)", lines=5, rtl=True,
                         placeholder="مثال: ارتفعت أرباح مصرف الراجحي في الربع الأخير...")
        btn = gr.Button("حلّل المشاعر", variant="primary")
        out_result = gr.HTML()
        with gr.Row():
            with gr.Column():
                gr.Markdown("### تصويت النماذج الثلاثة", rtl=True)
                out_votes = gr.HTML()
            with gr.Column():
                gr.Markdown("### الشركات المكتشفة", rtl=True)
                out_ents = gr.HTML()
        with gr.Accordion("خطوات المعالجة", open=False):
            out_steps = gr.HTML()
        gr.Examples(EXAMPLES, inputs=inp, label="أمثلة من حالات الورقة: تصحيح فني، لهجة خليجية، سخرية")
        gr.HTML(FOOTER)
        outs = [out_result, out_votes, out_ents, out_steps]
        btn.click(analyze, inputs=inp, outputs=outs, api_name="sentiment")
        inp.submit(analyze, inputs=inp, outputs=outs, api_name=False)


if __name__ == "__main__":
    with gr.Blocks() as demo:
        ui()
    demo.launch()
