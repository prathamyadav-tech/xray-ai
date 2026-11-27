"""Streamlit dashboard for the AI-powered chest X-ray learning prototype."""
from __future__ import annotations

import hashlib
import html
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import streamlit as st
from PIL import Image

from src import config
from src.explain import api_key, llm_explanation, local_explanation
from src.gradcam import compute_heatmap, has_signal, overlay
from src.model import load_model
from src.predict import band, predict_all
from src.preprocess import InvalidImageError, preprocess, validate_upload

st.set_page_config(page_title="ChestAI · X-ray Insight", page_icon="🫁", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--ink:#1c2b43;--muted:#718096;--line:#e2eaf0;--blue:#08749a;--teal:#10b7a2}
.stApp{background:#f6f9fb;color:var(--ink)} html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp header[data-testid="stHeader"],[data-testid="stToolbar"]{display:none!important}
.block-container{max-width:1240px;padding:1.25rem 2rem 3rem}
h1,h2,h3{font-family:'Manrope',sans-serif!important;color:var(--ink);letter-spacing:-.03em}
[data-testid="stSidebar"]{background:#f1f6f8;border-right:1px solid #e3edf1}
[data-testid="stFileUploader"] section{background:#f8fcfd;border:1px dashed #b8ccd7;border-radius:13px}
[data-testid="stFileUploader"] button{border-radius:8px}
.brand{display:flex;align-items:center;gap:10px;font:800 18px Manrope,sans-serif;letter-spacing:-.04em;margin:0 0 18px}
.brandmark{height:34px;width:34px;border-radius:11px;background:linear-gradient(145deg,#08749a,#10b7a2);display:grid;place-items:center;color:white;font-size:18px}
.hero{display:grid;grid-template-columns:1.15fr .85fr;background:linear-gradient(118deg,#13243d 0%,#123e5b 66%,#087986 100%);border-radius:22px;overflow:hidden;min-height:224px;box-shadow:0 18px 40px #183d5224;color:white;position:relative;margin-bottom:16px}
.hero-copy{padding:31px 35px;position:relative;z-index:1}.eyebrow{font-size:10px;text-transform:uppercase;letter-spacing:.2em;color:#8de4d7;font-weight:700}
.hero h1{color:white!important;font-size:clamp(28px,3.2vw,40px);line-height:1.15;margin:12px 0 10px;max-width:600px}
.hero p{color:#d0e2ed;line-height:1.65;margin:0;max-width:620px;font-size:14px}
.pill{display:inline-block;margin-top:15px;padding:6px 10px;border:1px solid #ffffff36;border-radius:99px;color:#d8f9f1;font-size:10px}
.hero-art{display:grid;place-items:center;position:relative;min-height:210px}.orbit{position:absolute;border:1px solid #a7e4eb28;border-radius:50%;width:260px;height:260px}.orbit:before,.orbit:after{content:'';position:absolute;border:1px solid #a7e4eb20;border-radius:50%;inset:24px}.orbit:after{inset:52px}.xray-icon{width:190px;position:relative;z-index:1;filter:drop-shadow(0 8px 20px #04172e66)}
.section-label{color:#087da0;font-size:10px;text-transform:uppercase;letter-spacing:.16em;font-weight:800;margin:20px 0 9px}
.steps{display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin:10px 0 18px}.step{border:1px solid #dfe8ed;border-radius:11px;background:white;padding:10px 9px;color:#526478;font-size:10px;font-weight:600;min-height:56px;box-shadow:0 3px 12px #102a430a}.step b{display:inline-grid;place-items:center;border-radius:50%;width:20px;height:20px;background:#eef3f6;color:#607589;margin-right:5px}.step.active{background:#e9f7f7;border-color:#b8e7df;color:#087b75}.step.active b{background:#0b8d91;color:#fff}
.section-head{display:flex;justify-content:space-between;align-items:end;margin:20px 0 11px}.section-head h2{font-size:18px;margin:3px 0}.section-head p{color:var(--muted);margin:4px 0 0;font-size:11px}.smallcaps{font-size:9px;color:#087c9b;font-weight:800;letter-spacing:.15em;text-transform:uppercase}
.card{background:white;border:1px solid var(--line);border-radius:15px;box-shadow:0 10px 28px #16324b09;overflow:hidden}.cardtop{display:flex;align-items:center;justify-content:space-between;padding:15px 17px 11px}.cardtitle{font:700 13px Manrope,sans-serif}.sub{font-size:10px;color:var(--muted);margin-top:4px}.badge{font-size:9px;font-weight:700;border-radius:99px;padding:6px 9px;background:#ebf8f3;color:#13836d;white-space:nowrap}.uploadzone{margin:0 14px 13px;border:1px dashed #b8ccd7;background:#f9fcfd;border-radius:11px;padding:10px 12px;display:flex;align-items:center;gap:12px;min-height:57px}.fileicon{width:34px;height:37px;border-radius:9px;background:#e8f4f8;color:#0b759a;display:grid;place-items:center;font-size:18px}.filename{font-weight:700;font-size:11px}.filesub{font-size:9px;color:var(--muted);margin-top:3px}.imagepair{display:grid;grid-template-columns:1fr 1fr;gap:10px;padding:0 14px 14px}.imagebox{border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#102033;position:relative;min-height:166px;display:grid;place-items:center}.imagebox img{width:100%;height:166px;object-fit:contain;opacity:.9;filter:grayscale(1) contrast(1.1);background:#101e2d}.tag{position:absolute;bottom:8px;left:8px;background:#102033db;color:#f4f8fc;padding:5px 7px;border-radius:6px;font-size:8px;font-weight:600}
.st-key-image_card,.st-key-score_card,.st-key-explain_card,.st-key-heat_card{background:white!important;border:1px solid var(--line)!important;border-radius:15px!important;box-shadow:0 10px 28px #16324b09!important;padding:0 14px 13px!important}
.scorelist{padding:2px 17px 4px}.score{display:grid;grid-template-columns:1.3fr 2fr 36px;align-items:center;gap:9px;padding:10px 0;border-top:1px solid #eef2f5}.score:first-child{border-top:0}.score-name{font-size:10px;font-weight:600}.track{height:7px;border-radius:9px;background:#edf2f4;overflow:hidden}.fill{height:100%;border-radius:9px;background:linear-gradient(90deg,#0e94a6,#11bea2)}.value{font-size:10px;font-weight:700;text-align:right}.score-note{font-size:9px;color:#8190a1;padding:5px 17px 14px}
.explain{padding:0 17px 16px}.llm-head{display:flex;align-items:center;gap:8px;margin:3px 0 11px}.spark{width:26px;height:26px;background:#e9f7f5;border-radius:8px;color:#078b84;display:grid;place-items:center;font-size:14px}.llm-head b{font:700 11px Manrope,sans-serif}.llm-head span{font-size:9px;color:#8694a3;display:block;margin-top:2px}.explain p{line-height:1.62;color:#4f6074;font-size:11px;margin:0 0 10px}.explain strong{color:#253953}.callout{border-left:3px solid #11a998;background:#f0faf8;padding:9px 11px;border-radius:0 8px 8px 0;color:#456d6a;font-size:10px;line-height:1.55}
.heatmap{margin:0 14px 12px;border-radius:10px;overflow:hidden;background:#101d2c;position:relative;height:174px;display:grid;place-items:center}.heatmap img{width:100%;height:100%;object-fit:contain;opacity:.76;filter:grayscale(1) contrast(1.12)}.heat-label{position:absolute;left:10px;top:9px;color:#dce8f1;font-size:8px;text-transform:uppercase;letter-spacing:.1em}.heat-foot{padding:0 14px 14px;color:#738296;font-size:9px}
.footnote{display:flex;justify-content:space-between;color:#8a98a7;font-size:9px;padding:18px 3px 0}.footnote b{color:#5c6d7e}
@media(max-width:850px){.block-container{padding:1rem}.hero{grid-template-columns:1fr}.hero-art{display:none}.steps{grid-template-columns:repeat(2,1fr)}.section-head{align-items:start;gap:8px;flex-direction:column}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the chest X-ray model (first run may download weights)...")
def get_model():
    return load_model()


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def analyse(data: bytes, name: str) -> dict:
    key = hashlib.sha256(data).hexdigest()
    cache = st.session_state.setdefault("analyses", {})
    if key in cache:
        return cache[key]
    image = validate_upload(data, name)
    prepared = preprocess(image)
    model = get_model()
    result = {
        "key": key,
        "original": np.asarray(image.convert("L")),
        "pre": prepared,
        "scores": predict_all(model, prepared.tensor),
        "heatmaps": {},
        "heatmap_errors": {},
    }
    cache.clear()
    cache[key] = result
    return result


def score_rows(scores: dict[str, float]) -> str:
    rows = []
    for target, raw_score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
        score = float(raw_score)
        label = config.DISPLAY_NAMES.get(target, target.replace("_", " "))
        rows.append(
            f'<div class="score"><span class="score-name">{label}</span>'
            f'<span class="track"><i class="fill" style="display:block;width:{score * 100:.1f}%"></i></span>'
            f'<span class="value">{score:.3f}</span></div>'
        )
    return "".join(rows)


def show_card_header(title: str, subtitle: str, badge: str | None = None):
    badge_html = f'<span class="badge">{badge}</span>' if badge else ""
    st.markdown(
        f'<div class="cardtop"><div><div class="cardtitle">{title}</div>'
        f'<div class="sub">{subtitle}</div></div>{badge_html}</div>',
        unsafe_allow_html=True,
    )


st.markdown('<div class="brand"><span class="brandmark">✳</span> ChestAI</div>', unsafe_allow_html=True)
st.markdown("""
<section class="hero"><div class="hero-copy">
  <div class="eyebrow">Explainable medical imaging · Educational prototype</div>
  <h1>See the image.<br>Understand the insight.</h1>
  <p>Explore model scores and visual explanations for a chest X-ray in one clear, guided dashboard. Designed for learning and research.</p>
  <span class="pill">Research &amp; educational prototype · Human review required</span>
</div><div class="hero-art"><div class="orbit"></div>
<svg class="xray-icon" viewBox="0 0 260 260" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Chest X-ray plate icon">
  <rect x="26" y="18" width="208" height="224" rx="27" fill="#A7DCEB" fill-opacity=".055" stroke="#B8E6F1" stroke-width="3"/>
  <path d="M52 18v26h58V18m0 0v26h57V18" stroke="#B8E6F1" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="69" cy="31" r="3.5" fill="#D7F2F6"/><path d="M82 31h15" stroke="#D7F2F6" stroke-width="4" stroke-linecap="round"/>
  <path d="M130 72v37m0-20-28 18m28-18 28 18m-28-6v72" stroke="#D7F2F6" stroke-width="4" stroke-linecap="round"/>
  <path d="M119 108c-14-14-28-20-39-13-13 8-20 31-25 54-6 25-3 43 11 50 12 6 28 1 37-10 6-7 11-16 16-20m22-53c14-14 28-20 39-13 13 8 20 31 25 54 6 25 3 43-11 50-12 6-28 1-37-10-6-7-11-16-16-20" fill="#A7DCEB" fill-opacity=".13" stroke="#B8E6F1" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M66 132c12 11 24 16 39 16m-44 4c11 10 23 14 38 14m-35 5c10 9 20 12 33 12m97-51c-12 11-24 16-39 16m44 4c-11 10-23 14-38 14m35 5c-10 9-20 12-33 12" stroke="#D7F2F6" stroke-width="3" stroke-linecap="round"/>
  <path d="M114 211h32m-27 10h22" stroke="#B8E6F1" stroke-width="3" stroke-linecap="round"/>
</svg>
</div></section>
""", unsafe_allow_html=True)
st.markdown('<div class="section-label">Image → insight pipeline</div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### About ChestAI")
    st.write("A learning prototype using a pretrained DenseNet121 model and Grad-CAM visual explanations.")
    st.markdown("**Privacy:** images are processed in memory and are never sent to the text explanation service.")
    st.divider()
    st.caption("Groq explanations are optional. Only score metadata is sent, and only after you opt in.")
    with st.expander("Set up optional LLM explanation"):
        st.markdown(
            "Add `GROQ_API_KEY` to `.streamlit/secrets.toml` or your environment. "
            "The model defaults to Groq's supported `openai/gpt-oss-120b`; optionally set `GROQ_MODEL` "
            "to a model available to your account. `llama-3.3-70b-versatile` may require enterprise access. "
            "The app sends the finding scores and heatmap status only; it never uploads the image."
        )

left, right = st.columns([1.45, 1])
with left:
    upload = st.file_uploader("Choose a chest X-ray", type=["png", "jpg", "jpeg"], help="PNG or JPG · max 10 MB")
with right:
    samples = sorted(config.SAMPLE_DIR.glob("*.png")) + sorted(config.SAMPLE_DIR.glob("*.jp*g"))
    sample_choice = st.selectbox(
        "Or use the public sample image",
        [None] + samples,
        format_func=lambda path: "Choose a public sample…" if path is None else path.name,
    )

data, name = (upload.getvalue(), upload.name) if upload is not None else (None, None)
if data is None and sample_choice is not None:
    data, name = sample_choice.read_bytes(), sample_choice.name

if data is None:
    st.markdown("""
    <div class="card" style="padding:22px;margin-top:8px"><div class="smallcaps">Ready when you are</div>
    <div class="cardtitle" style="font-size:17px;margin-top:6px">Start with an X-ray or the included public sample</div>
    <div class="sub" style="font-size:11px;line-height:1.7;margin-top:7px">The app checks the image, prepares a model-sized view, calculates scores, and builds an optional Grad-CAM explanation. No image is saved.</div></div>
    """, unsafe_allow_html=True)
    st.info(config.DISCLAIMER, icon="⚕️")
    st.stop()

try:
    with st.spinner("Validating the image and running the model…"):
        result = analyse(data, name)
except InvalidImageError as error:
    st.error(str(error))
    st.stop()
except Exception as error:
    st.error(f"The model could not analyse this image: {error}")
    st.stop()

scores = result["scores"]
result.setdefault("heatmap_errors", {})
st.markdown("""
<div class="steps">
 <div class="step active"><b>✓</b> Upload X-ray</div><div class="step active"><b>✓</b> Validate &amp; preprocess</div>
 <div class="step active"><b>✓</b> Resize &amp; normalize</div><div class="step active"><b>✓</b> DenseNet121 features</div>
 <div class="step active"><b>✓</b> Prediction + Grad-CAM</div><div class="step active"><b>6</b> Review results</div>
</div>
""", unsafe_allow_html=True)
st.markdown(f'<div class="section-head"><div><div class="smallcaps">Your analysis</div><h2> A guided look at the model output</h2><p>{html.escape(name)} · Image processed in memory</p></div><span class="badge">✓ &nbsp;Analysis complete</span></div>', unsafe_allow_html=True)

image_col, score_col = st.columns([1.08, .92], gap="medium")
with image_col:
    with st.container(border=True, key="image_card"):
        show_card_header("Image preparation", "Validated · centre-cropped · normalized · resized to 224 × 224", "Ready")
        st.markdown(f'<div class="uploadzone"><div class="fileicon">▧</div><div><div class="filename">{html.escape(name)}</div><div class="filesub">Public or anonymised image · processed locally</div></div></div>', unsafe_allow_html=True)
        image_a, image_b = st.columns(2, gap="small")
        image_a.image(result["original"], caption="01 · Original X-ray", use_container_width=True)
        image_b.image(result["pre"].display, caption="02 · Model input · 224 × 224", use_container_width=True)

with score_col:
    with st.container(border=True, key="score_card"):
        show_card_header("AI prediction scores", f"DenseNet121 · {len(scores)} model findings", "Model output")
        st.markdown(f'<div class="scorelist">{score_rows(scores)}</div><div class="score-note">This is a multi-label model: several findings can score highly at once. Scores are model outputs, not calibrated probabilities or a diagnosis; ranking alone cannot confirm pneumonia.</div>', unsafe_allow_html=True)

st.markdown('<div class="section-head"><div><div class="smallcaps">Explain &amp; inspect</div><h2>What might this result mean?</h2><p>A score summary and visual context for the selected finding.</p></div></div>', unsafe_allow_html=True)
language_col, finding_col, opacity_col = st.columns([1, 1.1, 1])
language = language_col.selectbox(
    "Explanation language",
    ["English", "Hindi"],
    format_func=lambda option: "हिन्दी · आसान भाषा" if option == "Hindi" else "English",
)
finding_options = sorted(scores, key=scores.get, reverse=True)
finding = finding_col.selectbox(
    "Finding to explain",
    finding_options,
    index=0,
    format_func=lambda target: config.DISPLAY_NAMES.get(target, target.replace("_", " ")),
    help="Starts with the highest model score. Grad-CAM is available for every model output.",
)
alpha = opacity_col.slider("Heatmap opacity", min_value=0.0, max_value=1.0, value=0.45, step=0.05)

if finding not in result["heatmaps"]:
    with st.spinner("Generating Grad-CAM visualization…"):
        try:
            result["heatmaps"][finding] = compute_heatmap(get_model(), result["pre"].tensor, finding)
        except Exception as error:
            result["heatmap_errors"][finding] = str(error)
            result["heatmaps"][finding] = None
heat = result["heatmaps"][finding]
heat_error = result["heatmap_errors"].get(finding)
heat_signal = heat is not None and has_signal(heat)
heat_overlay = overlay(result["pre"].display, heat, alpha) if heat_signal else np.repeat(result["pre"].display[..., None], 3, axis=2)

explain_col, heat_col = st.columns(2, gap="medium")
with explain_col:
    with st.container(border=True, key="explain_card"):
        show_card_header("Plain-language explanation", "A readable summary of the selected model output", "✦ &nbsp;Result explainer")
        use_cloud = st.checkbox(
            "Send scores only to Groq for an AI-generated explanation (image stays here)",
            key=f"cloud_explanation_{result['key']}_{finding}_{language}",
        )
        explanation = local_explanation(scores, finding, heat_signal, language)
        if use_cloud:
            key = api_key()
            if not key:
                st.warning("No Groq API key is configured. Add GROQ_API_KEY to .streamlit/secrets.toml and restart the app. Showing the local score summary instead.")
            else:
                cache = st.session_state.setdefault("explanations", {})
                cache_key = (result["key"], finding, language, "groq")
                if cache_key not in cache:
                    try:
                        with st.spinner("Preparing a score-only explanation…"):
                            cache[cache_key] = llm_explanation(scores, finding, heat_signal, key, language)
                    except RuntimeError as error:
                        st.warning(f"AI explanation is unavailable right now. Showing the local summary. ({error})")
                explanation = cache.get(cache_key, explanation)
        st.markdown('<div class="llm-head"><div class="spark">✧</div><div><b>Result explainer</b><span>Grounded in scores and heatmap status · no image sent</span></div></div>', unsafe_allow_html=True)
        st.markdown(explanation)
        if language == "Hindi":
            st.markdown('<div class="callout"><strong>सिर्फ सीखने के लिए।</strong> यह ऐप बीमारी की पुष्टि या इलाज की सलाह नहीं देता। एक्स-रे को डॉक्टर से समझें।</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="callout"><strong>For learning only.</strong> This prototype is not a medical device and cannot provide a diagnosis. A qualified medical professional should interpret any X-ray.</div>', unsafe_allow_html=True)

with heat_col:
    with st.container(border=True, key="heat_card"):
        show_card_header("Visual explanation", f"Grad-CAM · {config.DISPLAY_NAMES.get(finding, finding.replace('_', ' '))} · model score {scores[finding]:.3f}", "Grad-CAM")
        st.image(heat_overlay, use_container_width=True)
        if heat_error:
            st.warning(f"Grad-CAM could not be generated for this finding: {heat_error}")
        elif not heat_signal:
            st.caption("No strong positive region was found for this finding. The original grayscale image is shown; no artificial heatmap is added.")
        else:
            st.download_button("Download heatmap PNG", png_bytes(heat_overlay), file_name=f"gradcam_{finding.lower().replace(' ', '_')}.png", mime="image/png")

st.markdown('<div class="footnote"><span><b>ChestAI</b> · Research &amp; educational prototype</span><span>Not a medical diagnosis · Consult a qualified professional</span></div>', unsafe_allow_html=True)
