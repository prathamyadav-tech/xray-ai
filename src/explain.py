"""Grounded, non-diagnostic explanations for model output scores."""
from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def api_key() -> str | None:
    """Read an optional key from Streamlit secrets or the environment."""
    try:
        import streamlit as st

        key = st.secrets.get("GROQ_API_KEY")
        if key:
            return str(key).strip()
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "").strip() or None


def local_explanation(
    scores: dict[str, float], finding: str, heatmap_has_signal: bool, language: str = "English"
) -> str:
    """Provide a useful explanation without sending data to an external service."""
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    selected_score = scores[finding]
    top_name, top_score = ranked[0]
    if language == "Hindi":
        hindi_names = {
            "Atelectasis": "फेफड़े का हिस्सा सिकुड़ना",
            "Consolidation": "फेफड़े का घना या भरा हुआ हिस्सा",
            "Infiltration": "फेफड़े में असामान्य धुंधलापन",
            "Edema": "फेफड़ों में तरल या सूजन",
            "Emphysema": "फेफड़ों की हवा की थैलियों को नुकसान",
            "Fibrosis": "फेफड़ों में जख्म या सख्ती",
            "Pleural_Thickening": "फेफड़े की बाहरी परत का मोटा होना",
            "Nodule": "फेफड़े में छोटी गांठ",
            "Mass": "फेफड़े में बड़ी गांठ",
            "Hernia": "हर्निया",
            "Lung Lesion": "फेफड़े में असामान्य हिस्सा",
            "Fracture": "हड्डी में दरार या टूटना",
            "Lung Opacity": "एक्स-रे में फेफड़े का धुंधला हिस्सा",
            "Enlarged Cardiomediastinum": "दिल या छाती के बीच का हिस्सा बड़ा दिखना",
            "Pneumonia": "निमोनिया",
            "Cardiomegaly": "दिल का आकार बढ़ा हुआ",
            "Effusion": "फेफड़ों के आसपास तरल",
            "Pneumothorax": "फेफड़े के आसपास हवा",
        }
        selected_name = hindi_names.get(finding, finding)
        top_hindi_name = hindi_names.get(top_name, top_name)
        if finding == top_name:
            comparison = f"दिखाए गए निष्कर्षों में मॉडल ने {selected_name} को सबसे ऊँचा स्कोर दिया ({top_score:.2f})।"
        else:
            comparison = (
                f"{selected_name} का मॉडल स्कोर {selected_score:.2f} है। "
                f"दिखाए गए निष्कर्षों में {top_hindi_name} का स्कोर सबसे ऊँचा है ({top_score:.2f})।"
            )
        heatmap_note = (
            "Grad-CAM नक्शे में रंगीन हिस्से दिखाते हैं कि मॉडल ने किन जगहों पर ध्यान दिया; इससे बीमारी साबित नहीं होती।"
            if heatmap_has_signal
            else "Grad-CAM नक्शे में इस नतीजे के लिए कोई साफ़ असर वाला हिस्सा नहीं दिखा। ऐसा हो सकता है।"
        )
        return (
            f"{comparison} यह केवल मॉडल का स्कोर है—बीमारी की पुष्टि या प्रतिशत संभावना नहीं। "
            f"{heatmap_note} एक्स-रे को डॉक्टर से समझें।"
        )

    if finding == top_name:
        comparison = f"{finding} has the highest model score among the findings displayed ({top_score:.2f})."
    else:
        comparison = (
            f"{finding} has a model score of {selected_score:.2f}; "
            f"{top_name} is highest among the findings displayed ({top_score:.2f})."
        )
    heatmap_note = (
        "The Grad-CAM map contains highlighted regions, which indicate areas that influenced this model output."
        if heatmap_has_signal
        else "Grad-CAM did not identify a strong positive region for this output; an empty map can occur."
    )
    return (
        f"{comparison} These values are model scores, not calibrated probabilities and do not confirm "
        f"whether a condition is present. {heatmap_note} Grad-CAM is not a medical explanation. "
        "A qualified medical professional should interpret the X-ray."
    )


def llm_explanation(
    scores: dict[str, float], finding: str, heatmap_has_signal: bool, key: str,
    language: str = "English",
) -> str:
    """Ask Groq to explain score metadata only (never an image)."""
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    language_instruction = (
        "Write in simple, everyday Hindi using Devanagari script. Explain technical terms in common Hindi. "
        if language == "Hindi"
        else "Write in clear, simple English without medical jargon. "
    )
    prompt = (
        "Explain chest X-ray AI model outputs for an educational dashboard. You are not a "
        "radiologist. Do not diagnose, infer that disease is present, recommend treatment, "
        "or overstate Grad-CAM. Treat scores as model scores, not probabilities or calibrated "
        "confidence. Mention that only these findings were compared and advise professional "
        "interpretation. Use plain language in 2-4 sentences. " + language_instruction
        + "Here is the score metadata: "
        + json.dumps(
            {
                "scores": scores,
                "selected_finding": finding,
                "selected_heatmap_has_positive_signal": heatmap_has_signal,
                "explanation_language": language,
            }
        )
    )
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Explain AI model outputs for an educational chest X-ray dashboard. "
                    "Do not diagnose, recommend treatment, describe a score as a probability, "
                    "or claim Grad-CAM proves a medical finding. " + language_instruction
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    request = Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            # Groq's edge rejects urllib's default "Python-urllib/<version>"
            # signature with Cloudflare 403/1010. Identify this app clearly.
            "User-Agent": "ChestAI/1.0 (Groq score explanation)",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=20) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        if exc.code == 403 and "1010" in detail:
            raise RuntimeError(
                "Groq's edge blocked the HTTP client signature (403/1010). "
                "This app now sends a descriptive User-Agent. Restart Streamlit and retry; "
                "if it persists, the current network or IP may be blocked by Groq."
            ) from None
        raise RuntimeError(f"Explanation service returned HTTP {exc.code}: {detail}") from None
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not reach the explanation service: {exc}") from None

    choices = result.get("choices", [])
    message = choices[0].get("message", {}) if choices else {}
    text = message.get("content", "")
    if isinstance(text, list):
        text = "\n".join(
            part.get("text", "") for part in text if isinstance(part, dict)
        )
    text = text.strip() if isinstance(text, str) else ""
    if not text:
        raise RuntimeError("The explanation service returned an empty response.")
    return text
