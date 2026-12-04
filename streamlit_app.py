"""
Triage Inteligente de Tickets de Soporte — Tienda Virtual Peruana (Prototipo ML V2.3)
Despliegue 100% gratuito en Streamlit Community Cloud (https://share.streamlit.io).

Mejoras V2.3:
- Aclaración visual explícita cuando la Capa Híbrida (Safety Override / umbral de riesgo) escala
  la prioridad operativa por encima de la probabilidad base del modelo ML (sin aparente contradicción).
- Gráficas Plotly con márgenes ampliados y automargin=True para ver leyendas y ejes completos.
- Catálogo ampliado de 8 ejemplos en Español e Inglés + opción "Otro (Simulación en vivo)".
"""

from datetime import datetime
from pathlib import Path
import re
import time

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from deep_translator import GoogleTranslator
    HAS_TRANSLATOR = True
except Exception:
    HAS_TRANSLATOR = False

# =============================================================================
# 1. CONFIGURACIÓN DE PÁGINA Y ESTILOS VISUALES
# =============================================================================
st.set_page_config(
    page_title="Triage Inteligente de Tickets — Tienda Virtual",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; padding-bottom: 2.2rem; }
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 14px 16px;
    }
    .status-pill-auto {
        display: inline-block; padding: 6px 14px; border-radius: 999px;
        background: rgba(16, 185, 129, 0.16); color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.45); font-weight: 600; font-size: 0.92rem;
    }
    .status-pill-review {
        display: inline-block; padding: 6px 14px; border-radius: 999px;
        background: rgba(245, 158, 11, 0.16); color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.45); font-weight: 600; font-size: 0.92rem;
    }
    .status-pill-override {
        display: inline-block; padding: 6px 14px; border-radius: 999px;
        background: rgba(239, 68, 68, 0.16); color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.45); font-weight: 600; font-size: 0.92rem;
        margin-left: 8px;
    }
    .info-card {
        background: rgba(255, 255, 255, 0.025);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 14px 18px;
        margin-top: 10px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# 2. CONSTANTES, REGEX PII Y CARGA DEL MODELO
# =============================================================================
BUNDLE_PATH = Path("triage_bundle_v2.joblib")
FEEDBACK_LOG_PATH = Path("feedback_monitoreo.csv")

RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_MENTION = re.compile(r"(?:\bcc\s+)?@[A-Za-z0-9_-]+", flags=re.IGNORECASE)
RE_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
RE_HEX_HASH = re.compile(r"\b[0-9a-f]{16,}\b", flags=re.IGNORECASE)
RE_CODE_BLOCK = re.compile(r"```[\s\S]*?```")
RE_WHITESPACE = re.compile(r"\s+")
RE_SPANISH_HINTS = re.compile(
    r"[áéíóúñ¿¡]|\b(el|la|los|las|de|del|que|para|por|con|sin|cuando|error en|no funciona|pago|carrito|lento|caida|usuario|cliente|tienda|cuenta)\b",
    flags=re.IGNORECASE,
)

DEFAULT_SAFETY_PATTERNS = [
    r"\bcve-\d{4}-\d+\b",
    r"\b(remote code execution|rce|sql injection|sqli|xss|csrf|arbitrary code|privilege escalation)\b",
    r"\b(data breach|credential leak|password leak|security vulnerability|critical vulnerability)\b",
    r"\b(production down|service outage|checkout down|payment gateway down|cannot checkout|cobro duplicado|caida total|fuga de datos|vulnerabilidad)\b",
]

DEFAULT_QUEUE_MAP = {
    "security": "Ciberseguridad y Pasarela de Pagos",
    "bug": "Soporte Técnico de Plataforma Web/App",
    "performance": "Infraestructura, Velocidad y Checkout",
    "usability": "Experiencia de Usuario (UX) y Catálogo",
    "feature_request": "Producto Digital y Mejoras E-commerce",
    "documentation": "Centro de Ayuda y Guías de Compra",
    "question": "Atención al Cliente y Consultas Técnicas",
    "maintenance": "Operaciones TI y Mantenimiento Continuo",
    "other": "Mesa de Ayuda General (Nivel 1)",
}

DEFAULT_SLA_MAP = {
    "high": "Crítico — Respuesta <= 1 hora (Escalamiento inmediato)",
    "medium": "Moderado — Respuesta <= 4 horas (Cola prioritaria)",
    "low": "Estándar — Respuesta <= 24 horas (Atención regular)",
}

# Catálogo ampliado: Español, Inglés y opción "Otro" para simulación en vivo
EXAMPLES = {
    "✏️ Otro (Escribir ticket personalizado para simulación)": ("", ""),
    "1. [ES] Caída de pagos + XSS (Crítico / Safety Override)": (
        "Caída total de pasarela de pagos y vulnerabilidad XSS en el carrito",
        "Varios clientes reportan que no pueden finalizar el checkout con Visa desde la IP 190.235.42.18. Hay un fallo XSS en cupones. Escribir a soporte@tienda.pe o @admin_pagos.",
    ),
    "2. [ES] Lentitud y fuga de memoria en catálogo": (
        "Carga muy lenta y fuga de memoria al filtrar productos en el catálogo",
        "Al filtrar más de 200 productos la página presenta latencia severa (>8s) y consume demasiada memoria en celulares.",
    ),
    "3. [ES] Solicitud de botón rápido Yape/Plin (Mejora UX)": (
        "Agregar modo oscuro y botón de pago rápido con QR de Yape y Plin",
        "Propuesta de nueva funcionalidad para mejorar la experiencia de compra y conversión en la tienda virtual peruana.",
    ),
    "4. [ES] Ticket ambiguo (activa Revisión Humana)": (
        "Problema general en mi cuenta",
        "Algo se ve raro desde ayer en la plataforma, por favor revisar cuando puedan.",
    ),
    "5. [EN] Checkout crash + XSS vulnerability (Safety Override)": (
        "Checkout payment gateway crash and XSS vulnerability on cart page",
        "Multiple customers report checkout down when paying with Visa card from IP 190.235.42.18. Logs show XSS vector in coupon field. Contact soporte@tienda.pe or @admin_pagos.",
    ),
    "6. [EN] Slow product search & memory leak (Performance)": (
        "Slow loading time and high memory usage on product search catalog",
        "Filtering more than 200 items causes severe latency (>8s) and browser memory leak on mobile devices.",
    ),
    "7. [EN] Webhook configuration guide (Documentation)": (
        "How to configure webhook retry intervals in documentation?",
        "I checked the README guide at https://docs.tienda.pe/webhooks but cannot find an example for retrying order status webhooks.",
    ),
    "8. [EN] Ambiguous ticket (triggers Human Review)": (
        "General issue with account",
        "Something seems strange since yesterday on the platform, please check when possible.",
    ),
}

SAMPLE_BATCH_CSV = (
    "title,body\n"
    '"Caída de pagos con Visa en checkout","Varios clientes no pueden pagar, contactar pagos@tienda.pe"\n'
    '"Lentitud extrema al filtrar catálogo","La búsqueda demora más de 10 segundos y consume mucha memoria"\n'
    '"Agregar botón rápido de Yape QR","Propuesta de nueva funcionalidad para mejorar la conversión"\n'
    '"Cómo configurar webhooks en la guía","No encuentro ejemplos en la documentación para reintentos"\n'
)


@st.cache_resource
def load_bundle():
    if BUNDLE_PATH.exists():
        return joblib.load(BUNDLE_PATH), False
    return None, True


BUNDLE, DEMO_MODE = load_bundle()
SAFETY_PATTERNS = (
    BUNDLE.get("safety_override_patterns", DEFAULT_SAFETY_PATTERNS)
    if BUNDLE
    else DEFAULT_SAFETY_PATTERNS
)
SAFETY_REGEX = re.compile("|".join(SAFETY_PATTERNS), flags=re.IGNORECASE)

if "metrics" not in st.session_state:
    st.session_state.metrics = {
        "total": 0,
        "auto": 0,
        "review": 0,
        "overrides": 0,
        "latencies_ms": [],
    }
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "history" not in st.session_state:
    st.session_state.history = []


# =============================================================================
# 3. LIMPIEZA PII, TRADUCCIÓN ES->EN, EXPLICABILIDAD PLOTLY E INFERENCIA
# =============================================================================
def clean_and_anonymize_text(title: str, body: str) -> tuple[str, str, list[str]]:
    raw = f"{(title or '').strip()}. {(body or '').strip()}".strip()
    redacted = []
    if RE_EMAIL.search(raw):
        redacted.append("correo electrónico")
    if RE_IP.search(raw):
        redacted.append("dirección IP")
    if RE_MENTION.search(raw):
        redacted.append("mención @usuario")
    if RE_URL.search(raw):
        redacted.append("URL externa")
    if RE_HEX_HASH.search(raw):
        redacted.append("token/hash")

    text = RE_CODE_BLOCK.sub(" [code_block] ", raw)
    text = RE_EMAIL.sub(" [email] ", text)
    text = RE_URL.sub(" [url] ", text)
    text = RE_MENTION.sub(" ", text)
    text = RE_IP.sub(" [ip_addr] ", text)
    text = RE_HEX_HASH.sub(" [token_hash] ", text)
    text = RE_WHITESPACE.sub(" ", text).strip()
    return raw, text, redacted


def translate_if_spanish(clean_text: str, enable_translation: bool) -> tuple[str, bool]:
    if not enable_translation or not HAS_TRANSLATOR or not clean_text:
        return clean_text, False
    if not RE_SPANISH_HINTS.search(clean_text):
        return clean_text, False
    try:
        translated = GoogleTranslator(source="auto", target="en").translate(clean_text[:1500])
        if translated and translated.strip():
            return translated.strip(), True
    except Exception:
        pass
    return clean_text, False


def build_plotly_explanation(clean_text: str, lr_pipeline, target_class: str, title_plot: str):
    """Gráfica Plotly con fondo diferenciado, etiquetas en barra y leyendas 100% visibles."""
    fig = go.Figure()
    card_bg = "#131b2e"
    plot_bg = "#1a243b"

    if lr_pipeline is None:
        fig.add_annotation(
            text="Sube triage_bundle_v2.joblib para activar explicabilidad en vivo",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=13, color="#cbd5e1"),
        )
        fig.update_layout(
            height=380, paper_bgcolor=card_bg, plot_bgcolor=plot_bg,
            xaxis=dict(visible=False), yaxis=dict(visible=False),
        )
        return fig

    vec = lr_pipeline.named_steps["tfidf"]
    clf = lr_pipeline.named_steps["clf"]
    classes = list(clf.classes_)
    if target_class not in classes:
        return fig

    cls_idx = classes.index(target_class)
    x_vec = vec.transform([clean_text])
    coefs = clf.coef_[cls_idx] if clf.coef_.shape[0] > 1 else clf.coef_[0]
    feature_names = np.array(vec.get_feature_names_out())

    nz_indices = x_vec.nonzero()[1]
    if len(nz_indices) == 0:
        fig.add_annotation(
            text="Sin términos coincidentes en el vocabulario TF-IDF",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=13, color="#cbd5e1"),
        )
        fig.update_layout(
            height=380, paper_bgcolor=card_bg, plot_bgcolor=plot_bg,
            xaxis=dict(visible=False), yaxis=dict(visible=False),
        )
        return fig

    contribs = x_vec.data * coefs[nz_indices]
    terms = feature_names[nz_indices]
    order = np.argsort(np.abs(contribs))[-10:]
    top_terms = terms[order]
    top_vals = contribs[order]
    colors = ["#14b8a6" if v >= 0 else "#f43f5e" for v in top_vals]
    labels = [f"{v:+.3f}" for v in top_vals]

    max_abs = float(np.max(np.abs(top_vals))) if len(top_vals) else 0.1
    pad = max_abs * 0.34
    x_min = min(0.0, float(np.min(top_vals))) - (pad if float(np.min(top_vals)) < 0 else max_abs * 0.08)
    x_max = max(0.0, float(np.max(top_vals))) + (pad if float(np.max(top_vals)) > 0 else max_abs * 0.08)

    fig.add_trace(
        go.Bar(
            x=top_vals,
            y=top_terms,
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.18)", width=0.8)),
            text=labels,
            textposition="outside",
            textfont=dict(size=11.5, color="#e2e8f0"),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Contribución exacta: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.4, line_color="#94a3b8")
    fig.update_layout(
        title=dict(text=title_plot, font=dict(size=14.5, color="#f8fafc"), x=0.03, y=0.96),
        xaxis_title="Contribución local (+ favorece / − penaliza la clase)",
        yaxis_title="",
        height=410,
        margin=dict(l=24, r=42, t=54, b=66),
        paper_bgcolor=card_bg,
        plot_bgcolor=plot_bg,
        font=dict(color="#e2e8f0"),
        xaxis=dict(
            range=[x_min, x_max],
            automargin=True,
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.26)",
            gridwidth=1,
            zeroline=False,
            title_standoff=14,
            tickfont=dict(color="#cbd5e1", size=11),
            title_font=dict(color="#cbd5e1", size=12),
        ),
        yaxis=dict(
            automargin=True,
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.10)",
            tickfont=dict(color="#f1f5f9", size=11.5),
        ),
    )
    return fig


def predict_ticket(title: str, body: str, auto_translate: bool = True) -> dict:
    t0 = time.perf_counter()
    raw_text, clean_text, redacted = clean_and_anonymize_text(title, body)
    model_text, was_translated = translate_if_spanish(clean_text, auto_translate)
    override_triggered = bool(SAFETY_REGEX.search(clean_text) or SAFETY_REGEX.search(model_text))

    if DEMO_MODE:
        lower = model_text.lower()
        if any(k in lower for k in ["xss", "sql", "security", "cve", "password", "breach"]):
            topic_pred, topic_probs = "security", {"security": 0.78, "bug": 0.14, "other": 0.08}
        elif any(k in lower for k in ["slow", "latency", "memory", "timeout", "lento"]):
            topic_pred, topic_probs = "performance", {"performance": 0.72, "bug": 0.18, "other": 0.10}
        elif any(k in lower for k in ["crash", "error", "bug", "fail", "checkout", "payment"]):
            topic_pred, topic_probs = "bug", {"bug": 0.76, "performance": 0.14, "other": 0.10}
        else:
            topic_pred, topic_probs = "feature_request", {"feature_request": 0.55, "question": 0.25, "other": 0.20}

        ml_priority_pred = "medium"
        priority_pred = "high" if override_triggered else "medium"
        priority_probs = (
            {"high": 0.85, "medium": 0.10, "low": 0.05}
            if override_triggered
            else {"low": 0.35, "medium": 0.50, "high": 0.15}
        )
        needs_review = max(topic_probs.values()) < 0.60
        override_note = "Safety Override activado (modo demo)" if override_triggered else "Ninguno"
        escalated_by_hybrid = override_triggered
        queue_name = DEFAULT_QUEUE_MAP.get(topic_pred, "Mesa de Ayuda General")
        sla_text = DEFAULT_SLA_MAP.get(priority_pred, "")
    else:
        t_model = BUNDLE["topic_model"]
        p_model = BUNDLE["priority_model"]

        t_proba_arr = t_model.predict_proba([model_text])[0]
        t_classes = list(t_model.classes_)
        t_idx = int(np.argmax(t_proba_arr))
        topic_pred = str(t_classes[t_idx])
        topic_conf = float(t_proba_arr[t_idx])
        topic_probs = {str(c): float(p) for c, p in zip(t_classes, t_proba_arr)}

        p_proba_arr = p_model.predict_proba([model_text])[0]
        p_classes = list(p_model.classes_)
        p_idx = int(np.argmax(p_proba_arr))
        ml_priority_pred = str(p_classes[p_idx])
        priority_pred = ml_priority_pred
        priority_conf = float(p_proba_arr[p_idx])
        priority_probs = {str(c): float(p) for c, p in zip(p_classes, p_proba_arr)}

        high_prob = priority_probs.get("high", 0.0)
        override_note = "Ninguno"
        escalated_by_hybrid = False
        if override_triggered:
            priority_pred = "high"
            escalated_by_hybrid = (ml_priority_pred != "high")
            override_note = "Safety Override activado (incidente crítico de seguridad/pagos)"
        elif high_prob >= float(BUNDLE.get("priority_high_threshold", 0.08)):
            priority_pred = "high"
            escalated_by_hybrid = (ml_priority_pred != "high")
            override_note = (
                f"Umbral orientado a riesgo (P(high)={high_prob:.1%} >= "
                f"{BUNDLE['priority_high_threshold']:.1%})"
            )

        needs_review = (
            topic_conf < float(BUNDLE.get("topic_abstention_threshold", 0.41))
            or (
                priority_conf < float(BUNDLE.get("priority_abstention_threshold", 0.87))
                and override_note == "Ninguno"
            )
        )
        queue_name = BUNDLE.get("ecommerce_queue_map", DEFAULT_QUEUE_MAP).get(
            topic_pred, "Mesa de Ayuda General"
        )
        sla_text = BUNDLE.get("sla_by_priority", DEFAULT_SLA_MAP).get(priority_pred, "")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "title": title,
        "raw_text": raw_text,
        "clean_text": clean_text,
        "model_text": model_text,
        "was_translated": was_translated,
        "redacted": redacted,
        "topic": topic_pred,
        "topic_probs": topic_probs,
        "ml_priority": ml_priority_pred,
        "priority": priority_pred,
        "priority_probs": priority_probs,
        "escalated_by_hybrid": escalated_by_hybrid,
        "queue": queue_name,
        "sla": sla_text,
        "needs_review": needs_review,
        "override_triggered": override_triggered,
        "override_note": override_note,
        "latency_ms": latency_ms,
    }


def record_metric(res: dict):
    st.session_state.metrics["total"] += 1
    st.session_state.metrics["latencies_ms"].append(res["latency_ms"])
    if res["needs_review"]:
        st.session_state.metrics["review"] += 1
    else:
        st.session_state.metrics["auto"] += 1
    if res["override_triggered"]:
        st.session_state.metrics["overrides"] += 1
    st.session_state.history.insert(
        0,
        {
            "Hora": res["timestamp"],
            "Ticket (anonimizado)": res["clean_text"][:75] + ("..." if len(res["clean_text"]) > 75 else ""),
            "Idioma": "ES→EN" if res["was_translated"] else "EN/Orig",
            "Categoría": res["topic"],
            "Cola E-commerce": res["queue"],
            "Prioridad": res["priority"].upper(),
            "Decisión": "Revisión Humana" if res["needs_review"] else "Automático",
            "Latencia (ms)": res["latency_ms"],
        },
    )


# =============================================================================
# 4. CABECERA E INTERFAZ PRINCIPAL (4 PESTAÑAS)
# =============================================================================
st.title("🎫 Triage Inteligente de Tickets — Tienda Virtual Peruana")
st.caption(
    "Prototipo de transferencia basado en ML calibrado (`victor-betus/github-issues-dataset`) · "
    "Soporte bilingüe ES→EN · Anonimización PII (Ley N° 29733 / GDPR) · Safety Override · Explicabilidad Plotly"
)

if DEMO_MODE:
    st.warning(
        "**Modo Demo activo:** no se encontró `triage_bundle_v2.joblib` en el repositorio. "
        "Sube el archivo generado por Colab para activar los modelos calibrados reales."
    )

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Triaje en Vivo y Explicabilidad",
    "2. Triaje por Lote (CSV)",
    "3. Revisión Humana y Monitoreo",
    "4. Ficha Técnica y Ética (Model Card)",
])

# -----------------------------------------------------------------------------
# PESTAÑA 1: TRIAJE INDIVIDUAL EN VIVO + EXPLICABILIDAD PLOTLY + PII ANTES/DESPUÉS
# -----------------------------------------------------------------------------
with tab1:
    col_in, col_out = st.columns([5, 7], gap="large")

    with col_in:
        selected_ex = st.selectbox("Cargar ticket de ejemplo o simular uno propio:", list(EXAMPLES.keys()))
        default_title, default_body = EXAMPLES[selected_ex]
        is_custom = selected_ex.startswith("✏️")
        if is_custom:
            st.caption("Modo simulación libre: escribe abajo cualquier ticket real en español o inglés.")

        title_in = st.text_input(
            "Título del ticket (español o inglés)",
            value=default_title,
            placeholder="Ej: Error 500 al pagar con tarjeta Visa en el checkout",
        )
        body_in = st.text_area(
            "Descripción del ticket",
            value=default_body,
            height=165,
            placeholder="Describe el problema técnico, error, síntomas o solicitud del cliente...",
        )
        auto_translate = st.checkbox(
            "🌐 Traducir automáticamente tickets en español al idioma del modelo (ES → EN)",
            value=True,
            help="El modelo base fue entrenado en inglés (GitHub Issues). Al activar esta opción, el texto ya anonimizado se traduce al inglés antes de vectorizar.",
        )
        analyze_btn = st.button("Analizar y Clasificar Ticket", type="primary", use_container_width=True)

        if analyze_btn:
            if not title_in.strip() and not body_in.strip():
                st.error("Ingresa al menos un título o una descripción.")
            else:
                res = predict_ticket(title_in, body_in, auto_translate=auto_translate)
                st.session_state.last_result = res
                record_metric(res)

    with col_out:
        res = st.session_state.last_result
        if res is None:
            st.info("Selecciona un ejemplo (ES/EN) o elige **✏️ Otro** para escribir tu propio ticket y pulsa **Analizar y Clasificar Ticket**.")
        else:
            pill = (
                '<span class="status-pill-review">🟡 DERIVAR A REVISIÓN HUMANA (Abstención)</span>'
                if res["needs_review"]
                else '<span class="status-pill-auto">🟢 ENRUTAMIENTO AUTOMÁTICO</span>'
            )
            override_pill = (
                '<span class="status-pill-override">🛡️ SAFETY OVERRIDE ACTIVO</span>'
                if res["override_triggered"]
                else ""
            )
            st.markdown(f"{pill}{override_pill}", unsafe_allow_html=True)
            st.write("")

            m1, m2, m3 = st.columns(3)
            m1.metric("Categoría (topic)", res["topic"])
            prio_delta = f"Escalado desde {res['ml_priority'].upper()}" if res["escalated_by_hybrid"] else None
            m2.metric("Prioridad Operativa", res["priority"].upper(), delta=prio_delta, delta_color="inverse" if prio_delta else "off")
            m3.metric("Latencia", f"{res['latency_ms']} ms")

            pii_txt = ", ".join(res["redacted"]) if res["redacted"] else "Sin datos personales detectados"
            lang_txt = "Español detectado → traducido a inglés tras anonimizar PII" if res["was_translated"] else "Texto original procesado directamente"
            st.markdown(
                f"""
                <div class="info-card">
                    <b>Cola Tienda Virtual:</b> {res['queue']}<br>
                    <b>SLA sugerido:</b> {res['sla']}<br>
                    <b>Capa híbrida / Riesgo:</b> {res['override_note']}<br>
                    <b>Privacidad (Ley N° 29733):</b> {pii_txt}<br>
                    <b>Puente lingüístico:</b> {lang_txt}
                </div>
                """,
                unsafe_allow_html=True,
            )

            c_p1, c_p2 = st.columns(2)
            with c_p1:
                st.markdown("**Probabilidades calibradas (ML) — Categoría (Top 4)**")
                top_t = sorted(res["topic_probs"].items(), key=lambda x: x[1], reverse=True)[:4]
                for cls_name, prob in top_t:
                    st.progress(min(max(prob, 0.0), 1.0), text=f"{cls_name}: {prob:.1%}")
            with c_p2:
                st.markdown("**Probabilidades base del modelo ML — Prioridad**")
                for cls_name in ["high", "medium", "low"]:
                    prob = res["priority_probs"].get(cls_name, 0.0)
                    st.progress(min(max(prob, 0.0), 1.0), text=f"{cls_name.upper()}: {prob:.1%}")
                if res["escalated_by_hybrid"]:
                    st.caption(
                        f"⚡ *Nota:* El modelo ML base estimó **{res['ml_priority'].upper()}** por el desbalanceo histórico (89.4% LOW), "
                        f"pero la **Capa Híbrida** escaló la prioridad operativa final a **{res['priority'].upper()}**."
                    )

            with st.expander("🔒 Ver pipeline de texto: Original → Anonimizado (PII) → Entrada del Modelo"):
                p_col1, p_col2 = st.columns(2)
                with p_col1:
                    st.caption("1. Texto original ingresado")
                    st.code(res["raw_text"], language="text")
                with p_col2:
                    st.caption("2. Texto anonimizado y listo para el modelo")
                    st.code(res["model_text"], language="text")

    if st.session_state.last_result is not None:
        st.subheader("Explicabilidad Local Interactiva (Contribución de Términos)")
        res = st.session_state.last_result
        e1, e2 = st.columns(2)
        with e1:
            fig_t = build_plotly_explanation(
                res["model_text"],
                None if DEMO_MODE else BUNDLE.get("topic_explainer_lr"),
                res["topic"],
                f"Categoría predicha: {res['topic']}",
            )
            st.plotly_chart(fig_t, use_container_width=True)
        with e2:
            fig_p = build_plotly_explanation(
                res["model_text"],
                None if DEMO_MODE else BUNDLE.get("priority_explainer_lr"),
                res["priority"],
                f"Prioridad evaluada: {res['priority'].upper()}",
            )
            st.plotly_chart(fig_p, use_container_width=True)

# -----------------------------------------------------------------------------
# PESTAÑA 2: TRIAJE POR LOTE (CSV)
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("Clasificación Masiva de Tickets (Lote CSV)")
    st.write(
        "Sube un archivo CSV con columnas `title` y `body` (en español o inglés) para clasificar múltiples tickets, "
        "aplicar anonimización PII automáticamente y descargar la tabla enrutada."
    )
    st.download_button(
        "📥 Descargar plantilla CSV de ejemplo (4 tickets en español)",
        data=SAMPLE_BATCH_CSV.encode("utf-8"),
        file_name="plantilla_tickets_ejemplo.csv",
        mime="text/csv",
    )

    uploaded_csv = st.file_uploader("Subir archivo CSV de tickets", type=["csv"])
    if uploaded_csv is not None:
        df_in = pd.read_csv(uploaded_csv)
        if not {"title", "body"}.issubset(set(df_in.columns)):
            st.error("El archivo CSV debe contener al menos las columnas `title` y `body`.")
        else:
            t_start = time.perf_counter()
            rows_out = []
            for _, row in df_in.iterrows():
                r = predict_ticket(str(row.get("title", "")), str(row.get("body", "")), auto_translate=True)
                rows_out.append({
                    "ticket_anonimizado": r["clean_text"][:100],
                    "idioma": "ES→EN" if r["was_translated"] else "EN/Orig",
                    "topic": r["topic"],
                    "cola_ecommerce": r["queue"],
                    "priority": r["priority"].upper(),
                    "decision": "REVISIÓN HUMANA" if r["needs_review"] else "AUTOMÁTICO",
                    "safety_override": "SÍ" if r["override_triggered"] else "NO",
                    "latencia_ms": r["latency_ms"],
                })
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            df_out = pd.DataFrame(rows_out)
            st.success(f"✅ {len(df_out)} tickets clasificados en {total_ms} ms totales.")
            st.dataframe(df_out, use_container_width=True, hide_index=True)
            st.download_button(
                "📤 Descargar resultados clasificados (CSV)",
                data=df_out.to_csv(index=False).encode("utf-8"),
                file_name="tickets_clasificados_triage.csv",
                mime="text/csv",
            )

# -----------------------------------------------------------------------------
# PESTAÑA 3: REVISIÓN HUMANA, HISTORIAL DE SESIÓN Y MONITOREO DE DRIFT
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("Monitoreo Operativo en Vivo (Sesión Actual)")
    m = st.session_state.metrics
    total = m["total"]
    auto_pct = (m["auto"] / total * 100) if total else 0.0
    rev_pct = (m["review"] / total * 100) if total else 0.0
    med_lat = float(np.median(m["latencies_ms"])) if m["latencies_ms"] else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tickets procesados", total)
    k2.metric("Enrutamiento automático", f"{auto_pct:.1f}%")
    k3.metric("Revisión humana", f"{rev_pct:.1f}%")
    k4.metric("Latencia mediana", f"{med_lat:.2f} ms")

    if st.session_state.history:
        st.markdown("**Historial reciente de la sesión**")
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)

    st.subheader("Registro de Feedback Humano (Control de Concept Drift)")
    st.write(
        "Cuando un agente revisa un ticket derivado o corrige una predicción, el texto se anonimiza "
        "y se guarda para monitorear degradación (*drift*) y alimentar futuros reentrenamientos."
    )

    last_res = st.session_state.last_result
    with st.form("feedback_form"):
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            true_topic = st.selectbox(
                "Categoría real validada por el agente",
                list(DEFAULT_QUEUE_MAP.keys()),
                index=list(DEFAULT_QUEUE_MAP.keys()).index(last_res["topic"])
                if last_res and last_res["topic"] in DEFAULT_QUEUE_MAP
                else 1,
            )
        with f_col2:
            true_priority = st.selectbox(
                "Prioridad real validada por el agente",
                ["low", "medium", "high"],
                index=["low", "medium", "high"].index(last_res["priority"])
                if last_res and last_res["priority"] in ["low", "medium", "high"]
                else 1,
            )
        comment = st.text_input("Observación opcional del agente", placeholder="Ej: Incidente en pasarela de pagos durante campaña")
        submitted = st.form_submit_button("Guardar Feedback Humano", type="primary")

        if submitted:
            _, clean_title, _ = clean_and_anonymize_text(last_res["title"] if last_res else "Ticket manual", "")
            pred_t = last_res["topic"] if last_res else "N/A"
            pred_p = last_res["priority"] if last_res else "N/A"
            row = {
                "timestamp_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                "ticket_title_anonymized": clean_title[:160],
                "pred_topic": pred_t,
                "true_topic": true_topic,
                "pred_priority": pred_p,
                "true_priority": true_priority,
                "topic_match": int(pred_t == true_topic),
                "priority_match": int(pred_p == true_priority),
                "agent_comment": comment.strip()[:200],
            }
            df_row = pd.DataFrame([row])
            df_row.to_csv(FEEDBACK_LOG_PATH, mode="a", header=not FEEDBACK_LOG_PATH.exists(), index=False)
            st.success("✅ Feedback anonimizado guardado correctamente.")

    if FEEDBACK_LOG_PATH.exists():
        df_fb = pd.read_csv(FEEDBACK_LOG_PATH)
        st.dataframe(df_fb.tail(15), use_container_width=True, hide_index=True)
        st.download_button(
            "Descargar log completo de feedback (CSV)",
            data=df_fb.to_csv(index=False).encode("utf-8"),
            file_name="feedback_monitoreo.csv",
            mime="text/csv",
        )

# -----------------------------------------------------------------------------
# PESTAÑA 4: FICHA TÉCNICA, ÉTICA Y MÉTRICAS EN TABLAS LIMPIAS (MODEL CARD)
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("Arquitectura de Despliegue y Controles Éticos")
    st.markdown(
        """- **Plataforma de despliegue:** Streamlit Community Cloud (100% gratuito, conectado vía CI/CD automático a GitHub).
- **Adaptación bilingüe (Tienda Virtual Peruana):** Los tickets en español pasan primero por anonimización PII (nunca se envían correos, IPs ni usuarios a traductores externos) y luego por un puente ligero ES→EN para aprovechar el vocabulario técnico del modelo entrenado sobre `victor-betus/github-issues-dataset`.
- **Privacidad desde el diseño (Ley N° 29733 — Perú y GDPR):** correos electrónicos, IPs, URLs, tokens y menciones `@usuario` se reemplazan por marcadores anónimos antes de la inferencia y antes de guardarse en el log de feedback.
- **Supervisión humana (*Human-in-the-Loop*):** cualquier ticket cuya probabilidad calibrada caiga por debajo del umbral de abstención se deriva automáticamente a un agente humano."""
    )

    if not DEMO_MODE and "metrics_summary" in BUNDLE:
        ms = BUNDLE["metrics_summary"]
        st.subheader("Resumen Ejecutivo de Métricas en Prueba (Test = 3,750 tickets)")

        for task_key, label_es in [("topic", "Categoría Técnica (topic — 9 clases)"), ("priority", "Prioridad (priority — 3 clases)")]:
            if task_key not in ms:
                continue
            tm = ms[task_key]
            std = tm["test_metrics_standard"]
            st.markdown(f"#### {label_es} · Ganador: `{tm['winner_model']}`")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Accuracy (Test)", f"{std['accuracy']:.2%}")
            c2.metric("ROC-AUC Macro", f"{std.get('roc_auc_macro', 0):.4f}")
            c3.metric("Brier Score", f"{std.get('brier_score_macro', 0):.4f}")
            c4.metric("Acc. Automática", f"{tm['accuracy_auto_only']:.2%}", f"{tm['auto_coverage_pct']}% cob.")
            c5.metric("Latencia Mediana", f"{tm['latency_median_ms']} ms")

            if task_key == "priority" and "test_metrics_hybrid" in tm:
                hyb = tm["test_metrics_hybrid"]
                st.info(
                    f"**Efecto de la Capa Híbrida (Umbral de riesgo `{tm.get('high_risk_threshold')}` + Safety Override):** "
                    f"Recall(`high`) subió de **{std.get('recall_high', 0):.1%}** a **{hyb.get('recall_high', 0):.1%}** "
                    f"y F1-Macro de **{std['f1_macro']:.4f}** a **{hyb['f1_macro']:.4f}**."
                )

            rep = tm.get("classification_report_dict", {})
            rows_cls = []
            for cls_name in tm.get("classes", []):
                if cls_name in rep:
                    r_cls = rep[cls_name]
                    rows_cls.append({
                        "Clase": cls_name,
                        "Precision": round(r_cls["precision"], 4),
                        "Recall": round(r_cls["recall"], 4),
                        "F1-Score": round(r_cls["f1-score"], 4),
                        "Soporte": int(r_cls["support"]),
                    })
            if rows_cls:
                st.dataframe(pd.DataFrame(rows_cls), use_container_width=True, hide_index=True)

        with st.expander("🔍 Ver metadatos técnicos completos en JSON (Avanzado)"):
            st.json(ms)
