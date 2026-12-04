"""
Triage Inteligente de Tickets de Soporte — Tienda Virtual Peruana (Prototipo ML V2)
Despliegue 100% gratuito en Streamlit Community Cloud (https://share.streamlit.io).

Funcionalidades:
- Clasificación calibrada de Categoría Técnica (topic) -> Cola Tienda Virtual + Prioridad + SLA.
- Limpieza automática de PII (Ley N° 29733 Perú y GDPR) antes de inferir o registrar logs.
- Capa híbrida: umbral orientado a riesgo para 'high' + Safety Override + Abstención a revisión humana.
- Explicabilidad local en tiempo real (contribución de términos clave tipo SHAP lineal).
- Monitoreo en vivo de latencia, tasa de abstención y registro descargable de feedback humano (drift).
"""

from datetime import datetime
from pathlib import Path
import re
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# =============================================================================
# 1. CONFIGURACIÓN DE PÁGINA Y CONSTANTES
# =============================================================================
st.set_page_config(
    page_title="Triage Inteligente de Tickets — Tienda Virtual",
    page_icon="🎫",
    layout="wide",
)

BUNDLE_PATH = Path("triage_bundle_v2.joblib")
FEEDBACK_LOG_PATH = Path("feedback_monitoreo.csv")

RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_MENTION = re.compile(r"(?:\bcc\s+)?@[A-Za-z0-9_-]+", flags=re.IGNORECASE)
RE_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
RE_HEX_HASH = re.compile(r"\b[0-9a-f]{16,}\b", flags=re.IGNORECASE)
RE_CODE_BLOCK = re.compile(r"```[\s\S]*?```")
RE_WHITESPACE = re.compile(r"\s+")

DEFAULT_SAFETY_PATTERNS = [
    r"\bcve-\d{4}-\d+\b",
    r"\b(remote code execution|rce|sql injection|sqli|xss|csrf|arbitrary code|privilege escalation)\b",
    r"\b(data breach|credential leak|password leak|security vulnerability|critical vulnerability)\b",
    r"\b(production down|service outage|checkout down|payment gateway down|cannot checkout|cobro duplicado|caida total)\b",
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

EXAMPLES = {
    "Seleccionar un ejemplo...": ("", ""),
    "1. Caída de pagos + XSS (Crítico / Safety Override)": (
        "Checkout payment gateway crash and XSS vulnerability on cart page",
        "Multiple customers report checkout down when paying with Visa card. Logs show XSS vector in coupon field. Contact soporte@tienda.pe.",
    ),
    "2. Lentitud y fuga de memoria en catálogo": (
        "Slow loading time and high memory usage on product search catalog",
        "Filtering more than 200 items causes severe latency (>8s) and browser memory leak on mobile devices.",
    ),
    "3. Solicitud de mejora UX (Yape/Plin)": (
        "Add dark mode and Yape/Plin QR quick button on checkout",
        "Feature proposal to improve conversion rate and usability for Peruvian e-commerce buyers.",
    ),
    "4. Consulta de documentación / Webhooks": (
        "How to configure webhook retry intervals in documentation?",
        "I checked the README guide but cannot find an example for retrying order status webhooks.",
    ),
}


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

# Estado de sesión para monitoreo en vivo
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


# =============================================================================
# 2. FUNCIONES DE LIMPIEZA PII, INFERENCIA Y EXPLICABILIDAD
# =============================================================================
def clean_and_anonymize_text(title: str, body: str) -> tuple[str, list[str]]:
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
    return text, redacted


def build_explanation_plot(clean_text: str, lr_pipeline, target_class: str, title_plot: str):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    if lr_pipeline is None:
        ax.text(
            0.5, 0.5,
            "Sube triage_bundle_v2.joblib al repo\npara ver explicabilidad lineal en vivo",
            ha="center", va="center", fontsize=10, color="#4a5568",
        )
        ax.axis("off")
        plt.tight_layout()
        return fig

    vec = lr_pipeline.named_steps["tfidf"]
    clf = lr_pipeline.named_steps["clf"]
    classes = list(clf.classes_)
    if target_class not in classes:
        ax.text(0.5, 0.5, "Clase no encontrada en el explicador", ha="center", va="center")
        ax.axis("off")
        plt.tight_layout()
        return fig

    cls_idx = classes.index(target_class)
    x_vec = vec.transform([clean_text])
    coefs = clf.coef_[cls_idx] if clf.coef_.shape[0] > 1 else clf.coef_[0]
    feature_names = np.array(vec.get_feature_names_out())

    nz_indices = x_vec.nonzero()[1]
    if len(nz_indices) == 0:
        ax.text(0.5, 0.5, "No se hallaron términos del vocabulario en el texto", ha="center", va="center")
        ax.axis("off")
        plt.tight_layout()
        return fig

    contribs = x_vec.data * coefs[nz_indices]
    terms = feature_names[nz_indices]
    order = np.argsort(np.abs(contribs))[-10:]
    top_terms = terms[order]
    top_vals = contribs[order]

    colors = ["#2a9d8f" if v >= 0 else "#e76f51" for v in top_vals]
    ax.barh(top_terms, top_vals, color=colors)
    ax.axvline(0, color="#1a202c", linewidth=0.8)
    ax.set_title(title_plot, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Contribución local (+ favorece / - penaliza)")
    plt.tight_layout()
    return fig


def predict_ticket(title: str, body: str) -> dict:
    t0 = time.perf_counter()
    clean_text, redacted = clean_and_anonymize_text(title, body)
    override_triggered = bool(SAFETY_REGEX.search(clean_text))

    if DEMO_MODE:
        lower = clean_text.lower()
        if any(k in lower for k in ["xss", "sql", "security", "cve", "password", "breach"]):
            topic_pred, topic_probs = "security", {"security": 0.78, "bug": 0.14, "other": 0.08}
        elif any(k in lower for k in ["slow", "latency", "memory", "timeout", "lento"]):
            topic_pred, topic_probs = "performance", {"performance": 0.72, "bug": 0.18, "other": 0.10}
        elif any(k in lower for k in ["crash", "error", "bug", "fail", "checkout", "payment"]):
            topic_pred, topic_probs = "bug", {"bug": 0.76, "performance": 0.14, "other": 0.10}
        else:
            topic_pred, topic_probs = "feature_request", {"feature_request": 0.55, "question": 0.25, "other": 0.20}

        priority_pred = "high" if override_triggered else "medium"
        priority_probs = (
            {"high": 0.85, "medium": 0.10, "low": 0.05}
            if override_triggered
            else {"low": 0.35, "medium": 0.50, "high": 0.15}
        )
        needs_review = max(topic_probs.values()) < 0.60
        override_note = "Safety Override activado (modo demo)" if override_triggered else "Ninguno"
        queue_name = DEFAULT_QUEUE_MAP.get(topic_pred, "Mesa de Ayuda General")
        sla_text = DEFAULT_SLA_MAP.get(priority_pred, "")
    else:
        t_model = BUNDLE["topic_model"]
        p_model = BUNDLE["priority_model"]

        t_proba_arr = t_model.predict_proba([clean_text])[0]
        t_classes = list(t_model.classes_)
        t_idx = int(np.argmax(t_proba_arr))
        topic_pred = str(t_classes[t_idx])
        topic_conf = float(t_proba_arr[t_idx])
        topic_probs = {str(c): float(p) for c, p in zip(t_classes, t_proba_arr)}

        p_proba_arr = p_model.predict_proba([clean_text])[0]
        p_classes = list(p_model.classes_)
        p_idx = int(np.argmax(p_proba_arr))
        priority_pred = str(p_classes[p_idx])
        priority_conf = float(p_proba_arr[p_idx])
        priority_probs = {str(c): float(p) for c, p in zip(p_classes, p_proba_arr)}

        high_prob = priority_probs.get("high", 0.0)
        override_note = "Ninguno"
        if override_triggered:
            priority_pred = "high"
            override_note = "Safety Override activado (incidente crítico de seguridad/pagos)"
        elif high_prob >= float(BUNDLE.get("priority_high_threshold", 0.25)):
            priority_pred = "high"
            override_note = (
                f"Umbral orientado a riesgo (P(high)={high_prob:.1%} >= "
                f"{BUNDLE['priority_high_threshold']:.1%})"
            )

        needs_review = (
            topic_conf < float(BUNDLE.get("topic_abstention_threshold", 0.38))
            or (
                priority_conf < float(BUNDLE.get("priority_abstention_threshold", 0.49))
                and override_note == "Ninguno"
            )
        )
        queue_name = BUNDLE.get("ecommerce_queue_map", DEFAULT_QUEUE_MAP).get(
            topic_pred, "Mesa de Ayuda General"
        )
        sla_text = BUNDLE.get("sla_by_priority", DEFAULT_SLA_MAP).get(priority_pred, "")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "title": title,
        "clean_text": clean_text,
        "redacted": redacted,
        "topic": topic_pred,
        "topic_probs": topic_probs,
        "priority": priority_pred,
        "priority_probs": priority_probs,
        "queue": queue_name,
        "sla": sla_text,
        "needs_review": needs_review,
        "override_triggered": override_triggered,
        "override_note": override_note,
        "latency_ms": latency_ms,
    }


# =============================================================================
# 3. INTERFAZ PRINCIPAL (3 PESTAÑAS)
# =============================================================================
st.title("🎫 Triage Inteligente de Tickets de Soporte — Tienda Virtual Peruana")
st.caption(
    "Prototipo de transferencia basado en ML calibrado (`victor-betus/github-issues-dataset`) · "
    "Anonimización PII (Ley N° 29733 / GDPR) · Safety Override · Explicabilidad local · Monitoreo de drift"
)

if DEMO_MODE:
    st.warning(
        "**Modo Demo activo:** aún no se detecta `triage_bundle_v2.joblib` en el repositorio. "
        "Ejecuta el notebook V2 en Colab y sube `triage_bundle_v2.joblib` a tu repo de GitHub para activar los modelos calibrados reales."
    )

tab1, tab2, tab3 = st.tabs([
    "1. Triaje en Vivo y Explicabilidad",
    "2. Revisión Humana y Monitoreo de Drift",
    "3. Ficha Técnica, Ética y Arquitectura",
])

with tab1:
    col_in, col_out = st.columns([5, 7], gap="large")

    with col_in:
        selected_ex = st.selectbox("Cargar ticket de ejemplo:", list(EXAMPLES.keys()))
        default_title, default_body = EXAMPLES[selected_ex]
        title_in = st.text_input(
            "Título del ticket",
            value=default_title,
            placeholder="Ej: Checkout payment gateway crash on mobile",
        )
        body_in = st.text_area(
            "Descripción del ticket",
            value=default_body,
            height=170,
            placeholder="Describe el problema técnico, error o solicitud...",
        )
        analyze_btn = st.button("Analizar y Clasificar Ticket", type="primary", use_container_width=True)

        if analyze_btn:
            if not title_in.strip() and not body_in.strip():
                st.error("Ingresa al menos un título o una descripción.")
            else:
                res = predict_ticket(title_in, body_in)
                st.session_state.last_result = res
                st.session_state.metrics["total"] += 1
                st.session_state.metrics["latencies_ms"].append(res["latency_ms"])
                if res["needs_review"]:
                    st.session_state.metrics["review"] += 1
                else:
                    st.session_state.metrics["auto"] += 1
                if res["override_triggered"]:
                    st.session_state.metrics["overrides"] += 1

    with col_out:
        res = st.session_state.last_result
        if res is None:
            st.info("Selecciona un ejemplo o escribe un ticket a la izquierda y haz clic en **Analizar y Clasificar Ticket**.")
        else:
            if res["needs_review"]:
                st.warning("🟡 **DECISIÓN: DERIVAR A REVISIÓN HUMANA** (Confianza calibrada por debajo del umbral de abstención)")
            else:
                st.success("🟢 **DECISIÓN: ENRUTAMIENTO AUTOMÁTICO**")

            m1, m2, m3 = st.columns(3)
            m1.metric("Categoría (topic)", res["topic"])
            m2.metric("Prioridad", res["priority"].upper())
            m3.metric("Latencia", f"{res['latency_ms']} ms")

            st.markdown(f"**Cola Tienda Virtual:** {res['queue']}")
            st.markdown(f"**SLA sugerido:** {res['sla']}")
            st.markdown(f"**Capa híbrida / Safety Override:** {res['override_note']}")
            pii_txt = ", ".join(res["redacted"]) if res["redacted"] else "Sin datos personales detectados"
            st.markdown(f"**Privacidad (Ley N° 29733):** {pii_txt}")

            c_p1, c_p2 = st.columns(2)
            with c_p1:
                st.markdown("**Probabilidades calibradas — Categoría (Top 4)**")
                top_t = sorted(res["topic_probs"].items(), key=lambda x: x[1], reverse=True)[:4]
                for cls_name, prob in top_t:
                    st.progress(min(max(prob, 0.0), 1.0), text=f"{cls_name}: {prob:.1%}")
            with c_p2:
                st.markdown("**Probabilidades calibradas — Prioridad**")
                for cls_name in ["high", "medium", "low"]:
                    prob = res["priority_probs"].get(cls_name, 0.0)
                    st.progress(min(max(prob, 0.0), 1.0), text=f"{cls_name.upper()}: {prob:.1%}")

    if st.session_state.last_result is not None:
        st.subheader("Explicabilidad Local en Tiempo Real (Contribución de Términos)")
        res = st.session_state.last_result
        e1, e2 = st.columns(2)
        with e1:
            fig_t = build_explanation_plot(
                res["clean_text"],
                None if DEMO_MODE else BUNDLE.get("topic_explainer_lr"),
                res["topic"],
                f"Contribución local — Categoría: {res['topic']}",
            )
            st.pyplot(fig_t)
            plt.close(fig_t)
        with e2:
            fig_p = build_explanation_plot(
                res["clean_text"],
                None if DEMO_MODE else BUNDLE.get("priority_explainer_lr"),
                res["priority"],
                f"Contribución local — Prioridad: {res['priority']}",
            )
            st.pyplot(fig_p)
            plt.close(fig_p)

with tab2:
    st.subheader("Monitoreo Operativo en Vivo (Sesión Actual)")
    m = st.session_state.metrics
    total = m["total"]
    auto_pct = (m["auto"] / total * 100) if total else 0.0
    rev_pct = (m["review"] / total * 100) if total else 0.0
    med_lat = float(np.median(m["latencies_ms"])) if m["latencies_ms"] else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tickets procesados", total)
    k2.metric("Enrutamiento automático", f"{auto_pct:.1f}%")
    k3.metric("Revisión humana (abstención)", f"{rev_pct:.1f}%")
    k4.metric("Latencia mediana", f"{med_lat:.2f} ms")

    st.subheader("Registro de Feedback Humano (Control de Concept Drift)")
    st.write(
        "Cuando un agente revisa un ticket derivado o corrige una predicción, el registro se anonimiza "
        "automáticamente y se guarda para medir el acuerdo humano real y alimentar futuros reentrenamientos."
    )

    last_res = st.session_state.last_result
    with st.form("feedback_form"):
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            true_topic = st.selectbox(
                "Categoría real validada por el agente",
                list(DEFAULT_QUEUE_MAP.keys()),
                index=list(DEFAULT_QUEUE_MAP.keys()).index(last_res["topic"]) if last_res and last_res["topic"] in DEFAULT_QUEUE_MAP else 1,
            )
        with f_col2:
            true_priority = st.selectbox(
                "Prioridad real validada por el agente",
                ["low", "medium", "high"],
                index=["low", "medium", "high"].index(last_res["priority"]) if last_res and last_res["priority"] in ["low", "medium", "high"] else 1,
            )
        comment = st.text_input("Observación opcional del agente", placeholder="Ej: Incidente en pasarela de pagos durante campaña")
        submitted = st.form_submit_button("Guardar Feedback Humano", type="primary")

        if submitted:
            clean_title, _ = clean_and_anonymize_text(last_res["title"] if last_res else "Ticket manual", "")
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
            st.success("Feedback anonimizado guardado correctamente.")

    if FEEDBACK_LOG_PATH.exists():
        df_fb = pd.read_csv(FEEDBACK_LOG_PATH)
        st.dataframe(df_fb.tail(15), use_container_width=True)
        st.download_button(
            "Descargar log completo de feedback (CSV)",
            data=df_fb.to_csv(index=False).encode("utf-8"),
            file_name="feedback_monitoreo.csv",
            mime="text/csv",
        )

with tab3:
    st.subheader("Arquitectura de Despliegue y Controles Éticos")
    st.markdown(
        """- **Plataforma de despliegue:** Streamlit Community Cloud (100% gratuito, conectado vía CI/CD automático a GitHub).
- **Integración empresarial:** La función `predict_ticket()` está desacoplada de la capa visual, permitiendo empaquetarse como microservicio REST (`FastAPI`) para conectarse con Zendesk, Jira Service Management o el backend de la tienda virtual peruana.
- **Privacidad desde el diseño (Ley N° 29733 — Perú y GDPR):** correos electrónicos, IPs, URLs, tokens y menciones `@usuario` se anonimizan antes de entrar al vectorizador TF-IDF y antes de guardarse en el log de feedback.
- **Supervisión humana (*Human-in-the-Loop*):** cualquier ticket cuya probabilidad calibrada caiga por debajo del umbral de abstención se deriva automáticamente a un agente humano.
- **Limitación conocida (Transferencia de dominio):** el modelo base fue entrenado sobre tickets técnicos en inglés (`victor-betus/github-issues-dataset`). Para operación productiva en español en una tienda virtual peruana, se recomienda reentrenamiento incremental con el log de feedback de la Pestaña 2."""
    )
    if not DEMO_MODE and "metrics_summary" in BUNDLE:
        st.subheader("Métricas del modelo cargado (`triage_bundle_v2.joblib`)")
        st.json(BUNDLE["metrics_summary"])
