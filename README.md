# 🎫 Triage Inteligente de Tickets de Soporte — Tienda Virtual Peruana

Prototipo funcional de **Machine Learning aplicado al triage automático de tickets de soporte técnico** para una tienda virtual peruana, desarrollado como proyecto final del curso de **Machine Learning** en la **Universidad Privada Antenor Orrego (UPAO)**.

**Aplicación desplegada en vivo (Streamlit Community Cloud):**  
[https://triage-tickets-tienda-virtual-ml-maxay5k4qxxdcm2xptryvp.streamlit.app/](https://triage-tickets-tienda-virtual-ml-maxay5k4qxxdcm2xptryvp.streamlit.app/)

## Equipo — Grupo 7 (UPAO)

- **Integrantes:** Mudarra Mauricio, Miller Jhonatan; Castillo Aranda, Jordan Alexis; Arroyo Teran, Peter Alvaro; Moreno Rodríguez, Diego Saúl; Lucas Garcia, Wilson Arnaldo.
- **Escuela Profesional:** Ingeniería de Sistemas e Inteligencia Artificial — Facultad de Ingeniería.
- **Docente:** Heber Abanto Cabrera | **Curso:** Machine Learning (Diciembre 2026).

## Descripción del Proyecto

El sistema clasifica tickets de soporte en dos tareas supervisadas independientes entrenadas sobre el corpus benchmark [victor-betus/github-issues-dataset](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fdatasets%2Fvictor-betus%2Fgithub-issues-dataset) (`114,073` registros, licencia MIT) como prototipo de transferencia de dominio:

1. **Categoría técnica (`topic` — 9 clases):** mapeada directamente a las colas operativas de una tienda virtual peruana (`Ciberseguridad y Pasarela de Pagos`, `Soporte Técnico de Plataforma Web/App`, `Infraestructura, Velocidad y Checkout`, `UX y Catálogo`, entre otras).
2. **Prioridad operativa (`priority` — 3 clases):** `HIGH` (SLA <= 1 h), `MEDIUM` (SLA <= 4 h) y `LOW` (SLA <= 24 h).

## Arquitectura Híbrida y Controles Éticos

- **Privacidad desde el diseño (Ley N° 29733 — Perú y GDPR):** anonimización automática de correos (`[email]`), IPs (`[ip_addr]`), URLs (`[url]`), tokens (`[token_hash]`) y eliminación de menciones `@usuario` antes de la inferencia y antes de guardar logs.
- **Benchmark ampliado de 5 modelos:** `DummyBaseline`, `MultinomialNB`, `ComplementNB`, `LogisticRegression` y `CalibratedLinearSVC`, con calibración probabilística (`CalibratedClassifierCV`, método `sigmoid`).
- **Capa Híbrida para incidentes críticos:** combina un umbral orientado a riesgo (`P(high) >= 0.08`) con reglas determinísticas de **Safety Override** que escalan inmediatamente a prioridad `HIGH` ante vulnerabilidades (`XSS`, `SQLi`, `CVE`, fuga de datos) o caídas de pasarela de pagos/checkout.
- **Política de abstención (*Human-in-the-Loop*):** deriva automáticamente a revisión humana los tickets cuya confianza calibrada cae por debajo del umbral óptimo (`0.4101` en `topic`, `0.8686` en `priority`).
- **Transparencia y monitoreo:** explicabilidad global/local con **SHAP y LIME**, gráficas interactivas Plotly por ticket, clasificación masiva por CSV, registro de feedback humano para control de *concept drift* y *Model Card* integrada.

## Resultados Principales en Prueba (Test = 3,750 tickets)

| Métrica | `topic` (9 clases) | `priority` (Estándar) | `priority` (Capa Híbrida) |
| :--- | ---: | ---: | ---: |
| Modelo ganador | `LogisticRegression` calibrado | `LogisticRegression` calibrado | `LogisticRegression` + Riesgo + Override |
| Accuracy global | 63.20% | 89.33% | 88.05% |
| F1-Macro | 0.4400 | 0.3146 | 0.3565 |
| ROC-AUC Macro | 0.8793 | 0.7086 | 0.7086 |
| Brier Score Macro | 0.0579 | 0.0616 | 0.0616 |
| Recall clase `high` | N/A | 0.00% | 15.15% |
| Cobertura automática / Revisión humana | 80.75% / 19.25% | 80.21% / 19.79% | 80.21% / 19.79% |
| Accuracy en tickets automáticos | **70.08%** | **92.89%** | **92.89%** |
| Latencia mediana / P95 | 3.65 ms / 5.70 ms | 2.17 ms / 2.79 ms | 2.17 ms / 2.79 ms |

## Estructura del Repositorio

```text
triage-tickets-tienda-virtual-ML/
├── streamlit_app.py           # Aplicación web interactiva (4 pestañas)
├── requirements.txt           # Dependencias de producción para Streamlit Cloud
├── triage_bundle_v2.joblib    # Modelos calibrados, umbrales y reglas de negocio
└── README.md                  # Documentación del proyecto
```

## Ejecución Local

```bash
git clone https://github.com/alv4roarroyot1/triage-tickets-tienda-virtual-ML.git
cd triage-tickets-tienda-virtual-ML
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Licencia

Distribuido bajo licencia **MIT**. El dataset de referencia (`victor-betus/github-issues-dataset`) cuenta igualmente con licencia MIT.
