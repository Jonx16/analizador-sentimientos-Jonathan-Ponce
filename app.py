import re
import html
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Configuración de la página
st.set_page_config(
    page_title="Analizador de Sentimientos (NLP)",
    page_icon="💬",
    layout="centered"
)

# Función de limpieza idéntica a la del notebook de entrenamiento
def limpiar_texto(texto: str) -> str:
    texto = html.unescape(str(texto))
    texto = re.sub(r'<.*?>', ' ', texto)
    texto = re.sub(r'http\S+|www\S+', ' ', texto)
    texto = texto.lower()
    texto = re.sub(r'[^a-záéíóúüñ\s]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

# Carga en caché del modelo y metadatos
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_sentimientos.joblib")

@st.cache_data
def cargar_metadata():
    try:
        with open("model_metadata.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None

modelo = cargar_modelo()
metadata = cargar_metadata()

# Barra lateral con información del modelo
with st.sidebar:
    st.header("Información del Modelo")
    if metadata:
        st.write(f"**Dataset:** {metadata['dataset']['nombre']}")
        st.write(f"**Registros:** {metadata['dataset']['registros_balanceados']:,}")
        st.write(f"**Algoritmo:** {metadata['modelo']['algoritmo']}")
        st.metric("Accuracy en Prueba", f"{metadata['modelo']['accuracy_test'] * 100:.2f}%")
    else:
        st.write("**Algoritmo:** TF-IDF + Logistic Regression")
        st.write("**Dataset:** Amazon Fine Food Reviews")
    st.divider()
    st.caption("Nota: El modelo fue entrenado con reseñas en inglés, por lo que obtiene mayor precisión con textos en ese idioma.")

# Encabezado principal
st.title("💬 Analizador de Sentimientos en la Nube - Jonathan Ponce")
st.write(
    "Escribe o pega una reseña de producto para clasificar automáticamente su sentimiento "
    "(**Positivo**, **Neutral** o **Negativo**) junto con el nivel de confianza del modelo."
)

# Ejemplos rápidos para pruebas en vivo
ejemplos = {
    "Positiva": "This coffee tastes amazing! Fresh aroma, rich flavor, and super fast shipping. I will definitely buy it again.",
    "Negativa": "Terrible product. The box arrived crushed, the snack was stale and had a horrible chemical taste. Total waste of money.",
    "Neutral": "The taste is okay, nothing special. Packaging was fine, though the price feels a bit high for the portion size."
}

if "resena_input" not in st.session_state:
    st.session_state["resena_input"] = ""

st.caption("Pruebas rápidas (haz clic para cargar un ejemplo):")
col1, col2, col3 = st.columns(3)
if col1.button("Ejemplo Positivo", use_container_width=True):
    st.session_state["resena_input"] = ejemplos["Positiva"]
if col2.button("Ejemplo Negativo", use_container_width=True):
    st.session_state["resena_input"] = ejemplos["Negativa"]
if col3.button("Ejemplo Neutral", use_container_width=True):
    st.session_state["resena_input"] = ejemplos["Neutral"]

# Cuadro de texto y botón principal
texto_usuario = st.text_area(
    "Reseña o comentario del cliente:",
    key="resena_input",
    height=150,
    placeholder="Escribe o pega aquí una reseña en inglés..."
)

if st.button("Analizar Sentimiento", type="primary", use_container_width=True):
    texto_limpio = limpiar_texto(texto_usuario)

    if not texto_limpio:
        st.warning("Por favor, escribe una reseña válida antes de analizar.")
    else:
        prediccion = modelo.predict([texto_limpio])[0]
        probabilidades = modelo.predict_proba([texto_limpio])[0]
        confianza = float(np.max(probabilidades) * 100)

        st.divider()
        st.subheader("Resultado del Análisis")

        # Mostrar categoría con estilo visual acorde al sentimiento
        if prediccion == "Positivo":
            st.success(f"**Sentimiento predicho:** {prediccion} 😊")
        elif prediccion == "Negativo":
            st.error(f"**Sentimiento predicho:** {prediccion} 😠")
        else:
            st.info(f"**Sentimiento predicho:** {prediccion} 😐")

        st.metric("Porcentaje de Confianza", f"{confianza:.2f}%")

        # Desglose de probabilidades por clase
        st.write("**Distribución de probabilidades:**")
        df_probs = pd.DataFrame({
            "Sentimiento": modelo.classes_,
            "Probabilidad (%)": np.round(probabilidades * 100, 2)
        }).set_index("Sentimiento")

        st.bar_chart(df_probs)
