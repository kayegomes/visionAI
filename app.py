import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, RTCConfiguration, VideoProcessorBase
import av
import cv2
import os
import sys

# Adicionar o diretório 'core' ao path para facilitar imports se necessário
sys.path.append(os.path.join(os.path.dirname(__file__), "core"))
from gesture_recognizer import GestureRecognizer

# Configuração da página Streamlit
st.set_page_config(
    page_title="VisionAI - Reconhecimento de Gestos",
    page_icon="✋",
    layout="wide"
)

# Carregar CSS Externo
with open(os.path.join(os.path.dirname(__file__), "assets", "style.css")) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("✋ VisionAI: Reconhecimento de Gestos em Tempo Real")
st.markdown("<div class='status-box'>Utilizando MediaPipe + Scikit-Learn + WebRTC</div>", unsafe_allow_html=True)

# Inicializar o Recognizer (Cache para não recarregar a cada frame)
@st.cache_resource
def get_recognizer():
    # Define o caminho da pasta models relativo à raiz do projeto
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")
    return GestureRecognizer(models_dir=models_dir)

recognizer = get_recognizer()

class VideoProcessor(VideoProcessorBase):
    def recv(self, frame):
        # Converter frame do WebRTC (av.VideoFrame) para numpy array (BGR)
        img = frame.to_ndarray(format="bgr24")

        # Inverter imagem para modo selfie (opcional, mas comum em webapps)
        img = cv2.flip(img, 1)

        # PROCESSAR A IMAGEM usando nossa lógica do GestureRecognizer
        # Nossa função recebe imagem BGR e retorna imagem BGR anotada
        annotated_img = recognizer.process_frame(img)

        # Retornar o frame processado para o Streamlit
        return av.VideoFrame.from_ndarray(annotated_img, format="bgr24")

# Layout de colunas
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Visualização da Câmera")
    webrtc_streamer(
        key="gesture-recognition",
        video_processor_factory=VideoProcessor,
        rtc_configuration=RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        ),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with col2:
    st.subheader("Instruções")
    st.info("""
    1. Clique em **START** para iniciar sua câmera.
    2. Mostre uma ou duas mãos para a câmera.
    3. O sistema identificará se é a mão **Esquerda** ou **Direita**.
    4. Os gestos treinados serão exibidos acima do pulso.
    """)
    
    st.warning("Nota: Certifique-se de que a iluminação está adequada para uma melhor detecção.")

st.sidebar.title("Configurações")
st.sidebar.write("Modelo: Custom Random Forest")
st.sidebar.write("Backend: MediaPipe Hand Landmarker")
if st.sidebar.button("Limpar Cache de Modelos"):
    st.cache_resource.clear()
    st.rerun()

st.markdown("---")
st.caption("Desenvolvido por Antigravity AI - Advanced Computer Vision Application")
