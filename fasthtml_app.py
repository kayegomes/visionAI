from fasthtml.common import *
import cv2
import base64
import numpy as np
import json
from core.gesture_recognizer import GestureRecognizer

app, rt = fast_app(static_path='assets')
recognizer = GestureRecognizer()

@rt("/")
def get():
    return (
        Title("VisionAI - Reconhecimento de Gestos"),
        Link(rel='stylesheet', href='/fasthtml_style.css'),
        Main(
            Div(
                H1("VisionAI Premium"),
                Span("FPS: 0", id="fps", style="background: rgba(0,0,0,0.5); padding: 5px 15px; border-radius: 20px; font-size: 0.9rem; border: 1px solid var(--primary);"),
                style="display: flex; align-items: center; justify-content: space-between; width: 100%; max-width: 1200px; margin-bottom: 20px;"
            ),
            Div(
                # Container do vídeo e imagem
                Div(
                    Canvas(id="canvas", width=640, height=480),
                    # Div da direita que alterna entre placeholder e imagem
                    Div(
                        Div(id="labels", children="Aguardando detecção..."),
                        Img(id="gesture-img", style="display:none;"),
                        Div("Mostre dois gestos iguais sincronizados para ativar o match.", 
                            id="gesture-placeholder"),
                        cls="result-card"
                    ),
                    cls="main-layout"
                ),
                # Novos Controles
                Div(
                    Div(
                        Label("Qualidade: ", For="quality"),
                        Input(type="range", id="quality", min="10", max="100", value="50"),
                        style="display: flex; align-items: center; gap: 10px;"
                    ),
                    Div(
                        Label("Mostrar Marcos (Landmarks): ", For="landmarks"),
                        Input(type="checkbox", id="landmarks", checked=True),
                        style="display: flex; align-items: center; gap: 10px;"
                    ),
                    style="display: flex; gap: 30px; margin-top: 20px; background: rgba(0,0,0,0.3); padding: 15px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.1);"
                ),
                cls="container"
            ),
            Video(id="video", autoplay=True, style="display:none"),
            Script(src="/webcam.js")
        )
    )

from starlette.websockets import WebSocket

async def ws_handler(ws: WebSocket):
    await ws.accept()
    while True:
        try:
            msg = await ws.receive_text()
            if not msg: break
            data_json = json.loads(msg)
            image_data = data_json.get('image', '')
            quality = int(data_json.get('quality', 50))
            draw_landmarks = data_json.get('draw_landmarks', True)
            
            data_b64 = image_data.split(',')[1]
            nparr = np.frombuffer(base64.b64decode(data_b64), np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is not None:
                # Processar com a configuração de desenho recebida
                processed_frame, results = recognizer.process_frame(frame, draw=draw_landmarks)

                # Regra: Se detectar 2 mãos com o mesmo gesto
                match_gesture = None
                if len(results) == 2:
                    gwise = [r['gesture'].lower() for r in results]
                    if gwise[0] == gwise[1]:
                        match_gesture = gwise[0]

                # Encode base64 com qualidade dinâmica
                _, buffer = cv2.imencode('.jpg', processed_frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                b64_str = base64.b64encode(buffer).decode('utf-8')
                
                await ws.send_text(json.dumps({
                    "image": f"data:image/jpeg;base64,{b64_str}",
                    "results": results,
                    "match": match_gesture
                }))
        except Exception as e:
            print(f"WS Error: {e}")
            break

app.router.add_websocket_route('/ws', ws_handler)

serve()
