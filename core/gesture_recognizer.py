import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import joblib
import numpy as np
import os
import urllib.request

class GestureRecognizer:
    def __init__(self, models_dir=None):
        if models_dir is None:
            # Padrão: assumir que 'models' está ao lado da pasta 'core'
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            models_dir = os.path.join(base_dir, "models")
        
        self.model_pkl_path = os.path.join(models_dir, "hand_gesture_model.pkl")
        self.hand_task_path = os.path.join(models_dir, "hand_landmarker.task")
        
        self._check_models()
        
        # Carregar classificadores
        self.clf = joblib.load(self.model_pkl_path)
        
        # Configurar MediaPipe
        base_options = python.BaseOptions(model_asset_path=self.hand_task_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def _check_models(self):
        if not os.path.exists(self.model_pkl_path):
            raise FileNotFoundError(f"Modelo customizado não encontrado em: {self.model_pkl_path}")
        
        if not os.path.exists(self.hand_task_path):
            print(f"Baixando modelo MediaPipe em: {self.hand_task_path}...")
            os.makedirs(os.path.dirname(self.hand_task_path), exist_ok=True)
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            urllib.request.urlretrieve(url, self.hand_task_path)
            print("Download concluído.")

    def process_frame(self, frame, draw=True):
        """
        Recebe uma imagem (BGR) e retorna (imagem_processada, lista_de_resultados).
        Se draw=True, a imagem retornada terá anotações.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.detector.detect(mp_image)
        
        annotated_image = frame.copy()
        h, w, _ = annotated_image.shape
        results_data = []

        if result.hand_landmarks:
            for i, hand_landmarks in enumerate(result.hand_landmarks):
                # Lateralidade
                handedness_eng = result.handedness[i][0].category_name
                hand_label = "Direita" if handedness_eng == "Left" else "Esquerda"
                
                # Extrair dados para predição
                data_points = []
                for lm in hand_landmarks:
                    data_points.extend([lm.x, lm.y, lm.z])
                
                # Predição do gesto
                prediction = self.clf.predict([data_points])[0]
                probability = float(np.max(self.clf.predict_proba([data_points])))

                results_data.append({
                    "hand": hand_label,
                    "gesture": str(prediction),
                    "confidence": round(probability * 100, 1)
                })

                if draw:
                    # Estética
                    color = (255, 255, 0) if hand_label == "Esquerda" else (0, 255, 255)
                    wrist = hand_landmarks[0]
                    x_px, y_px = int(wrist.x * w), int(wrist.y * h)
                    label = f"{hand_label}: {prediction} ({round(probability*100, 1)}%)"
                    cv2.putText(annotated_image, label, (x_px, y_px - 20), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.circle(annotated_image, (x_px, y_px), 10, color, -1)
                    for lm in hand_landmarks:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(annotated_image, (cx, cy), 3, color, -1)
        
        return annotated_image, results_data

    def close(self):
        self.detector.close()
