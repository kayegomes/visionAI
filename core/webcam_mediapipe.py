import cv2
from gesture_recognizer import GestureRecognizer

def main():
    # Inicializar o reconhecedor (ele cuida de carregar os modelos)
    recognizer = GestureRecognizer()
    
    # Iniciar captura da webcam
    cap = cv2.VideoCapture(0)
    print("Reconhecimento iniciado. Pressione 'q' para sair.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Espelhar a imagem para modo selfie
        frame = cv2.flip(frame, 1)

        # USAR A FUNÇÃO DE PROCESSAMENTO
        # Recebe imagem -> Retorna (imagem anotada, dados)
        processed_frame, _ = recognizer.process_frame(frame)

        # Exibir resultado
        cv2.imshow('Reconhecimento de Gestos', processed_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Limpeza
    cap.release()
    cv2.destroyAllWindows()
    recognizer.close()
    print("Encerrado.")

if __name__ == "__main__":
    main()