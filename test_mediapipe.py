import cv2
import mediapipe as mp
import numpy as np


def test_mediapipe():
    print("Testando MediaPipe...")
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )
    
    print("MediaPipe carregado com sucesso!")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("ERRO: Câmera não encontrada!")
        return False
    
    print("Câmera aberta com sucesso!")
    print("Capturando 30 frames para teste...")
    
    frame_count = 0
    hand_detected_count = 0
    
    while frame_count < 30:
        success, image = cap.read()
        if not success:
            print("Erro ao capturar frame")
            break
        
        image = cv2.flip(image, 1)
        h, w, c = image.shape
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)
        
        if results.multi_hand_landmarks:
            hand_detected_count += 1
            print(f"Frame {frame_count + 1}: Mão detectada! Landmarks: {len(results.multi_hand_landmarks[0].landmark)}")
        else:
            print(f"Frame {frame_count + 1}: Nenhuma mão detectada")
        
        frame_count += 1
    
    cap.release()
    hands.close()
    
    print(f"\nTeste concluído!")
    print(f"Total de frames: {frame_count}")
    print(f"Mãos detectadas em {hand_detected_count} frames")
    
    return True


if __name__ == "__main__":
    try:
        test_mediapipe()
    except Exception as e:
        print(f"Erro durante o teste: {e}")
        import traceback
        traceback.print_exc()
