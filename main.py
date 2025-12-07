import cv2
import mediapipe as mp
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import time


class HandDetectionApp:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            raise RuntimeError("Erro ao abrir a câmera. Verifique se a câmera está conectada.")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        self.frame_count = 0
        self.gesture_history = []
        self.max_history = 5
        
        self.training_mode = False
        self.training_data = {'features': [], 'labels': []}
        self.scaler = StandardScaler()
        self.model = None
        self.gesture_names = {}
        
    def get_hand_features(self, landmarks):
        features = []
        h_landmarks = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
        
        for i in range(len(h_landmarks)):
            for j in range(i + 1, len(h_landmarks)):
                dist = np.linalg.norm(h_landmarks[i] - h_landmarks[j])
                features.append(dist)
        
        return np.array(features)
    
    def draw_hand_box(self, image, landmarks):
        h, w, c = image.shape
        
        x_coords = [lm.x * w for lm in landmarks]
        y_coords = [lm.y * h for lm in landmarks]
        
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))
        
        padding = 20
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)
        
        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 3)
        
        return image, (x_min, y_min, x_max, y_max)
    
    def draw_landmarks(self, image, landmarks):
        h, w, c = image.shape
        
        for idx, landmark in enumerate(landmarks):
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            
            cv2.circle(image, (x, y), 4, (0, 255, 0), -1)
            cv2.putText(image, str(idx), (x + 5, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    
    def display_info(self, image, gesture, confidence, fps):
        h, w, c = image.shape
        
        color = (0, 255, 0) if confidence > 50 else (0, 165, 255)
        
        cv2.rectangle(image, (10, 10), (500, 120), (0, 0, 0), -1)
        cv2.putText(image, f"Gesto: {gesture}", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(image, f"Confianca: {confidence:.2f}%", (20, 75),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(image, f"FPS: {fps:.1f}", (20, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        
        return image
    
    def display_training_mode(self, image):
        h, w, c = image.shape
        
        cv2.rectangle(image, (10, 150), (500, 250), (0, 0, 255), -1)
        cv2.putText(image, "MODO DE TREINAMENTO", (20, 180),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(image, "ESPACO: Capturar | ESC: Sair", (20, 215),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        
        return image
    
    def display_help(self, image):
        h, w, c = image.shape
        
        cv2.rectangle(image, (10, h - 180), (450, h - 10), (0, 0, 0), -1)
        cv2.putText(image, "CONTROLES:", (20, h - 160),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        cv2.putText(image, "T: Modo Treino | S: Landmarks", (20, h - 130),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(image, "H: Ajuda | L: Listar Gestos", (20, h - 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(image, "C: Limpar Cache | Q: Sair", (20, h - 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return image
    
    def training_mode_loop(self):
        print("\n" + "="*50)
        print("MODO DE TREINAMENTO")
        print("="*50)
        print("Instruções:")
        print("1. Faça o gesto na frente da câmera")
        print("2. Pressione ESPAÇO para capturar")
        print("3. Digite o nome do gesto")
        print("4. Pressione ESC para sair do modo de treinamento")
        print("="*50 + "\n")
        
        prev_time = time.time()
        show_landmarks = False
        
        while self.training_mode:
            success, image = self.cap.read()
            if not success:
                print("Erro ao capturar frame")
                break
            
            image = cv2.flip(image, 1)
            h, w, c = image.shape
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.hands.process(image_rgb)
            
            current_time = time.time()
            fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
            prev_time = current_time
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    landmarks = hand_landmarks.landmark
                    image, _ = self.draw_hand_box(image, landmarks)
                    
                    if show_landmarks:
                        self.draw_landmarks(image, landmarks)
            
            image = self.display_training_mode(image)
            
            cv2.rectangle(image, (10, 260), (500, 310), (0, 0, 0), -1)
            cv2.putText(image, f"Amostras armazenadas: {len(self.training_data['labels'])}", (20, 290),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            cv2.imshow("Deteccao de Mao - LIBRAS", image)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                self.training_mode = False
                print("Saindo do modo de treinamento...")
            elif key == ord(' '):
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        landmarks = hand_landmarks.landmark
                        features = self.get_hand_features(landmarks)
                        
                        gesture_name = input("Digite o nome do gesto: ").strip()
                        if gesture_name:
                            self.training_data['features'].append(features)
                            self.training_data['labels'].append(gesture_name)
                            
                            if gesture_name not in self.gesture_names:
                                self.gesture_names[gesture_name] = gesture_name
                            
                            print(f"Amostra '{gesture_name}' capturada! Total: {len(self.training_data['labels'])}")
                            self.train_model()
                        break
                else:
                    print("Nenhuma mão detectada! Tente novamente.")
            elif key == ord('s'):
                show_landmarks = not show_landmarks
    
    def train_model(self):
        if len(self.training_data['features']) < 2:
            return False
        
        try:
            X_train = np.array(self.training_data['features'])
            y_train = np.array(self.training_data['labels'])
            
            self.scaler.fit(X_train)
            X_train_scaled = self.scaler.transform(X_train)
            
            n_neighbors = min(3, len(np.unique(y_train)))
            self.model = KNeighborsClassifier(n_neighbors=n_neighbors, metric='euclidean')
            self.model.fit(X_train_scaled, y_train)
            
            return True
        except Exception as e:
            print(f"Erro ao treinar modelo: {e}")
            return False
    
    def recognize(self, features):
        if self.model is None or len(self.training_data['labels']) == 0:
            return "Nao treinado", 0.0
        
        try:
            if len(features.shape) == 1:
                features = features.reshape(1, -1)
            
            features_scaled = self.scaler.transform(features)
            
            distances, indices = self.model.kneighbors(features_scaled, n_neighbors=self.model.n_neighbors_)
            predictions = self.model.predict(features_scaled)
            
            best_gesture = predictions[0]
            
            neighbor_distances = distances[0]
            avg_distance = np.mean(neighbor_distances)
            
            confidence = max(0, (1 - avg_distance / 2) * 100)
            confidence = min(100, confidence)
            
            return best_gesture, confidence
        except Exception as e:
            return "Erro", 0.0
    
    def run(self):
        prev_time = time.time()
        
        print("Iniciando detecção de mão...")
        print("Pressione 'h' para ver controles")
        print("Pressione 'q' para sair")
        
        show_landmarks = False
        show_help = True
        
        while True:
            success, image = self.cap.read()
            if not success:
                print("Erro ao capturar frame da câmera")
                break
            
            image = cv2.flip(image, 1)
            h, w, c = image.shape
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.hands.process(image_rgb)
            
            current_time = time.time()
            fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
            prev_time = current_time
            
            gesture = "Nenhuma mao"
            confidence = 0.0
            
            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    landmarks = hand_landmarks.landmark
                    
                    image, box = self.draw_hand_box(image, landmarks)
                    
                    if show_landmarks:
                        self.draw_landmarks(image, landmarks)
                    
                    features = self.get_hand_features(landmarks)
                    gesture, confidence = self.recognize(features)
                    
                    self.gesture_history.append(gesture)
                    if len(self.gesture_history) > self.max_history:
                        self.gesture_history.pop(0)
                    
                    hand_label = handedness.classification[0].label
                    hand_confidence = handedness.classification[0].score
                    
                    cv2.putText(image, f"Mao: {hand_label} ({hand_confidence:.2f})", 
                               (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            image = self.display_info(image, gesture, confidence, fps)
            
            if show_help:
                image = self.display_help(image)
            
            cv2.imshow("Deteccao de Mao - LIBRAS", image)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('t'):
                self.training_mode = True
                self.training_mode_loop()
            elif key == ord('s'):
                show_landmarks = not show_landmarks
                print(f"Landmarks: {'Ativado' if show_landmarks else 'Desativado'}")
            elif key == ord('h'):
                show_help = not show_help
            elif key == ord('l'):
                if self.gesture_names:
                    print("\nGestos treinados:")
                    for i, (name, _) in enumerate(self.gesture_names.items(), 1):
                        count = np.sum(np.array(self.training_data['labels']) == name)
                        print(f"  {i}. {name} ({count} amostras)")
                else:
                    print("Nenhum gesto treinado ainda.")
            elif key == ord('c'):
                confirm = input("Limpar cache de treinamento? (s/n): ").strip().lower()
                if confirm == 's':
                    self.training_data = {'features': [], 'labels': []}
                    self.gesture_names = {}
                    self.model = None
                    print("Cache limpo!")
            
            self.frame_count += 1
        
        self.cleanup()
    
    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
        print("Aplicação encerrada.")


if __name__ == "__main__":
    try:
        app = HandDetectionApp()
        app.run()
    except Exception as e:
        print(f"Erro: {e}")
