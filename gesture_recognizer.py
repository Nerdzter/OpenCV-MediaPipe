import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle
import os


class GestureRecognizer:
    def __init__(self):
        self.libras_alphabet = {
            'A': 'Punho fechado com polegar para cima',
            'B': 'Mão aberta com dedos juntos',
            'C': 'Mão em forma de C',
            'D': 'Indicador estendido, outros dedos fechados',
            'E': 'Dedos fechados com ponta dos dedos para frente',
            'F': 'Polegar e indicador tocando, outros dedos abertos',
            'G': 'Indicador e polegar formando L',
            'H': 'Indicador e médio estendidos, paralelos',
            'I': 'Mínimo estendido, outros dedos fechados',
            'J': 'Mínimo estendido formando J',
            'K': 'Indicador e médio estendidos em V, polegar entre eles',
            'L': 'Indicador e polegar em L',
            'M': 'Três dedos (indicador, médio, anelar) fechados com polegar',
            'N': 'Dois dedos (médio e anelar) fechados com polegar',
            'O': 'Todos os dedos tocando formando círculo',
            'P': 'Similar a K mas com dedos mais próximos',
            'Q': 'Similar a G mas com movimento',
            'R': 'Indicador e médio cruzados',
            'S': 'Punho fechado',
            'T': 'Polegar entre indicador e médio',
            'U': 'Indicador e médio estendidos em V',
            'V': 'Indicador e médio estendidos em V',
            'W': 'Indicador, médio e anelar estendidos',
            'X': 'Indicador em forma de X',
            'Y': 'Polegar e mínimo estendidos',
            'Z': 'Indicador fazendo movimento de Z'
        }
        
        self.scaler = StandardScaler()
        self.gesture_centroids = {}
        self.model_path = 'models/gesture_model.pkl'
        self.scaler_path = 'models/scaler.pkl'
        
        if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
            self.load_model()
        else:
            self.train_simple_model()
    
    def train_simple_model(self):
        print("Treinando modelo simples de reconhecimento de gestos...")
        
        X_train = []
        y_train = []
        
        gestos_treino = {
            'A': self._generate_gesture_samples('A', 10),
            'B': self._generate_gesture_samples('B', 10),
            'C': self._generate_gesture_samples('C', 10),
            'S': self._generate_gesture_samples('S', 10),
            'L': self._generate_gesture_samples('L', 10),
        }
        
        for gesto, samples in gestos_treino.items():
            for sample in samples:
                X_train.append(sample)
                y_train.append(gesto)
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        self.scaler.fit(X_train)
        X_train_scaled = self.scaler.transform(X_train)
        
        self.gesture_centroids = {}
        for gesto in gestos_treino.keys():
            mask = y_train == gesto
            self.gesture_centroids[gesto] = np.mean(X_train_scaled[mask], axis=0)
        
        self.save_model()
        print("Modelo treinado e salvo com sucesso!")
    
    def _generate_gesture_samples(self, gesture, num_samples):
        samples = []
        
        base_features = self._get_base_features(gesture)
        
        for _ in range(num_samples):
            noise = np.random.normal(0, 0.05, len(base_features))
            sample = base_features + noise
            samples.append(sample)
        
        return samples
    
    def _get_base_features(self, gesture):
        feature_dim = 231
        base = np.random.randn(feature_dim) * 0.1
        
        gesture_patterns = {
            'A': np.concatenate([np.ones(50) * 0.8, np.random.randn(feature_dim - 50) * 0.1]),
            'B': np.concatenate([np.ones(100) * 0.6, np.random.randn(feature_dim - 100) * 0.1]),
            'C': np.concatenate([np.ones(80) * 0.7, np.random.randn(feature_dim - 80) * 0.1]),
            'S': np.concatenate([np.ones(60) * 0.9, np.random.randn(feature_dim - 60) * 0.1]),
            'L': np.concatenate([np.ones(70) * 0.5, np.random.randn(feature_dim - 70) * 0.1]),
        }
        
        if gesture in gesture_patterns:
            return gesture_patterns[gesture]
        
        return base
    
    def recognize(self, features):
        if features is None or len(features) == 0:
            return "Nenhuma mão", 0.0
        
        try:
            if len(features.shape) == 1:
                features = features.reshape(1, -1)
            
            features_scaled = self.scaler.transform(features)[0]
        except Exception as e:
            print(f"Erro ao processar features: {e}")
            return "Erro no processamento", 0.0
        
        if not hasattr(self, 'gesture_centroids') or len(self.gesture_centroids) == 0:
            return "Modelo não treinado", 0.0
        
        min_distance = float('inf')
        best_gesture = "Desconhecido"
        
        for gesture, centroid in self.gesture_centroids.items():
            distance = np.linalg.norm(features_scaled - centroid)
            if distance < min_distance:
                min_distance = distance
                best_gesture = gesture
        
        confidence = max(0, (1 - min_distance / 10) * 100)
        confidence = min(100, confidence)
        
        return best_gesture, confidence
    
    def save_model(self):
        os.makedirs('models', exist_ok=True)
        
        with open(self.scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.gesture_centroids, f)
    
    def load_model(self):
        try:
            with open(self.scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            
            with open(self.model_path, 'rb') as f:
                self.gesture_centroids = pickle.load(f)
            
            print("Modelo carregado com sucesso!")
        except Exception as e:
            print(f"Erro ao carregar modelo: {e}")
            self.train_simple_model()
    
    def get_gesture_description(self, gesture_letter):
        return self.libras_alphabet.get(gesture_letter, "Gesto desconhecido")
