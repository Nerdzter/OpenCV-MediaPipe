# Detecção de Gestos em Libras - EM DESENVOLVIMENTO



Este é um projeto de detecção de gestos em Linguagem de Sinais Brasileira (Libras) utilizando MediaPipe e OpenCV.

## Correções Realizadas

1. **Inicialização do dicionário `gesture_centroids`**: Agora é inicializado como vazio no `__init__` para evitar erros de atributo não encontrado.

2. **Tratamento de features**: Melhorado o tratamento de arrays para garantir que as features sejam processadas corretamente pelo `StandardScaler`.

3. **Tratamento de erros**: Adicionado melhor tratamento de exceções no método `recognize()`.

## Instalação

### Sem Ambiente Virtual (Recomendado para testes)

```bash
pip install -r requirements.txt
python main.py
```

### Com Ambiente Virtual

```bash
python -m venv venv
source venv/bin/activate  # No Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Testando MediaPipe

Antes de executar o programa principal, você pode testar se o MediaPipe está funcionando corretamente:

```bash
python test_mediapipe.py
```

Este script irá:
- Carregar o MediaPipe
- Abrir a câmera
- Capturar 30 frames
- Detectar mãos em tempo real
- Exibir o resultado do teste

## Uso

Execute o programa principal:

```bash
python main.py
```

### Controles

- **q**: Sair da aplicação
- **s**: Mostrar/ocultar landmarks (pontos de referência da mão)

## Estrutura do Projeto

```
libras_hand_detection_fixed/
├── main.py                      # Aplicação principal
├── gesture_recognizer.py        # Módulo de reconhecimento de gestos
├── test_mediapipe.py           # Script de teste do MediaPipe
├── requirements.txt            # Dependências do projeto
└── README.md                   # Este arquivo
```

## Dependências

- **opencv-python**: Processamento de imagem e captura de vídeo
- **mediapipe**: Detecção de mãos e landmarks
- **numpy**: Operações numéricas
- **scikit-learn**: Normalização de dados (StandardScaler)

## Solução de Problemas

### Erro: "ModuleNotFoundError: No module named 'sklearn'"

Instale as dependências:
```bash
pip install -r requirements.txt
```

### Erro: "Câmera não encontrada"

- Verifique se a câmera está conectada
- Verifique se nenhum outro programa está usando a câmera
- Tente executar `test_mediapipe.py` para diagnosticar

### Baixa taxa de FPS

- Reduza a resolução da câmera em `main.py`
- Desative a exibição de landmarks (pressione 's')
- Feche outros programas que usam muitos recursos

## Notas

- O modelo de reconhecimento de gestos é treinado automaticamente na primeira execução
- Os dados do modelo são salvos em `models/gesture_model.pkl` e `models/scaler.pkl`
- O projeto detecta apenas uma mão por vez (configurável em `max_num_hands`)

## Autor

Projeto de detecção de gestos em Libras com MediaPipe e OpenCV.

[Nayderson Silva de Oliveira]
[Arthur Felipe dos Santos] 
