# Resolver Conflitos de Dependências - NumPy

## Problema Detectado

Você tem pacotes instalados que requerem **NumPy 2.0+**:
- jax 0.8.1
- jaxlib 0.8.1
- opencv-contrib-python 4.12.0.88

Mas o projeto Libras estava tentando usar **NumPy 1.26.0**.

## Solução: Atualizar NumPy para 2.0+

### Passo 1: Atualizar NumPy
```powershell
pip install --upgrade numpy
```

Ou especificar versão:
```powershell
pip install numpy>=2.0
```

### Passo 2: Reinstalar Dependências do Projeto
```powershell
pip install -r requirements.txt --upgrade
```

### Passo 3: Verificar Instalação
```powershell
pip list | findstr numpy
pip list | findstr opencv
pip list | findstr mediapipe
```

Você deve ver:
```
numpy                    2.0.0 (ou superior)
opencv-python           4.8.1.78
mediapipe              0.10.13
scikit-learn           1.3.2
```

### Passo 4: Testar o Projeto
```powershell
python main.py
```

## Por que NumPy 2.0+ é melhor?

✓ Compatível com jax 0.8.1
✓ Compatível com jaxlib 0.8.1
✓ Compatível com opencv-contrib-python 4.12.0.88
✓ Compatível com mediapipe 0.10.13
✓ Compatível com opencv-python 4.8.1.78
✓ Compatível com scikit-learn 1.3.2
✓ Mais moderno e rápido

## Se Tiver Problemas

### Erro: "Cannot uninstall numpy"
```powershell
pip install --force-reinstall numpy>=2.0
```

### Erro: "Conflicting dependencies"
Limpe o cache do pip:
```powershell
pip cache purge
pip install -r requirements.txt --upgrade
```

### Erro: "Module not found"
Reinstale tudo:
```powershell
pip install -r requirements.txt --force-reinstall
```

## Arquivo requirements.txt Atualizado

```
opencv-python==4.8.1.78
mediapipe==0.10.13
numpy>=2.0
scikit-learn==1.3.2
```

A única mudança foi:
```diff
- numpy>=1.26.0
+ numpy>=2.0
```

Tudo pronto! Execute o projeto agora.
