# Solução Rápida - Erro de Instalação no Windows com Python 3.12

## O Problema

Você recebeu este erro ao tentar instalar as dependências:
```
pip._vendor.pyproject_hooks._impl.BackendUnavailable: Cannot import 'setuptools.build_meta'
```

## A Causa

NumPy 1.24.3 **não tem suporte para Python 3.12**. O pip tenta compilar do código-fonte, mas falta o `setuptools`.

## A Solução (3 passos)

### Passo 1: Delete o venv antigo (se criou um)
```powershell
Remove-Item -Recurse -Force venv
```

### Passo 2: Crie um novo venv
```powershell
python -m venv venv
venv\Scripts\activate
```

### Passo 3: Instale com o requirements.txt ATUALIZADO
```powershell
pip install -r requirements.txt
```

## O que mudou?

O arquivo `requirements.txt` foi atualizado:

**Antes:**
```
numpy==1.24.3  ← Não funciona com Python 3.12
```

**Depois:**
```
numpy>=1.26.0  ← Funciona com Python 3.12
```

## Pronto!

Agora execute:
```powershell
python main.py
```

## Se ainda não funcionar

Se receber erro de permissão ou outro problema:

```powershell
python -m pip install --upgrade pip
pip install --upgrade setuptools wheel
pip install -r requirements.txt
```

## Resumo das Versões Agora Compatíveis

| Pacote | Versão | Python 3.12 |
|--------|--------|-------------|
| opencv-python | 4.8.1.78 | ✓ |
| mediapipe | 0.10.13 | ✓ |
| numpy | 1.26.0+ | ✓ |
| scikit-learn | 1.3.2 | ✓ |

Tudo funcionará agora!
