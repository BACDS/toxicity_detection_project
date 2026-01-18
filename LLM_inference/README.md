# LLM Inference – Génération et Classification de Textes

Ce projet présente un pipeline d’inférence avec des **Large Language Models (LLM)** à l’aide de la librairie **Hugging Face Transformers**.  
Le notebook est centré sur l’utilisation de modèles pré-entraînés pour effectuer des tâches de **génération de texte** et/ou de **classification**, sans phase de fine-tuning.

---

## Objectifs du notebook

- Charger et utiliser un LLM pré-entraîné  
- Effectuer de l’inférence sur des données textuelles  
- Gérer efficacement la tokenisation et le batching  
- Exploiter l’accélération GPU si disponible  
- Tester différents paramètres d’inférence (température, longueur de génération, etc.)

---

## Modèles utilisés

- **Famille** : modèles Hugging Face (LLaMA, GPT-like ou équivalent selon configuration)
- **Usages** :
  - Génération de texte
  - Classification ou scoring
- **Mode** : Inférence uniquement (pas d’entraînement)

---

## Contenu du notebook

1. **Installation et imports**
   - `transformers`
   - `torch`
   - `datasets`

2. **Chargement du modèle**
   - Modèle et tokenizer
   - Gestion automatique du device (CPU / GPU)

3. **Prétraitement des données**
   - Nettoyage des textes
   - Tokenisation

4. **Inférence**
   - Génération de texte
   - Paramètres ajustables :
     - `max_new_tokens`
     - `temperature`
     - `top_p`
     - `do_sample`

5. **Post-traitement**
   - Décodage des tokens
   - Analyse qualitative des résultats

---

## Paramètres d’inférence clés

- **Temperature** : contrôle la créativité des sorties  
- **Top-p (nucleus sampling)** : limite la distribution de probabilité  
- **Max tokens** : longueur maximale de génération  
- **Batch size** : impact sur la vitesse et la mémoire

---

## Dépendances

```bash
pip install torch transformers datasets accelerate
