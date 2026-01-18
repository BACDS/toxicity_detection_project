# Fine-tuning & Inference avec RoBERTa

Ce projet présente un pipeline complet de **fine-tuning** et d’**inférence** d’un modèle **RoBERTa** pour une tâche de **classification multi-labels** (ex. détection de toxicité dans des textes).

Le notebook couvre toutes les étapes : préparation des données, tokenisation, entraînement avec optimisation d’hyperparamètres, sauvegarde du modèle et inférence finale.

---

## 🎯 Objectifs du notebook

- Fine-tuner un modèle `roberta-base` pour une tâche de classification multi-labels  
- Optimiser les hyperparamètres d’entraînement  
- Évaluer les performances du modèle  
- Sauvegarder et réutiliser le modèle pour l’inférence  

---

## 🧠 Modèle

- **Base model** : `roberta-base`
- **Type de tâche** : Classification multi-labels
- **Framework** : Hugging Face `transformers`
- **Accélération** : `accelerate`

---

## 📂 Contenu du notebook

1. **Installation des dépendances**
   - `transformers`
   - `datasets`
   - `accelerate`
   - `optuna`
   - `ray[tune]`
   - `wandb`

2. **Configuration**
   - Imports
   - Fixation du seed pour la reproductibilité

3. **Chargement des données**
   - Jeux de données train / test
   - Préparation des labels multi-labels

4. **Estimation de la longueur maximale (`MAX_LEN`)**
   - Calcul basé sur le 95e percentile des longueurs tokenisées

5. **Split train / validation**
   - Stratification via une variable binaire (présence d’au moins un label positif)

6. **Tokenisation**
   - Tokenisation par batch
   - Sauvegarde du dataset tokenisé sur disque pour éviter les crashes mémoire

7. **Entraînement**
   - Fine-tuning de RoBERTa
   - Optimisation des hyperparamètres :
     - learning rate
     - batch size
     - nombre d’epochs
   - Pruning des essais non performants
   - Suivi avec Weights & Biases

8. **Entraînement final**
   - Réutilisation des meilleurs hyperparamètres
   - Sauvegarde du modèle entraîné

9. **Inférence**
   - Prédictions sur le jeu de test
   - Post-traitement des sorties du modèle

---

## 📊 Métriques

- **F1-score** (macro et/ou micro)
- Évaluation avec `scikit-learn`

---

## 🛠️ Dépendances

```bash
pip install -U ray[tune] wandb transformers datasets accelerate scikit-learn optuna matplotlib
