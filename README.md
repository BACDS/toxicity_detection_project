# Détection de toxicité – Projet final NLP & IA générative

Ce dépôt contient un **système complet de machine learning pour la détection multi-label de toxicité dans le texte**, développé dans le cadre du *projet final de Traitement Automatique du Langage Naturel (NLP)*.

Le projet s’appuie sur le **jeu de données Google Jigsaw – Toxic Comment Classification** et vise à concevoir un système de ML **quasi prêt pour la production**, allant bien au-delà d’un simple entraînement de modèle, en abordant notamment les aspects suivants : **évaluation, latence, explicabilité, robustesse et reproductibilité**.

---

## Présentation du projet

La détection de la toxicité en ligne est une tâche NLP complexe en raison de :
- un fort déséquilibre des classes,
- des interprétations dépendantes du contexte (ironie, sarcasme, citations),
- des stratégies d’obfuscation délibérées utilisées pour contourner les systèmes de modération.

Dans ce projet, la toxicité est modélisée comme un **problème de classification multi-label**, où un même commentaire peut appartenir simultanément à plusieurs catégories :
- `toxic`
- `severe_toxic`
- `obscene`
- `threat`
- `insult`
- `identity_hate`

Deux approches de modélisation principales sont explorées et comparées :
1. Un **Large Language Model (LLM)** utilisé comme baseline en zero-shot.
2. Un **modèle RoBERTa-base fine-tuné**, entraîné spécifiquement sur le jeu de données.

---

## Structure du dépôt

```text
toxicity_detection_project/
├── data/                 
│   └── processed/              # Jeux de données prétraités (entraînement et test)
│   └── raw/                   # Jeux de donnée brut
│   └── tokenized/             # Jeu de donnée tokenizé mis sur disque pour l'entrainement
├── LLM_inference/              # Inférence baseline avec LLM (Mistral 7B) avec les pred & metrics
├── Fine_tuning_RoBERTa-base/    # Fine-tuning, inférence et analyses RoBERTa avec les pred & metrics
├── interpretabilité/            # Contient l'interpretabilité du modèle avec les tokens les plus utile à la classification
├── roberta-jigsaw-finetuned_optuna_best/ #Modèle fine tuné + ModelCard
├── API/                         # Exposition du modèle via API + robustesse au jailbreaking
├── README.md                   # Présentation du projet
```
## Méthodologie

Le projet suit le pipeline méthodologique suivant :

### 1. Prétraitement des données
- Nettoyage et normalisation du texte
- Gestion des schémas d’obfuscation (leet speak, emojis, substitutions par symboles)
- Tokenisation à l’aide des tokenizers Hugging Face

### 2. Baseline LLM
- Classification multi-label en zero-shot à l’aide d’un modèle **Mistral 7B Instruct** quantifié
- Prompting strict basé sur un format JSON afin de garantir des sorties facilement exploitables
- Évaluation sur un sous-ensemble déterministe du jeu de test

### 3. Fine-tuning de RoBERTa-base
- Modélisation de la tâche comme une classification de séquences multi-label
- Utilisation d’une fonction de perte pondérée pour gérer le déséquilibre des classes
- Optimisation des hyperparamètres via **Optuna**

### 4. Évaluation et comparaison
- Métriques de performance : **macro-F1, micro-F1 et F1 pondéré**
- Mesures détaillées de latence d’inférence
- Comparaison directe entre la baseline LLM et le modèle RoBERTa fine-tuné

### 5. Explicabilité
- Analyse des attributions au niveau des tokens à l’aide de **Integrated Gradients (Captum)**

### 6. Analyse de robustesse
- Expériences de jailbreaking
- Tests d’obfuscation afin d’évaluer la résilience des modèles face à des attaques adversariales simples

---

## Reproductibilité

Toutes les expériences ont été conduites avec :
- une graine aléatoire fixe (`seed = 42`),
- un échantillonnage déterministe des sous-ensembles de données,
- des configurations cohérentes de prétraitement et de tokenisation.

Les détails matériels ainsi que l’environnement d’exécution sont documentés dans le rapport final du projet.

---

## Utilisation du dépôt

Ce dépôt est organisé autour de **notebooks Jupyter**, chacun correspondant à une étape spécifique du pipeline.

- Pour explorer la **baseline LLM** :  
  `LLM_inference/LLM_inference.ipynb`

- Pour reproduire le **fine-tuning et l’inférence de RoBERTa** :  
  `Fine_tuning_RoBERTa-base/Fine_tuning&Inference.ipynb`

- Les jeux de données prétraités sont disponibles dans :  
  `data/processed/Preprocessing.ipynb`

- l'analyse du jeu de donnée brut avant traitement : 
  `data/Analyse_du_dataset.ipynb`

- l'interpretabilité du modèle fine tune :
  `interpretabilité/Explainability.ipynb`

Chaque dossier contient un README dédié expliquant comment exécuter les notebooks associés.

Seul le dossier API n'utilise pas de jupyter, pour son utilisation, veuillez consulter son README.

---

## Résultats (vue d’ensemble)

- La baseline LLM obtient une bonne précision globale mais présente un rappel faible pour les classes toxiques rares ainsi qu’une latence élevée.
- Le modèle RoBERTa fine-tuné améliore significativement les scores F1 sur l’ensemble des catégories de toxicité, tout en étant **beaucoup plus rapide à l’inférence**.
- Les analyses d’explicabilité montrent que le modèle s’appuie sur des indices linguistiques pertinents liés à la toxicité.
- Les expériences de jailbreaking révèlent des vulnérabilités persistantes, ouvrant la voie à de futures améliorations.

Les résultats détaillés, graphiques et analyses sont présentés dans le rapport final du projet.

---

## Limites et perspectives

Malgré de bonnes performances, certaines limites subsistent :
- une sensibilité aux schémas d’obfuscation rares ou émergents,
- l’absence d’évaluation explicite de l’équité entre groupes démographiques,
- un manque de calibration des seuils de décision selon les politiques de modération.

Les travaux futurs pourraient inclure l’analyse des biais, la compression de modèles, des optimisations pour le déploiement ainsi que des stratégies d’entraînement adversarial.

---

## Auteurs

- **Nourhene MEKHMOUKH**
- **Balthasar SAUBOT**
- **Oumyma NOUARI**

ESIEA – Traitement Automatique du Langage Naturel & Intelligence Artificielle Générative

