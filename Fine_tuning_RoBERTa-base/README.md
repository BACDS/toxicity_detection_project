# Fine-tuning de RoBERTa-base – Toxicity detection

Ce dossier contient l’ensemble des notebooks et scripts relatifs au **fine-tuning du modèle RoBERTa-base** pour la **détection de toxicité multi-label** sur le dataset Google Jigsaw.

Contrairement à la baseline LLM utilisée en zero-shot, ce modèle est **entraîné spécifiquement sur la tâche**, avec pour objectif d’améliorer significativement les performances de classification tout en garantissant un **temps d’inférence compatible avec un usage en production**.

---

## Objectifs

Les objectifs de cette partie du projet sont les suivants :

- entraîner un modèle Transformer spécialisé pour la détection de toxicité,
- gérer explicitement le **déséquilibre des classes**,
- optimiser les hyperparamètres d’entraînement,
- comparer les performances avec une baseline LLM,
- analyser le comportement du modèle à l’aide de méthodes d’interprétabilité,
- mesurer précisément les temps de latence à l’inférence.

---

## Modèle utilisé

- **Architecture** : RoBERTa-base  
- **Framework** : Hugging Face Transformers  
- **Type de tâche** : classification de séquence multi-label  
- **Sortie** : un logit par label de toxicité  

Les six labels prédits sont :
- `toxic`
- `severe_toxic`
- `obscene`
- `threat`
- `insult`
- `identity_hate`

La couche de sortie est configurée pour une **Binary Cross-Entropy avec logits**, adaptée aux problèmes multi-label.

---

## Prétraitement et tokenisation

Les textes utilisés pour l’entraînement et l’inférence sont issus du pipeline de prétraitement commun au projet :

- nettoyage et normalisation des textes,
- gestion des formes d’obfuscation (leet speak, symboles, emojis),
- tokenisation à l’aide du tokenizer Hugging Face associé à RoBERTa.

Les séquences sont tronquées ou paddées à une **longueur maximale de 256 tokens**, valeur choisie afin de couvrir environ 95 % des exemples positifs du dataset.

---

## Gestion du déséquilibre des classes

Le dataset Jigsaw présente un **fort déséquilibre entre les labels**, certains étant extrêmement rares (par exemple `threat` ou `identity_hate`).

Afin de limiter ce biais, la fonction de perte utilisée lors de l’entraînement est une **Binary Cross-Entropy pondérée**, où chaque label est associé à un poids proportionnel à sa fréquence dans le jeu d’entraînement.

Cette pondération permet :
- de pénaliser davantage les erreurs sur les classes rares,
- d’améliorer le rappel sans dégrader excessivement la précision.

---

## Entraînement et optimisation des hyperparamètres

L’entraînement est réalisé à l’aide de l’API `Trainer` de Hugging Face.

Une **recherche d’hyperparamètres** est effectuée avec **Optuna**, en se concentrant sur :
- le *learning rate*,
- la *batch size*.

La sélection du meilleur modèle repose sur le **F1-score pondéré**, métrique principale du projet.

Les autres hyperparamètres (optimiseur, scheduler, nombre d’époques, seed) sont fixés afin de garantir la reproductibilité.

---

## Inférence et évaluation

Après le fine-tuning, le modèle est évalué sur :

- un **sous-ensemble de test de 2 000 exemples** (identique à celui utilisé pour la baseline LLM),
- l’**ensemble complet du jeu de test**.

Les métriques calculées incluent :
- accuracy,
- F1-macro,
- F1-micro,
- F1 pondéré,
- F1-score par label.

Cette double évaluation permet :
- une comparaison équitable avec le LLM,
- une estimation plus fiable des performances globales du modèle.

---

## Mesure des latences

Les temps d’inférence sont mesurés en conditions proches d’un usage API :

- `batch_size = 1`,
- inférence exemple par exemple.

Les statistiques suivantes sont reportées :
- moyenne,
- médiane,
- percentiles (p95, p99),
- minimum et maximum.

Ces mesures permettent de comparer directement la **latence du modèle fine-tuné** à celle de la baseline LLM.

---

## Interprétabilité du modèle

Afin de mieux comprendre les décisions du modèle, une analyse d’interprétabilité est menée à l’aide de **Layer Integrated Gradients** (Captum).

Cette méthode permet :
- d’identifier les tokens ayant le plus d’influence sur chaque label,
- de vérifier que le modèle s’appuie sur des signaux linguistiques plausibles,
- de détecter d’éventuels comportements indésirables ou biais lexicaux.

Les attributions sont agrégées sur plusieurs exemples afin d’obtenir une vision globale du comportement du modèle.

---

## Reproductibilité

Toutes les expériences sont réalisées avec :

- une graine fixe (`seed = 42`),
- des splits déterministes,
- des configurations d’entraînement et d’inférence constantes.

Les résultats obtenus peuvent ainsi être reproduits à partir de ce dossier.

---

## Dépendances

```bash
pip install torch transformers datasets accelerate scikit-learn optuna matplotlib captum
