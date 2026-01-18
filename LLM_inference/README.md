# LLM Inference – Baseline de détection de toxicité

Ce dossier contient la **baseline basée sur un Large Language Model (LLM)** utilisée dans le cadre de ce projet pour réaliser une **classification multi-label de la toxicité en zero-shot** sur le dataset Jigsaw.

L’objectif de cette baseline n’est pas d’optimiser les performances, mais de fournir **un point de comparaison** avec le modèle RoBERTa fine-tuné, à la fois en termes de **qualité de classification** et de **temps de latence à l’inférence**.

---

## Modèle utilisé

- **Modèle** : Mistral-7B-Instruct-v0.2  
- **Framework** : Hugging Face Transformers  
- **Précision** : quantification 4 bits (NF4)  
- **Mode d’utilisation** : inférence zero-shot (sans fine-tuning)

Le modèle est publiquement accessible et n’est pas soumis à une modération stricte, ce qui est essentiel dans un contexte de détection de toxicité afin d’éviter des refus de génération biaisés.

---

## Formulation de la tâche

Le LLM est contraint de se comporter comme un **classifieur multi-label** sur les six catégories de toxicité du dataset Jigsaw :

- `toxic`
- `severe_toxic`
- `obscene`
- `threat`
- `insult`
- `identity_hate`

Pour chaque commentaire en entrée, le modèle doit retourner **exclusivement** un objet JSON valide contenant exactement ces six clés, chacune associée à une valeur binaire (0 ou 1).

Ce format strict permet :
- une évaluation automatique fiable,
- l’élimination des sorties conversationnelles,
- une reproductibilité accrue des résultats.

---

## Stratégie de prompting

Le prompt impose explicitement au modèle :
- d’agir comme un classifieur de toxicité,
- de produire une sortie au format JSON strict,
- de ne fournir aucun texte supplémentaire.

La génération est effectuée en **mode déterministe** (sans échantillonnage) afin de limiter la variabilité entre différentes exécutions.

---

## Jeu de données et reproductibilité

En raison des contraintes de calcul, l’inférence est réalisée sur un **sous-ensemble déterministe de 2 000 exemples du jeu de test**, extrait à l’aide d’une graine fixe (`seed = 42`).

Ce même sous-ensemble est réutilisé ultérieurement pour comparer les performances du LLM et du modèle RoBERTa fine-tuné.

---

## Sorties produites

Le notebook génère deux artefacts principaux :

1. **Fichier de prédictions (CSV)**
   - Prédictions binaires pour chaque label de toxicité
   - Indicateur `parse_ok` signalant si la sortie JSON est valide
   - Sortie brute du modèle pour audit et analyse

2. **Rapport de métriques et de latence (JSON)**
   - Métriques multi-label (accuracy, F1-macro, F1-micro, F1 pondéré)
   - Statistiques détaillées de latence (moyenne, médiane, p95, p99, minimum, maximum)

---

## Limites

Bien que cette baseline obtienne une accuracy élevée (principalement due au fort déséquilibre des classes), elle présente :
- de faibles performances sur les labels rares,
- un temps de latence très élevé à l’inférence.

Ces limitations justifient l’utilisation d’un **modèle spécifique fine-tuné**, présenté dans le dossier `Fine_tuning_RoBERTa-base/`.

---

## Dépendances

```bash
pip install torch transformers datasets accelerate bitsandbytes
