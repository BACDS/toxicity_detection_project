## Data preprocessing
Colab : <https://colab.research.google.com/drive/1iJzsCBySAuASluRE11AszVhbze3TOiJH?usp=sharing>
### Objectif
Préparer le dataset Jigsaw pour un fine-tuning multi-label de **RoBERTa-base** sur la détection de toxicité. La sortie du preprocessing est :
- `train_processed.csv` (texte + labels)
- `test_processed.csv` (texte)
- `test_labels_processed.csv` (labels alignés sur le test)
- `test_processed_sample_1k_seed42.csv` (id + texte) pour évaluations spécifiques

### Données en entrée
Schéma attendu :
- `id`
- `comment_text`
- labels binaires : `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`

### Étapes de preprocessing

#### 1) Chargement robuste (encodage)
- Lecture CSV en `utf-8` pour préserver les accents.
- Remplacement des `NaN` de `comment_text` par chaîne vide.
- Conversion des labels en `{0,1}` (clip) pour garantir un format stable.

#### 2) Nettoyage du texte (minimal et conservateur)
Choix volontaire : éviter un nettoyage agressif pour ne pas détruire des signaux utiles (ponctuation, insultes, orthographe, obfuscations).
Opérations typiques :
- normalisation des espaces
- suppression des lignes vides
- pas de suppression systématique de caractères spéciaux/Unicode

#### 3) Validation du mapping colonnes → labels
Ordre des labels imposé :
LABELS = ["toxic","severe_toxic","obscene","threat","insult","identity_hate"]

Construction d’un champ `labels` (vecteur longueur 6) pour l’entraînement multi-label.

#### 4) Split train / validation reproductible
- Split déterministe avec seed=42.
- Stratification sur `toxic` (label dominant) pour stabiliser la proportion de positifs.

#### 5) Exports (fichiers “processed”)
- `train_processed.csv` : `id`, `comment_text`, labels (et/ou `labels` vectorisé selon implémentation)
- `test_processed.csv` : `id`, `comment_text`
- `test_labels_processed.csv` : `id`, labels
- `test_processed_sample_1k_seed42.csv` : échantillon de 1000 lignes (seed=42)

### Sorties (paths utilisés dans le projet)
- DATA_PATH = /content/drive/MyDrive/data/processed/train_processed.csv
- TEST_PATH = /content/drive/MyDrive/data/processed/test_processed.csv
- TEST_LABELS_PATH = /content/drive/MyDrive/data/processed/test_labels_processed.csv
- TEST_1K = /content/drive/MyDrive/data/processed/test_processed_sample_1k_seed42.csv


### Notes de reproductibilité
- Seed globale : 42 (split + échantillonnage).
- Exécution sur Google Colab.