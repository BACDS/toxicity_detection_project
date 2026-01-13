## Data preprocessing

### Objectif
Préparer le dataset Jigsaw pour un fine-tuning multi-label de RoBERTa-base (toxicité). Le preprocessing vise deux objectifs :
1) produire des fichiers “processed” cohérents (train/test/labels) avec encodage stable ;
2) appliquer un nettoyage robuste au bruit et à l’obfuscation (URLs, HTML, emojis, caractères spéciaux, leet/variantes).

### Notebook source
Le pipeline ci-dessous correspond au notebook :
- Preprocessing (3).ipynb
Colab : <https://colab.research.google.com/drive/1iJzsCBySAuASluRE11AszVhbze3TOiJH?usp=sharing>

### Données en entrée (raw)
Fichiers utilisés :
- train.csv : id, comment_text, et 6 labels binaires
- test.csv : id, comment_text
- test_labels.csv : id, 6 labels ; certains exemples ont toxic = -1 (non annotés)

Encodage de lecture : utf-8-sig (compatible accents + BOM).

### Étapes réalisées

#### 1) Installation / imports (notebook)
Le notebook installe et importe plusieurs packages (unidecode, emoji, gensim, spacy, etc.). Pour ce projet, seuls unidecode/emoji/re sont réellement nécessaires au nettoyage texte ; gensim/spacy ne sont pas utilisés pour produire les CSV finaux.

#### 2) Chargement et assemblage des jeux
- Chargement de train.csv, test.csv et test_labels.csv depuis Google Drive.
- Fusion du test avec ses labels via un merge sur la colonne id : combined = merge(test, test_labels, on="id").
- Filtrage des lignes non annotées du test : suppression des exemples où toxic == -1.

#### 3) Contrôle qualité (sanity checks)
Fonctions de validation destinées à éviter des erreurs lors de la tokenisation :
- détection de valeurs None/NaN,
- vérification du type (string),
- détection de textes vides (ou uniquement espaces).

#### 4) Nettoyage texte : filter_text_v3 (pipeline principal)
Le notebook définit une fonction de nettoyage “complet” orientée robustesse et anti-obfuscation. Les opérations visibles dans le notebook incluent notamment :
- suppression d’URLs (http/https/www),
- suppression de balises HTML,
- suppression de puces/listes en début de ligne,
- normalisation des emojis en texte (emoji.demojize) puis normalisation,
- translittération/normalisation de caractères non ASCII (unidecode) pour réduire les variantes Unicode,
- réduction d’obfuscations fréquentes :
  - suppression de séparateurs/punctuations insérés entre lettres (ex: b.i.t.c.h -> bitch),
  - détection/traitement de mots contenant à la fois lettres et chiffres (leet-speak),
  - normalisation de certains acronymes/patterns (ex: kys, stfu, lmao),
- nettoyage de caractères hors set autorisé (conservation typique de lettres/chiffres/espaces et ponctuation simple),
- normalisation des espaces (collapse whitespace) et strip.

Tests manuels inclus dans le notebook sur des exemples (URLs, HTML, emojis, obfuscation).

#### 5) Application du nettoyage + filtrage final
- Application du nettoyage au champ comment_text sur train et sur combined (test+labels).
- Suppression des lignes dont comment_text devient vide après nettoyage (train et test).
- Re-exécution des contrôles qualité après nettoyage.

#### 6) Export des fichiers “processed”
Les sorties sont écrites sur Google Drive :

- train_processed.csv
  Chemin : /content/drive/MyDrive/data/processed/train_processed.csv
  Contenu : train nettoyé avec comment_text + labels (6 colonnes).

- test_processed.csv
  Chemin : /content/drive/MyDrive/data/processed/test_processed.csv
  Contenu : id + comment_text (texte uniquement).

- test_labels_processed.csv
  Chemin : /content/drive/MyDrive/data/processed/test_labels_processed.csv
  Contenu : id + 6 labels binaires (alignés avec test_processed via id).
  Remarque : les lignes non annotées (toxic=-1) ont été retirées avant export.

### Chemins (références projet)
- DATA_PATH = /content/drive/MyDrive/data/processed/train_processed.csv
- TEST_PATH = /content/drive/MyDrive/data/processed/test_processed.csv
- TEST_LABELS_PATH = /content/drive/MyDrive/data/processed/test_labels_processed.csv
- TEST_1K = /content/drive/MyDrive/data/processed/test_processed_sample_1k_seed42.csv (generé lors de l'inférence via LLM)

### Reproductibilité
- Seed globale utilisée dans le projet : 42 (splits/échantillonnage quand applicable).
- Les exports utilisent utf-8-sig pour éviter les corruptions d’accents à la réouverture.