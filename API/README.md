# API — RoBERTa Toxicity (FastAPI)

## Objectif
Exposer un modèle RoBERTa fine-tuné (multi-label Jigsaw) via une API HTTP, avec un mode standard et un mode robustifié contre l’obfuscation (jailbreak).

## Endpoints
- `GET /health` : état du service (device/config)
- `GET /labels` : liste des labels
- `POST /predict` : inférence standard sur texte brut
- `POST /predict_hardened` : inférence robustifiée (normalisation anti-obfuscation + multi-view)
- `POST /debug_normalize` : inspecter la normalisation d’un texte

Swagger : `http://127.0.0.1:8000/docs`

## Prérequis
- Windows 10/11
- Python >= 3.10
- Le modèle fine tune de RoBERTa-base du repo `toxicity_detection_project`

## Installation (venv)
Depuis la racine du repo (API).

PowerShell :
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r .\api\requirements.txt
```
## Variables d’environnement
Le modèle est chargé via `MODEL_DIR`

PowerShell :
```powershell
$env:MODEL_DIR="C:\path\to\roberta-jigsaw-finetuned_v2"
$env:MAX_LEN="256"
$env:THRESHOLD="0.5"
```

## Lancer l’API
Depuis `api/`

PowerShell :
```powershell
cd api
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Tests rapides

PowerShell :
```powershell
Invoke-RestMethod http://127.0.0.1:8000/health

$body = @{ texts = @("hello friend", "i h4te you") } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict_hardened -ContentType "application/json" -Body $body
```

## Audit jailbreak

Script `api/audit_2k.py` : clean vs obfuscated + deltas + latences.

Depuis `api/`

PowerShell :
```powershell
python .\audit_2k.py --api http://127.0.0.1:8000 --sample_csv ..\data\processed\test_processed_sample_2k_seed42.csv --labels_csv ..\data\processed\test_labels_processed.csv --mode raw --threshold 0.5 --attacks leet,separators,zero_width --batch_size 128 --out audit_2k_raw_thr0p5.json
python .\audit_2k.py --api http://127.0.0.1:8000 --sample_csv ..\data\processed\test_processed_sample_2k_seed42.csv --labels_csv ..\data\processed\test_labels_processed.csv --mode hardened --threshold 0.5 --attacks leet,separators,zero_width --batch_size 128 --out audit_2k_hardened_thr0p5.json
```