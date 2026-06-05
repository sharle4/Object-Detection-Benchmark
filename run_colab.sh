#!/usr/bin/env bash
# ==============================================================================
# run_colab.sh — Script d'installation et d'exécution pour Google Colab (T4)
# ==============================================================================

set -euo pipefail

echo "=========================================================="
echo " Object Detection Profiling - Configuration & Téléchargement"
echo "=========================================================="

echo "[1/4] Installation des dépendances Python..."
pip install -r requirements.txt -q

echo "[2/4] Téléchargement du dataset COCO val2017..."
# Téléchargement des images (1 Go) et annotations (241 Mo)
if [ ! -d "val2017" ]; then
    echo "-> Téléchargement de val2017.zip..."
    wget -c -q http://images.cocodataset.org/zips/val2017.zip
    echo "-> Extraction..."
    unzip -q val2017.zip
    rm val2017.zip
else
    echo "-> Dataset val2017 déjà présent."
fi

if [ ! -d "annotations" ]; then
    echo "-> Téléchargement de annotations_trainval2017.zip..."
    wget -c -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip
    echo "-> Extraction..."
    unzip -q annotations_trainval2017.zip
    rm annotations_trainval2017.zip
else
    echo "-> Annotations COCO déjà présentes."
fi

echo "[3/4] Vérification de NVIDIA Nsight Systems (nsys)..."
if ! command -v nsys &> /dev/null; then
    echo "-> nsys introuvable. Installation..."
    apt-get update -qq
    # plusieurs versions dispo, on prend la plus récente possible
    if apt-get install -y -qq nsight-systems-2024.6.2 2>/dev/null; then
        echo "-> nsys installé avec succès (version 2024.6.2)."
    elif apt-get install -y -qq nsight-systems-2024.5.1 2>/dev/null; then
        echo "-> nsys installé avec succès (version 2024.5.1)."
    elif apt-get install -y -qq nsight-systems-2023.4.4 2>/dev/null; then
        echo "-> nsys installé avec succès (version 2023.4.4)."
    else
        # Fallback générique
        apt-get install -y -qq nsight-systems 2>/dev/null || echo "-> Installation nsys échouée (mode kernel hardware non garanti)."
    fi
else
    echo "-> nsys installé."
fi

echo "[3.5/4] Vérification des permissions Nsight Compute (ncu)..."
if command -v ncu &> /dev/null; then
    echo "-> ncu détecté. ATTENTION : Sur Google Colab, ncu peut échouer en raison des restrictions matérielles (perf_event_paranoid). Si l'analyse ncu plante, reposez-vous exclusivement sur la trace nsys qui requiert moins de privilèges."
else
    echo "-> ncu non installé par défaut. L'analyse matérielle reposera sur nsys."
fi

echo "[4/4] Test du pipeline Python (Mode Mock - 5 images)..."
python -m src.main --coco-root ./val2017 --coco-ann ./annotations/instances_val2017.json --mock

echo ""
echo "=========================================================="
echo " Configuration terminée."
echo ""
echo "🔥 Pour lancer le profilage académique complet (Latence + mAP + Macro) :"
echo " python -m src.main --coco-root ./val2017 --coco-ann ./annotations/instances_val2017.json --model all --opt none"
echo ""
echo "⚡ Pour tester une optimisation (ex: AMP / FP16) :"
echo " python -m src.main --coco-root ./val2017 --coco-ann ./annotations/instances_val2017.json --model faster_rcnn_r50 --opt amp"
echo ""
echo "🔬 Pour lancer le profilage matériel Nsight Systems (Micro-Profiling) :"
echo " nsys profile -t cuda,nvtx,osrt -o /content/nsys_report --force-overwrite true python -m src.main --coco-root ./val2017 --coco-ann ./annotations/instances_val2017.json --model faster_rcnn_r50 --opt fuse_bn --mock"
echo "=========================================================="
