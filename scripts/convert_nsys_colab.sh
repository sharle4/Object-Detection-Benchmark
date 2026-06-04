#!/usr/bin/env bash
# ==============================================================================
# convert_nsys_colab.sh — Script à exécuter sur Google Colab
# Convertit les fichiers .nsys-rep en SQLite et CSV exploitables.
# ==============================================================================

set -e

INPUT_FILE="../outputs_micro/nsys_report.nsys-rep"
OUTPUT_SQLITE="../outputs_micro/nsys_report.sqlite"

if [ ! -f "$INPUT_FILE" ]; then
    echo "Erreur : Le fichier $INPUT_FILE n'existe pas."
    echo "Veuillez d'abord générer la trace avec 'nsys profile ...'"
    exit 1
fi

echo "=========================================================="
echo " 1. Conversion de la trace en base de données SQLite..."
echo "=========================================================="
# nsys export va générer un fichier SQLite contenant toutes les tables d'événements
nsys export -t sqlite "$INPUT_FILE"
echo "-> Fichier SQLite généré : $OUTPUT_SQLITE"

echo ""
echo "=========================================================="
echo " 2. Génération des rapports statistiques (CSV)..."
echo "=========================================================="
# On génère également des CSV récapitulatifs (très pratiques pour Pandas)
# cuda_gpu_kern_sum : Temps total passé par kernel
# cuda_gpu_mem_time_sum : Temps passé en transferts mémoire (H2D, D2H)
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
           --format csv \
           --force-overwrite true \
           --output ../outputs_micro/nsys_stats \
           "$INPUT_FILE"

echo "-> Fichiers CSV générés dans outputs/nsys_stats_*.csv"
echo "=========================================================="
echo " Terminé ! Vous pouvez télécharger outputs/nsys_report.sqlite"
echo " et l'analyser avec le script Python local (analyze.py mis à jour)."
