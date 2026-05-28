import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import json
import os

# 1. Create Scatter plot Latency vs mAP
data = {
    "Model": ["Faster R-CNN R50", "Faster R-CNN R50 V2 (R101)", "Mask R-CNN R50"],
    "mAP": [0.1484, 0.1841, 0.1498],
    "P50_Latency_ms": [116.94, 164.66, 143.68]
}

plt.figure(figsize=(8, 6))
plt.scatter(data["P50_Latency_ms"], data["mAP"], color=['blue', 'red', 'green'], s=100)

for i, txt in enumerate(data["Model"]):
    plt.annotate(txt, (data["P50_Latency_ms"][i], data["mAP"][i]), textcoords="offset points", xytext=(0,10), ha='center')

plt.title('Précision (mAP) vs Latence (P50) sur T4')
plt.xlabel('Latence P50 (ms)')
plt.ylabel('mAP (COCO)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('outputs/charts/latency_vs_map.png')
print("Scatter plot saved to outputs/charts/latency_vs_map.png")

# 2. Extract Nsight Systems Data (Requires outputs/nsys_report.sqlite)
# Run scripts/convert_nsys_colab.sh on Colab first to generate this file.
db_path = 'outputs/nsys_report.sqlite'
if os.path.exists(db_path):
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        print("\n--- Analyse de la base de données Nsight Systems ---")
        
        # Query Kernel Execution Time
        cursor.execute("SELECT sum(end - start) FROM CUPTI_ACTIVITY_KIND_KERNEL;")
        kernel_time = cursor.fetchone()[0]
        
        # Query Memcpy Time (H2D)
        cursor.execute("SELECT sum(end - start) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind = 1;") # 1 usually H2D
        h2d_time = cursor.fetchone()[0]
        
        # Query Memcpy Time (D2H)
        cursor.execute("SELECT sum(end - start) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind = 2;") # 2 usually D2H
        d2h_time = cursor.fetchone()[0]
        
        print(f"Total Kernel Time (Compute): {kernel_time / 1e6:.2f} ms")
        print(f"Total H2D Memcpy Time: {h2d_time / 1e6:.2f} ms")
        print(f"Total D2H Memcpy Time: {d2h_time / 1e6:.2f} ms")
        
        print("\nTop 5 des Kernels CUDA les plus coûteux :")
        # Nsight SQLite stores names in StringIds table sometimes, or directly in CUPTI_ACTIVITY_KIND_KERNEL if demangledName is joined
        # A simpler query groups by shortName using the StringIds table
        query_top_kernels = """
            SELECT s.value AS kernel_name, 
                   COUNT(*) as calls, 
                   SUM(k.end - k.start) / 1000000.0 AS total_time_ms
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            LEFT JOIN StringIds s ON k.shortName = s.id
            GROUP BY kernel_name
            ORDER BY total_time_ms DESC
            LIMIT 5;
        """
        try:
            cursor.execute(query_top_kernels)
            top_kernels = cursor.fetchall()
            for row in top_kernels:
                print(f"  - {row[0]}: {row[2]:.2f} ms ({row[1]} appels)")
        except Exception as e:
            print("Note: Impossible de joindre la table StringIds (la structure SQLite peut varier selon la version de nsys).")
            
        conn.close()
        
    except Exception as e:
        print(f"Error querying sqlite: {e}")
else:
    print(f"\nFichier SQLite introuvable : {db_path}")
    print("Veuillez d'abord exécuter 'bash scripts/convert_nsys_colab.sh' sur Colab puis télécharger le .sqlite.")

