import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs('outputs/charts', exist_ok=True)

# ---------------------------------------------------------
# 1. Pie Chart: Kernel Breakdown (Winograd vs SGEMM vs Others)
# ---------------------------------------------------------
kern_csv = 'outputs/nsys_stats_cuda_gpu_kern_sum.csv'
if os.path.exists(kern_csv):
    try:
        df_kern = pd.read_csv(kern_csv)
        # Identify categories
        time_winograd = df_kern[df_kern['Name'].str.contains('winograd', case=False, na=False)]['Time (%)'].sum()
        time_sgemm = df_kern[df_kern['Name'].str.contains('sgemm', case=False, na=False)]['Time (%)'].sum()
        time_elementwise = df_kern[df_kern['Name'].str.contains('elementwise', case=False, na=False)]['Time (%)'].sum()
        time_roi = df_kern[df_kern['Name'].str.contains('roi_align', case=False, na=False)]['Time (%)'].sum()
        time_other = 100.0 - (time_winograd + time_sgemm + time_elementwise + time_roi)
        
        labels = ['Winograd (Conv 3x3)', 'SGEMM (FP32 Linear/Conv 1x1)', 'Elementwise (ReLU/Add)', 'RoI Align', 'Autres']
        sizes = [time_winograd, time_sgemm, time_elementwise, time_roi, time_other]
        colors = ['#ff9999','#66b3ff','#99ff99','#ffcc99', '#c2c2f0']
        
        fig1, ax1 = plt.subplots(figsize=(8, 8))
        ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=140, textprops={'fontsize': 11})
        ax1.axis('equal')
        plt.title("Répartition du Compute GPU (Kernels matériels)")
        plt.tight_layout()
        plt.savefig('outputs/charts/nsys_kernels_pie.png')
        print("Saved nsys_kernels_pie.png")
    except Exception as e:
        print(f"Erreur Kernel Pie: {e}")

# ---------------------------------------------------------
# 2. Pie Chart: Memory Transfer Breakdown (H2D vs D2H)
# ---------------------------------------------------------
mem_csv = 'outputs/nsys_stats_cuda_gpu_mem_time_sum.csv'
if os.path.exists(mem_csv):
    try:
        df_mem = pd.read_csv(mem_csv)
        time_h2d = df_mem[df_mem['Operation'].str.contains('Host-to-Device', na=False)]['Time (%)'].sum()
        time_d2h = df_mem[df_mem['Operation'].str.contains('Device-to-Host', na=False)]['Time (%)'].sum()
        # the rest is memset or d2d
        time_other = 100.0 - (time_h2d + time_d2h)
        
        labels = ['Host-to-Device (H2D)', 'Device-to-Host (D2H)', 'Autres (D2D, Memset)']
        sizes = [time_h2d, time_d2h, time_other]
        colors = ['#ff9999','#66b3ff','#c2c2f0']
        
        fig2, ax2 = plt.subplots(figsize=(8, 8))
        ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90, textprops={'fontsize': 12})
        ax2.axis('equal')
        plt.title("Répartition du Temps de Transfert PCIe")
        plt.tight_layout()
        plt.savefig('outputs/charts/nsys_memory_pie.png')
        print("Saved nsys_memory_pie.png")
    except Exception as e:
        print(f"Erreur Memory Pie: {e}")

# ---------------------------------------------------------
# 3. Bar Chart: Lifecycle Pipeline (CPU -> H2D -> GPU -> D2H)
# ---------------------------------------------------------
# Values from unsaved earlier traces (Faster R-CNN R50 per image)
lifecycle_data = {
    'CPU Launch Overhead': 8.49,  # 849 ms / 100
    'Transfert H2D': 0.85,        # 85 ms / 100
    'Calcul GPU': 112.16,         # 11216 ms / 100
    'Transfert D2H': 0.02         # 1.7 ms / 100
}

fig3, ax3 = plt.subplots(figsize=(10, 4))
labels = list(lifecycle_data.keys())
values = list(lifecycle_data.values())
colors = ['#9467bd', '#8c564b', '#1f77b4', '#e377c2']

ax3.barh(labels, values, color=colors)
ax3.set_xlabel("Temps (ms) par image")
ax3.set_title("Pipeline d'exécution : Cycle de vie d'une Inférence")
ax3.invert_yaxis()  # top to bottom
for i, v in enumerate(values):
    ax3.text(v + 1, i, f"{v:.2f} ms", va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/charts/inference_lifecycle_bar.png')
print("Saved inference_lifecycle_bar.png")
