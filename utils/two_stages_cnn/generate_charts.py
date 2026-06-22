import json
import os
import matplotlib.pyplot as plt
import numpy as np

os.makedirs('outputs/charts', exist_ok=True)

models = {
    'faster_rcnn_r50_results.json': 'Faster R-CNN R50',
    'faster_rcnn_r50_v2_results.json': 'Faster R-CNN V2',
    'mask_rcnn_r50_results.json': 'Mask R-CNN'
}

data = {}

for filename, model_name in models.items():
    path = os.path.join('outputs', filename)
    if os.path.exists(path):
        with open(path, 'r') as f:
            d = json.load(f)
            data[model_name] = d['macro_profiling_ms']

# 1. Bar Chart for Sub-modules
if data:
    labels = list(data.keys())
    
    # Extract times
    backbone_times = [data[m].get('backbone', 0) for m in labels]
    fpn_times = [data[m].get('fpn', 0) for m in labels]
    rpn_times = [data[m].get('rpn', 0) for m in labels]
    roi_head_times = [data[m].get('roi_head', 0) for m in labels]
    
    x = np.arange(len(labels))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    rects1 = ax.bar(x - 1.5*width, backbone_times, width, label='Backbone', color='#1f77b4')
    rects2 = ax.bar(x - 0.5*width, fpn_times, width, label='FPN', color='#ff7f0e')
    rects3 = ax.bar(x + 0.5*width, rpn_times, width, label='RPN', color='#2ca02c')
    rects4 = ax.bar(x + 1.5*width, roi_head_times, width, label='RoI Head', color='#d62728')
    
    ax.set_ylabel('Latence par composant (ms)')
    ax.set_title('Décomposition des temps d\'inférence par sous-module (Batch Size 1)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    fig.tight_layout()
    plt.savefig('outputs/charts/submodules_bar_chart.png')
    print("Saved submodules_bar_chart.png")

# 2. Hardware Bottlenecks (from traces)
# Values extracted from analyze_traces.py output on 100 images
hardware_data = {
    'Faster R-CNN R50': {'CPU Launch': 849.40, 'H2D Transfer': 84.61, 'D2H Transfer': 1.70, 'GPU Compute': 11215.98},
    'Faster R-CNN V2': {'CPU Launch': 658.62, 'H2D Transfer': 82.62, 'D2H Transfer': 1.72, 'GPU Compute': 15591.94},
    'Mask R-CNN': {'CPU Launch': 1490.35, 'H2D Transfer': 83.04, 'D2H Transfer': 69.81, 'GPU Compute': 11936.62}
}

# Convert totals (over 100 images) to per-image ms
for m in hardware_data:
    for k in hardware_data[m]:
        hardware_data[m][k] /= 100.0

fig, ax = plt.subplots(figsize=(10, 6))

labels = list(hardware_data.keys())
cpu_launch = [hardware_data[m]['CPU Launch'] for m in labels]
h2d = [hardware_data[m]['H2D Transfer'] for m in labels]
d2h = [hardware_data[m]['D2H Transfer'] for m in labels]

x = np.arange(len(labels))
width = 0.25

rects1 = ax.bar(x - width, cpu_launch, width, label='CPU Launch Overhead', color='#9467bd')
rects2 = ax.bar(x, h2d, width, label='H2D Transfer', color='#8c564b')
rects3 = ax.bar(x + width, d2h, width, label='D2H Transfer', color='#e377c2')

ax.set_ylabel('Temps (ms par image)')
ax.set_title('Coûts cachés d\'exécution : Overhead CPU & Transferts Mémoire')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)

fig.tight_layout()
plt.savefig('outputs/charts/bottlenecks_bar_chart.png')
print("Saved bottlenecks_bar_chart.png")
