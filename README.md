# Ultra-High-Speed Object Detection via Aggressive Quantization and Inference Optimization

current initial structure : 
.
├── infra/          
├── utils/          # protocole bench commun (loop image ×1000, mAP, profiling)
├── models/
│   ├── yolo/       
│   ├── twostage/   
│   ├── onestage/   
│   └── detr/       
├── optim/
├── results/        # CSV/JSON bench, traces nsys

what to do next : 
benchmark different models and see the 'faster' and more efficient ones on a T4 GPU (Google Colab)