import argparse
import os
import torch
import sys
import subprocess

from src.utils import set_deterministic_seeds, export_json, format_standard_json, plot_macro_profiling
from src.data import get_deterministic_dataloader
from src.models import load_model, inject_profiling_hooks
from src.optimizations import apply_optimizations
from src.profiling import (
    run_warmup, 
    run_latency_benchmark, 
    run_map_benchmark, 
    run_macro_profiling
)

class Tee:
    def __init__(self, filename, mode="a"):
        self.file = open(filename, mode, encoding="utf-8")
        self.stdout = sys.stdout
        self.stderr = sys.stderr
        sys.stdout = self
        sys.stderr = self

    def close(self):
        if self.stdout is not None:
            sys.stdout = self.stdout
            self.stdout = None
        if self.stderr is not None:
            sys.stderr = self.stderr
            self.stderr = None
        if self.file is not None:
            self.file.close()
            self.file = None

    def write(self, data):
        self.file.write(data)
        if self.stdout is not None:
            self.stdout.write(data)

    def flush(self):
        self.file.flush()
        if self.stdout is not None:
            self.stdout.flush()

def parse_args():
    parser = argparse.ArgumentParser(description="Object Detection Profiling Pipeline")
    parser.add_argument("--model", type=str, default="faster_rcnn_r50", 
                        choices=["faster_rcnn_r50", "faster_rcnn_r50_v2", "mask_rcnn_r50", "all"],
                        help="Modèle à profiler")
    parser.add_argument("--opt", type=str, default="none",
                        choices=["none", "amp", "fuse_bn", "compile", "tensorrt", "amp_compile", "amp_fuse_bn", "ort_trt"],
                        help="Optimisation à appliquer")
    parser.add_argument("--coco-root", type=str, required=True, help="Chemin vers les images COCO val2017")
    parser.add_argument("--coco-ann", type=str, required=True, help="Chemin vers le fichier d'annotations JSON COCO")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Dossier de sortie")
    parser.add_argument("--num-images", type=int, default=2000, help="Nombre d'images pour le subset")
    parser.add_argument("--warmup", type=int, default=50, help="Nombre d'itérations de warmup")
    parser.add_argument("--mock", action="store_true", help="Run with 5 images pour test rapide")
    parser.add_argument("--nsys", action="store_true", help="Run with parameters optimized for Nsys profiling (Warmup: 10, Images: 15)")
    parser.add_argument("--nsys-internal", action="store_true", help=argparse.SUPPRESS)
    
    return parser.parse_args()

def run_nsys_conversion(report_base: str, output_dir: str, m: str, opt: str):
    filename_rep = f"nsys_report_{m}_{opt}.nsys-rep"
    rep_file_path = os.path.join(output_dir, filename_rep)
    if not os.path.exists(rep_file_path):
        print(f"[Conversion Error] File not found: {rep_file_path}")
        return

    print("\n==========================================================")
    print(" 1. Conversion de la trace en base de données SQLite...")
    print("==========================================================")
    cmd_export = [
        "nsys", "export",
        "-t", "sqlite",
        filename_rep
    ]
    print(f"Running: {' '.join(cmd_export)} (in {output_dir})")
    subprocess.run(cmd_export, cwd=output_dir, check=False)
    
    print("\n==========================================================")
    print(" 2. Génération des rapports statistiques (CSV)...")
    print("==========================================================")
    stats_output_base = f"nsys_stats_{m}_{opt}"
    cmd_stats = [
        "nsys", "stats",
        "--report", "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum",
        "--format", "csv",
        "--force-overwrite", "true",
        "--output", stats_output_base,
        filename_rep
    ]
    print(f"Running: {' '.join(cmd_stats)} (in {output_dir})")
    subprocess.run(cmd_stats, cwd=output_dir, check=False)
    print(f"-> Fichiers SQLite et CSV générés dans {output_dir}")
    print("==========================================================")

def run_nsys_subprocess(m: str, args, output_dir: str):
    opt_suffix = "baseline" if args.opt == "none" else args.opt
    report_base = os.path.join(output_dir, f"nsys_report_{m}_{opt_suffix}")
    cmd = [
        "nsys", "profile",
        "-t", "cuda,nvtx,osrt",
        "-o", report_base,
        "--force-overwrite", "true",
        sys.executable, "-m", "src.main",
        "--model", m,
        "--opt", args.opt,
        "--coco-root", args.coco_root,
        "--coco-ann", args.coco_ann,
        "--output-dir", output_dir,
        "--nsys",
        "--nsys-internal"
    ]
    if args.mock:
        cmd.append("--mock")
        
    print(f"\n[Nsys Subprocess] Running profiling for {m} with optimization {args.opt}")
    print(f"[Nsys Command]: {' '.join(cmd)}")
    
    # Start subprocess and pipe stdout/stderr to sys.stdout in real-time
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    
    while True:
        line = process.stdout.readline()
        if not line and process.poll() is not None:
            break
        if line:
            sys.stdout.write(line)
            sys.stdout.flush()
            
    rc = process.poll()
    print(f"[Nsys Subprocess] Exit code: {rc}")
    
    if rc == 0:
        run_nsys_conversion(report_base, output_dir, m, opt_suffix)
    else:
        print("[Nsys Subprocess] Profiling command failed, skipping conversion.")

def run_pipeline(model_name: str, args):
    print(f"\n{'='*50}\n Démarrage du pipeline pour : {model_name} (Opt: {args.opt})\n{'='*50}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print("ATTENTION: CUDA non détecté. Le profiling matériel sera invalide.")
    
    if args.mock:
        num_imgs_lat = 5
        num_imgs_macro = 2
        warmup_iters = 2
    elif args.nsys or args.nsys_internal:
        num_imgs_lat = 15
        num_imgs_macro = 15
        warmup_iters = 10
    else:
        num_imgs_lat = args.num_images
        num_imgs_macro = 100
        warmup_iters = args.warmup
    
    # 1. Setup & Data
    print("\n[Phase 1] Setup & Data Loading")
    set_deterministic_seeds(42)
    model = load_model(model_name, device)
    
    # Application des optimisations matérielles/logicielles
    model, exec_context = apply_optimizations(model, args.opt, device, model_name=model_name)
    
    # L'injection des hooks est faite après pour ne pas interférer avec des fusions de modules
    inject_profiling_hooks(model)
    
    dataloader = get_deterministic_dataloader(
        root=args.coco_root,
        annFile=args.coco_ann,
        num_images=num_imgs_lat,
        batch_size=1,
        seed=42
    )
    
    # 2. Warmup
    print("\n[Phase 2] Warmup")
    run_warmup(model, dataloader, device, exec_context, iters=warmup_iters)
    
    # 3a. Latency
    print("\n[Phase 3a] Benchmarking Latence pure (Sans D2H transfer)")
    p50, p90, p99 = run_latency_benchmark(model, dataloader, device, exec_context, num_images=num_imgs_lat)
    
    # 3b. mAP
    print("\n[Phase 3b] Benchmarking mAP (pycocotools)")
    map_score = run_map_benchmark(model, dataloader, device, exec_context)
    
    # 4. Macro-Profiling
    print("\n[Phase 4] Macro-Profiling (torch.profiler)")
    macro_ms = run_macro_profiling(model, dataloader, device, exec_context, num_images=num_imgs_macro, output_dir=args.output_dir, skip_cuda_profiler=args.nsys_internal)
    
    # 5. Export JSON & Visualisation
    print("\n[Phase 5] Export des résultats")
    hardware_name = torch.cuda.get_device_name(0) if device.type == 'cuda' else "CPU"
    
    # Ajout du suffixe d'optimisation pour différencier les résultats
    opt_suffix = "baseline" if args.opt == "none" else args.opt
    model_opt_name = f"{model_name}_{opt_suffix}"
    
    json_data = format_standard_json(
        model_name=model_opt_name,
        hardware="T4" if "T4" in hardware_name else hardware_name,
        map_score=map_score,
        p50=p50, p90=p90, p99=p99,
        macro_ms=macro_ms
    )
    
    json_path = os.path.join(args.output_dir, f"{model_opt_name}_results.json")
    export_json(json_data, json_path)
    print(f"-> JSON exporté : {json_path}")
    
    # Ensure charts directory exists
    os.makedirs(os.path.join(args.output_dir, "charts"), exist_ok=True)
    plot_path = os.path.join(args.output_dir, "charts", f"{model_opt_name}_macro.png")
    plot_macro_profiling(macro_ms, plot_path)
    print(f"-> Graphique exporté : {plot_path}")

def main():
    args = parse_args()
    
    models_to_run = ["faster_rcnn_r50", "faster_rcnn_r50_v2", "mask_rcnn_r50"] if args.model == "all" else [args.model]
    
    for m in models_to_run:
        # Determine output_dir dynamically
        opt_suffix = "baseline" if args.opt == "none" else args.opt
        if args.mock:
            output_dir = f"outputs_mock_{m}_{opt_suffix}"
            log_name = f"logs_mock_{m}_{opt_suffix}.log"
        elif args.nsys or args.nsys_internal:
            output_dir = f"outputs_micro_{m}_{opt_suffix}"
            log_name = f"logs_micro_{m}_{opt_suffix}.log"
        else:
            output_dir = f"outputs_macro_{m}_{opt_suffix}"
            log_name = f"logs_macro_{m}_{opt_suffix}.log"
            
        os.makedirs(output_dir, exist_ok=True)
        args.output_dir = output_dir
        
        # Setup logging only for outer process runs
        tee = None
        if not args.nsys_internal:
            log_path = os.path.join(output_dir, log_name)
            tee = Tee(log_path, "w")
            
        try:
            if args.nsys and not args.nsys_internal:
                run_nsys_subprocess(m, args, output_dir)
            else:
                run_pipeline(m, args)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Erreur lors de l'exécution de {m} : {e}")
        finally:
            if tee is not None:
                tee.close()

if __name__ == "__main__":
    main()
