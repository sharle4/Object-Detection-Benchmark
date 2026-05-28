import json
import os
import glob

def analyze_trace(filepath):
    print(f"Analyzing {filepath} ...")
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
            
        events = data.get('traceEvents', [])
        
        cpu_launch_overhead = 0
        h2d_time = 0
        d2h_time = 0
        compute_time = 0
        
        # Operations count/time for Backbone top 5
        # It's tricky to isolate backbone without graph, but we can look at top ops overall or those called by 'Backbone'
        op_times = {}
        
        for ev in events:
            # CPU side kernel launch
            name = ev.get('name', '')
            dur = ev.get('dur', 0)
            
            if 'cudaLaunchKernel' in name:
                cpu_launch_overhead += dur
            elif 'Memcpy HtoD' in name or 'MemcpyHostToDevice' in name:
                h2d_time += dur
            elif 'Memcpy DtoH' in name or 'MemcpyDeviceToHost' in name:
                d2h_time += dur
            elif ev.get('cat') == 'cuda_kernel' or ev.get('cat') == 'kernel':
                compute_time += dur
            
            # Simple op counting for CPU ops
            if ev.get('cat') == 'cpu_op':
                if name not in op_times:
                    op_times[name] = 0
                op_times[name] += dur
                
        print(f"CPU Launch Overhead: {cpu_launch_overhead / 1000:.2f} ms")
        print(f"H2D Transfer: {h2d_time / 1000:.2f} ms")
        print(f"D2H Transfer: {d2h_time / 1000:.2f} ms")
        print(f"Compute Time (GPU): {compute_time / 1000:.2f} ms")
        
        # Top 5 CPU ops
        sorted_ops = sorted(op_times.items(), key=lambda x: x[1], reverse=True)[:10]
        print("Top 10 CPU Ops (ms):")
        for op, t in sorted_ops:
            print(f"  {op}: {t/1000:.2f} ms")
            
        print("-" * 40)
    except Exception as e:
        print(f"Failed to parse {filepath}: {e}")

traces = glob.glob('outputs/tensorboard/*.pt.trace.json')
for trace in traces:
    analyze_trace(trace)
