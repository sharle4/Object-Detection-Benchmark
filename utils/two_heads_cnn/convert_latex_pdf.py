import subprocess
from pathlib import Path
import sys

def convert_latex_to_pdf():
    tex_path = Path(__file__).resolve().parent.parent / "papier_etape_1.tex"
    
    if not tex_path.exists():
        print(f"Error: Could not find {tex_path}")
        sys.exit(1)
        
    print(f"Converting {tex_path.name} to PDF...")
    
    try:
        # Run pdflatex twice to resolve references/bookmarks properly
        for i in range(2):
            print(f"Run {i+1}/2...")
            process = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", tex_path.name],
                cwd=tex_path.parent,
                capture_output=True,
                text=True
            )
            
            if process.returncode != 0:
                print("Error during pdflatex execution:")
                print(process.stdout)
                sys.exit(process.returncode)
                
        print(f"Success! PDF generated at: {tex_path.with_suffix('.pdf')}")
        
    except FileNotFoundError:
        print("Error: 'pdflatex' command not found. Please ensure a LaTeX distribution is installed and in your PATH.")
        sys.exit(1)

if __name__ == "__main__":
    convert_latex_to_pdf()