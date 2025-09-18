"""
Modern Drug Discovery Pipeline - Step 1: Environment Setup and Validation
Checks and installs all required packages for the complete drug discovery workflow
"""

import subprocess
import sys
import importlib
from pathlib import Path

def check_package(package_name, import_name=None):
    """Check if a package is installed and can be imported"""
    if import_name is None:
        import_name = package_name
    
    try:
        importlib.import_module(import_name)
        print(f"✓ {package_name} is installed and working")
        return True
    except ImportError:
        print(f"✗ {package_name} is not installed")
        return False

def install_package(package_name):
    """Install package using pip or conda"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        print(f"✓ Successfully installed {package_name}")
        return True
    except subprocess.CalledProcessError:
        print(f"✗ Failed to install {package_name}")
        return False

def setup_drug_discovery_environment():
    """Set up complete drug discovery environment"""
    
    # Essential packages for each stage
    packages = {
        # Core scientific computing
        'numpy': 'numpy',
        'pandas': 'pandas',
        'scipy': 'scipy',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        
        # Bioinformatics and genomics
        'bioservices': 'bioservices',
        
        # Cheminformatics and molecular modeling
        'rdkit': 'rdkit',
        
        # Machine learning and ADMET
        'scikit-learn': 'sklearn',
        
        # Statistical analysis
        'lifelines': 'lifelines',
        
        # Workflow and automation
        'requests': 'requests',
        'tqdm': 'tqdm',
    }
    
    print("=== Drug Discovery Environment Setup ===\n")
    
    # Check existing installations
    installed = []
    missing = []
    
    for package, import_name in packages.items():
        if check_package(package, import_name):
            installed.append(package)
        else:
            missing.append(package)
    
    print(f"\n{len(installed)} packages already installed")
    print(f"{len(missing)} packages need installation")
    
    # Install missing packages
    if missing:
        print(f"\nInstalling {len(missing)} missing packages...")
        for package in missing:
            install_package(package)
    
    # Create directory structure
    dirs = [
        'data/genomics',
        'data/structures', 
        'data/compounds',
        'data/clinical',
        'data/manufacturing',
        'results/targets',
        'results/hits',
        'results/leads',
        'results/preclinical',
        'results/clinical',
        'results/manufacturing',
        'results/surveillance'
    ]
    
    print("\nCreating directory structure...")
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created {dir_path}")
    
    print("\n=== Environment Setup Complete ===")
    return True

if __name__ == "__main__":
    setup_drug_discovery_environment()
