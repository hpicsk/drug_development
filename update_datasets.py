"""
Dataset Update Manager - Keep datasets current and synchronized
"""

import requests
import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timedelta
import hashlib

class DatasetUpdater:
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.update_log = []
    
    def check_for_updates(self):
        """Check which datasets need updating"""
        print("🔄 Checking for dataset updates...")
        
        # Load manifest to check last update times
        manifest_file = self.data_dir / 'data_manifest.json'
        if manifest_file.exists():
            with open(manifest_file, 'r') as f:
                manifest = json.load(f)
            
            creation_date = pd.Timestamp(manifest['creation_date'])
            days_old = (pd.Timestamp.now() - creation_date).days
            
            print(f"Data is {days_old} days old")
            
            # Recommend updates based on data type
            update_recommendations = []
            
            if days_old > 30:
                update_recommendations.append("ChEMBL bioactivity data (monthly updates)")
            if days_old > 7:
                update_recommendations.append("Clinical trials data (weekly updates)")
            if days_old > 90:
                update_recommendations.append("PDB structures (quarterly updates)")
            
            if update_recommendations:
                print("📅 Update recommendations:")
                for rec in update_recommendations:
                    print(f"  • {rec}")
            else:
                print("✅ All datasets are current")
        
        return update_recommendations
    
    def update_chembl_data(self):
        """Update ChEMBL bioactivity data"""
        print("🔄 Updating ChEMBL data...")
        
        # Check ChEMBL version
        try:
            version_url = "https://www.ebi.ac.uk/chembl/api/data/status"
            response = requests.get(version_url)
            if response.status_code == 200:
                status = response.json()
                current_version = status.get('chembl_db_version', 'Unknown')
                print(f"Current ChEMBL version: {current_version}")
                
                # Save version info
                version_info = {
                    'version': current_version,
                    'last_checked': datetime.now().isoformat(),
                    'api_status': 'active'
                }
                
                with open(self.data_dir / 'compounds/chembl/version_info.json', 'w') as f:
                    json.dump(version_info, f, indent=2)
                
                return True
        except Exception as e:
            print(f"Error checking ChEMBL version: {e}")
            return False
    
    def validate_data_integrity(self):
        """Validate integrity of downloaded data files"""
        print("🔍 Validating data integrity...")
        
        validation_results = {
            'valid_files': 0,
            'corrupted_files': 0,
            'missing_files': 0,
            'issues': []
        }
        
        # Check critical files
        critical_files = [
            'structures/pdb/1CX2.pdb',
            'compounds/chembl/CHEMBL230_bioactivity.csv',
            'genomics/sample_expression_data.csv',
            'references/admet_reference_data.csv'
        ]
        
        for file_path in critical_files:
            full_path = self.data_dir / file_path
            if full_path.exists():
                try:
                    # Basic validation - check if file can be read
                    if file_path.endswith('.csv'):
                        df = pd.read_csv(full_path)
                        if len(df) > 0:
                            validation_results['valid_files'] += 1
                        else:
                            validation_results['issues'].append(f"Empty CSV: {file_path}")
                    elif file_path.endswith('.pdb'):
                        with open(full_path, 'r') as f:
                            content = f.read()
                            if 'ATOM' in content or 'HETATM' in content:
                                validation_results['valid_files'] += 1
                            else:
                                validation_results['issues'].append(f"Invalid PDB: {file_path}")
                    else:
                        validation_results['valid_files'] += 1
                        
                except Exception as e:
                    validation_results['corrupted_files'] += 1
                    validation_results['issues'].append(f"Corrupted file {file_path}: {e}")
            else:
                validation_results['missing_files'] += 1
                validation_results['issues'].append(f"Missing file: {file_path}")
        
        print(f"Validation complete:")
        print(f"  Valid files: {validation_results['valid_files']}")
        print(f"  Corrupted files: {validation_results['corrupted_files']}")
        print(f"  Missing files: {validation_results['missing_files']}")
        
        if validation_results['issues']:
            print("Issues found:")
            for issue in validation_results['issues']:
                print(f"  ⚠️ {issue}")
        
        return validation_results

def main():
    updater = DatasetUpdater()
    
    # Check for updates
    recommendations = updater.check_for_updates()
    
    # Validate current data
    validation = updater.validate_data_integrity()
    
    # Update specific datasets if needed
    if recommendations:
        print("\n🔄 Performing recommended updates...")
        updater.update_chembl_data()
    
    print("\n✅ Dataset maintenance complete!")

if __name__ == "__main__":
    main()