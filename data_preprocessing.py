"""
Data Preprocessing Pipeline - Clean and prepare datasets for analysis
"""

import pandas as pd
import numpy as np
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
import json

class DataPreprocessor:
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.processed_dir = self.data_dir / 'processed/ready_to_use'
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def preprocess_expression_data(self):
        """Preprocess genomic expression data"""
        print("🧬 Preprocessing genomic expression data...")
        
        # Load expression data
        expr_file = self.data_dir / 'genomics/sample_expression_data.csv'
        if expr_file.exists():
            df = pd.read_csv(expr_file)
            
            # Quality control
            # Remove samples with low expression
            expression_cols = [col for col in df.columns if col.endswith('_TPM')]
            df['total_expression'] = df[expression_cols].sum(axis=1)
            df_filtered = df[df['total_expression'] > 10]  # Filter low-quality samples
            
            # Log-transform expression values
            for col in expression_cols:
                df_filtered[f"{col}_log2"] = np.log2(df_filtered[col] + 1)
            
            # Calculate fold changes (inflamed vs healthy)
            fold_changes = []
            for gene in ['PTGS1', 'PTGS2', 'IL1B', 'TNF', 'IL6']:
                healthy_mean = df_filtered[df_filtered['condition'] == 'healthy'][f'{gene}_TPM'].mean()
                inflamed_mean = df_filtered[df_filtered['condition'] == 'inflamed'][f'{gene}_TPM'].mean()
                fold_change = inflamed_mean / healthy_mean if healthy_mean > 0 else np.inf
                
                fold_changes.append({
                    'gene': gene,
                    'healthy_mean': healthy_mean,
                    'inflamed_mean': inflamed_mean,
                    'fold_change': fold_change,
                    'log2_fold_change': np.log2(fold_change) if fold_change > 0 else np.nan
                })
            
            fold_change_df = pd.DataFrame(fold_changes)
            
            # Save processed data
            df_filtered.to_csv(self.processed_dir / 'expression_data_processed.csv', index=False)
            fold_change_df.to_csv(self.processed_dir / 'differential_expression.csv', index=False)
            
            print(f"  ✓ Processed {len(df_filtered)} samples")
            print(f"  ✓ Calculated fold changes for {len(fold_changes)} genes")
    
    def preprocess_chemical_data(self):
        """Preprocess chemical structure and bioactivity data"""
        print("💊 Preprocessing chemical data...")
        
        # Process screening library
        library_file = self.data_dir / 'compounds/libraries/screening_library.csv'
        if library_file.exists():
            df = pd.read_csv(library_file)
            
            processed_compounds = []
            for _, row in df.iterrows():
                mol = Chem.MolFromSmiles(row['smiles'])
                if mol is not None:
                    # Calculate molecular descriptors
                    descriptors = {
                        'compound_id': row['compound_id'],
                        'smiles': row['smiles'],
                        'molecular_weight': Descriptors.MolWt(mol),
                        'logp': Descriptors.MolLogP(mol),
                        'hbd': rdMolDescriptors.CalcNumHBD(mol),
                        'hba': rdMolDescriptors.CalcNumHBA(mol),
                        'tpsa': rdMolDescriptors.CalcTPSA(mol),
                        'rotatable_bonds': rdMolDescriptors.CalcNumRotatableBonds(mol),
                        'aromatic_rings': rdMolDescriptors.CalcNumAromaticRings(mol)
                    }
                    
                    # Drug-likeness filters
                    descriptors['lipinski_compliant'] = (
                        descriptors['molecular_weight'] <= 500 and
                        descriptors['logp'] <= 5 and
                        descriptors['hbd'] <= 5 and
                        descriptors['hba'] <= 10
                    )
                    
                    processed_compounds.append(descriptors)
            
            compounds_df = pd.DataFrame(processed_compounds)
            compounds_df.to_csv(self.processed_dir / 'screening_library_descriptors.csv', index=False)
            
            print(f"  ✓ Processed {len(compounds_df)} compounds")
            print(f"  ✓ Lipinski compliant: {compounds_df['lipinski_compliant'].sum()}")
    
    def create_analysis_ready_datasets(self):
        """Create analysis-ready datasets for each pipeline step"""
        print("📊 Creating analysis-ready datasets...")
        
        # Dataset for target identification
        target_data = {
            'genes_of_interest': ['PTGS1', 'PTGS2', 'IL1B', 'TNF', 'IL6'],
            'protein_targets': ['COX-1', 'COX-2'],
            'pathway': 'Arachidonic acid metabolism',
            'indication': 'Osteoarthritis pain and inflammation'
        }
        
        with open(self.processed_dir / 'target_identification_data.json', 'w') as f:
            json.dump(target_data, f, indent=2)
        
        # Dataset for virtual screening
        if (self.processed_dir / 'screening_library_descriptors.csv').exists():
            compounds_df = pd.read_csv(self.processed_dir / 'screening_library_descriptors.csv')
            
            # Filter for drug-like compounds
            drug_like = compounds_df[compounds_df['lipinski_compliant'] == True]
            drug_like.to_csv(self.processed_dir / 'virtual_screening_library.csv', index=False)
            
            print(f"  ✓ Virtual screening library: {len(drug_like)} drug-like compounds")
        
        # Reference ADMET data
        admet_file = self.data_dir / 'references/admet_reference_data.csv'
        if admet_file.exists():
            admet_df = pd.read_csv(admet_file)
            
            # Clean and standardize ADMET data
            admet_df = admet_df.dropna()
            admet_df = admet_df[admet_df['bioavailability_%'].between(0, 100)]
            
            admet_df.to_csv(self.processed_dir / 'admet_training_data.csv', index=False)
            print(f"  ✓ ADMET training data: {len(admet_df)} compounds")
        
        print("✅ All datasets preprocessed and ready for analysis!")

def main():
    preprocessor = DataPreprocessor()
    
    # Run preprocessing steps
    preprocessor.preprocess_expression_data()
    preprocessor.preprocess_chemical_data()
    preprocessor.create_analysis_ready_datasets()
    
    print("\n🎉 Data preprocessing complete!")
    print(f"📁 Processed data available in: {preprocessor.processed_dir}")

if __name__ == "__main__":
    main()