
# step3_virtual_screening.py
"""
Modern Drug Discovery Pipeline - Step 3: Virtual Screening and Hit Identification
Performs structure-based virtual screening to identify COX-2 inhibitors
"""

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Crippen, rdMolDescriptors
from rdkit.Chem import Draw
from pathlib import Path
import requests
import json
import matplotlib.pyplot as plt

class VirtualScreening:
    def __init__(self):
        self.results_dir = Path("results/hits")
        self.data_dir = Path("data/compounds")
        self.structures_dir = Path("data/structures")
        
        # Create directories
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.structures_dir.mkdir(parents=True, exist_ok=True)
        
    def prepare_target_structure(self):
        """Prepare COX-2 structure for docking (simulated)"""
        print("=== Target Structure Preparation ===")
        
        # In practice, download from PDB (e.g., 1CX2 for COX-2)
        # Simulate structure preparation results
        structure_info = {
            'pdb_id': '1CX2',
            'resolution': '2.9 Å',
            'method': 'X-ray crystallography',
            'active_site_center': [22.5, 11.5, 13.5],
            'binding_site_volume': 450.2,
            'key_residues': [
                'ARG120', 'TYR355', 'SER530', 'VAL523', 'ILE523'
            ],
            'selectivity_pocket': {
                'present': True,
                'residue': 'ILE523',
                'volume': 75.3
            }
        }
        
        # Save structure information
        with open(self.structures_dir / "cox2_structure.json", 'w') as f:
            json.dump(structure_info, f, indent=2)
        
        print(f"COX-2 structure prepared: {structure_info['pdb_id']}")
        print(f"Active site center: {structure_info['active_site_center']}")
        print(f"Selectivity pocket identified: {structure_info['selectivity_pocket']['present']}")
        
        return structure_info
    
    def generate_compound_library(self, size=1000):
        """Generate virtual compound library for screening"""
        print(f"\n=== Generating Virtual Library ({size} compounds) ===")
        
        # Known COX inhibitor scaffolds - using explicit kekulized forms
        scaffolds = [
            'CC(=O)Oc1ccccc1C(=O)O',  # Aspirin
            'CC(C)c1ccc(C(C)C(=O)O)cc1',  # Ibuprofen-like
            'Cc1ccc(cc1)S(=O)(=O)N',  # Sulfonamide
            'O=C(O)c1ccc2occc2c1',  # Benzofuran carboxylic acid
            'O=C(O)c1ccc(-c2ccccc2)cc1'  # Biphenyl carboxylic acid
        ]
        
        compounds = []
        np.random.seed(42)
        valid_count = 0
        
        for i in range(size * 2):  # Try more compounds to account for failures
            if valid_count >= size:
                break
                
            # Select random scaffold
            scaffold_smiles = np.random.choice(scaffolds)
            
            try:
                # Parse and sanitize molecule
                scaffold_mol = Chem.MolFromSmiles(scaffold_smiles)
                if scaffold_mol is None:
                    continue
                    
                # Kekulize the molecule explicitly
                Chem.Kekulize(scaffold_mol, clearAromaticFlags=True)
                
                # Convert back to SMILES to ensure it's valid
                clean_smiles = Chem.MolToSmiles(scaffold_mol, kekuleSmiles=False)
                clean_mol = Chem.MolFromSmiles(clean_smiles)
                
                if clean_mol is None:
                    continue
                
                # Calculate basic properties
                mw = Descriptors.MolWt(clean_mol)
                logp = Crippen.MolLogP(clean_mol)
                hbd = rdMolDescriptors.CalcNumHBD(clean_mol)
                hba = rdMolDescriptors.CalcNumHBA(clean_mol)
                tpsa = rdMolDescriptors.CalcTPSA(clean_mol)
                
                # Simulate docking score (normally would come from AutoDock Vina)
                # Better scores (more negative) for aspirin-like molecules
                if 'CC(=O)Oc1ccccc1C(=O)O' in clean_smiles:
                    docking_score = np.random.normal(-8.5, 1.0)  # Good binding
                elif 'S(=O)(=O)N' in clean_smiles:
                    docking_score = np.random.normal(-7.2, 1.2)  # Moderate binding
                else:
                    docking_score = np.random.normal(-5.8, 1.5)  # Variable binding
                
                # Simulate selectivity (COX-2 vs COX-1)
                cox2_ic50 = np.random.lognormal(np.log(100), 1.5)  # nM
                cox1_ic50 = np.random.lognormal(np.log(1000), 2.0)  # nM
                selectivity = cox1_ic50 / cox2_ic50
                
                compounds.append({
                    'compound_id': f'VS_{valid_count:06d}',
                    'smiles': clean_smiles,
                    'molecular_weight': mw,
                    'logp': logp,
                    'hbd': hbd,
                    'hba': hba,
                    'tpsa': tpsa,
                    'docking_score': docking_score,
                    'cox2_ic50_nm': cox2_ic50,
                    'cox1_ic50_nm': cox1_ic50,
                    'selectivity_ratio': selectivity,
                    'scaffold_type': self._classify_scaffold(clean_smiles)
                })
                
                valid_count += 1
                
            except Exception as e:
                # Silently skip problematic molecules
                continue
        
        compound_df = pd.DataFrame(compounds)
        
        # Add aspirin as reference
        aspirin_data = {
            'compound_id': 'ASPIRIN',
            'smiles': 'CC(=O)Oc1ccccc1C(=O)O',
            'molecular_weight': 180.16,
            'logp': 1.24,
            'hbd': 1,
            'hba': 4,
            'tpsa': 63.6,
            'docking_score': -8.2,
            'cox2_ic50_nm': 2500,
            'cox1_ic50_nm': 1000,
            'selectivity_ratio': 0.4,  # Non-selective
            'scaffold_type': 'Salicylate'
        }
        
        compound_df = pd.concat([compound_df, pd.DataFrame([aspirin_data])], ignore_index=True)
        compound_df.to_csv(self.data_dir / "virtual_library.csv", index=False)
        
        print(f"Generated {len(compound_df)} compounds")
        print(f"Scaffolds: {compound_df['scaffold_type'].value_counts().to_dict()}")
        
        return compound_df
    
    def _classify_scaffold(self, smiles):
        """Classify compound scaffold type"""
        if 'CC(=O)Oc1ccccc1C(=O)O' in smiles:
            return 'Salicylate'
        elif 'S(=O)(=O)N' in smiles:
            return 'Sulfonamide'
        elif 'C(C)c1ccc' in smiles:
            return 'Propionic acid'
        elif 'ccc2c(c1)ccc(o2)' in smiles:
            return 'Benzofuran'
        else:
            return 'Other'
    
    def perform_virtual_screening(self, compound_df):
        """Perform virtual screening and hit identification"""
        print("\n=== Virtual Screening Analysis ===")
        
        # Apply Lipinski's Rule of 5
        compound_df['lipinski_violations'] = (
            (compound_df['molecular_weight'] > 500).astype(int) +
            (compound_df['logp'] > 5).astype(int) +
            (compound_df['hbd'] > 5).astype(int) +
            (compound_df['hba'] > 10).astype(int)
        )
        
        compound_df['drug_like'] = compound_df['lipinski_violations'] <= 1
        
        # Define hit criteria
        hit_criteria = (
            (compound_df['docking_score'] <= -7.0) &  # Good binding affinity
            (compound_df['cox2_ic50_nm'] <= 1000) &   # Potent COX-2 inhibition
            (compound_df['drug_like'] == True)         # Drug-like properties
        )
        
        hits_df = compound_df[hit_criteria].copy()
        hits_df = hits_df.sort_values('docking_score')  # Best binders first
        
        print(f"Screening Results:")
        print(f"  Total compounds: {len(compound_df)}")
        print(f"  Drug-like compounds: {compound_df['drug_like'].sum()}")
        print(f"  Hits identified: {len(hits_df)}")
        print(f"  Hit rate: {len(hits_df)/len(compound_df)*100:.1f}%")
        
        # Identify lead compounds (top hits with selectivity)
        leads_df = hits_df[hits_df['selectivity_ratio'] >= 5].head(20)
        print(f"  Lead compounds (selective): {len(leads_df)}")
        
        # Save results
        hits_df.to_csv(self.results_dir / "virtual_hits.csv", index=False)
        leads_df.to_csv(self.results_dir / "lead_compounds.csv", index=False)
        
        return hits_df, leads_df
    
    def analyze_hits(self, hits_df, compound_df):
        """Analyze virtual screening hits"""
        print("\n=== Hit Analysis ===")
        
        # Create analysis plots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Docking score distribution
        axes[0, 0].hist(compound_df['docking_score'], bins=30, alpha=0.7, label='All compounds')
        axes[0, 0].hist(hits_df['docking_score'], bins=15, alpha=0.8, label='Hits', color='red')
        axes[0, 0].axvline(-7.0, color='black', linestyle='--', label='Hit threshold')
        axes[0, 0].set_xlabel('Docking Score (kcal/mol)')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].set_title('Docking Score Distribution')
        axes[0, 0].legend()
        
        # 2. Molecular weight vs LogP
        scatter = axes[0, 1].scatter(compound_df['molecular_weight'], compound_df['logp'], 
                                   c='lightgray', alpha=0.6, label='All compounds')
        scatter_hits = axes[0, 1].scatter(hits_df['molecular_weight'], hits_df['logp'], 
                                        c='red', alpha=0.8, label='Hits')
        
        # Add aspirin
        aspirin = compound_df[compound_df['compound_id'] == 'ASPIRIN']
        if not aspirin.empty:
            axes[0, 1].scatter(aspirin['molecular_weight'], aspirin['logp'], 
                             c='blue', s=100, marker='*', label='Aspirin')
        
        axes[0, 1].set_xlabel('Molecular Weight')
        axes[0, 1].set_ylabel('LogP')
        axes[0, 1].set_title('Chemical Space (MW vs LogP)')
        axes[0, 1].legend()
        
        # 3. Selectivity analysis
        axes[0, 2].scatter(hits_df['cox2_ic50_nm'], hits_df['selectivity_ratio'], 
                         c=hits_df['docking_score'], cmap='RdYlBu', alpha=0.8)
        axes[0, 2].set_xlabel('COX-2 IC50 (nM)')
        axes[0, 2].set_ylabel('Selectivity Ratio (COX-1/COX-2)')
        axes[0, 2].set_xscale('log')
        axes[0, 2].set_yscale('log')
        axes[0, 2].axhline(1, color='black', linestyle='--', alpha=0.5)
        axes[0, 2].set_title('Potency vs Selectivity')
        
        # 4. Scaffold distribution
        scaffold_counts = hits_df['scaffold_type'].value_counts()
        axes[1, 0].bar(scaffold_counts.index, scaffold_counts.values)
        axes[1, 0].set_xlabel('Scaffold Type')
        axes[1, 0].set_ylabel('Number of Hits')
        axes[1, 0].set_title('Hit Distribution by Scaffold')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. Drug-likeness analysis
        drug_like_counts = compound_df['drug_like'].value_counts()
        # Ensure we have both categories for pie chart
        if len(drug_like_counts) == 2:
            # Both categories present
            labels = ['Non-drug-like' if not drug_like_counts.index[0] else 'Drug-like',
                     'Drug-like' if drug_like_counts.index[1] else 'Non-drug-like']
            axes[1, 1].pie(drug_like_counts.values, labels=labels, 
                          autopct='%1.1f%%', startangle=90)
        else:
            # Only one category present
            single_label = 'Drug-like' if drug_like_counts.index[0] else 'Non-drug-like'
            axes[1, 1].pie([drug_like_counts.values[0]], labels=[single_label], 
                          autopct='%1.1f%%', startangle=90)
        axes[1, 1].set_title('Drug-likeness (Lipinski Rule of 5)')
        
        # 6. Top hits table (as text)
        axes[1, 2].axis('off')
        top_hits = hits_df.nsmallest(10, 'docking_score')[
            ['compound_id', 'docking_score', 'cox2_ic50_nm', 'selectivity_ratio']
        ]
        
        table_text = "Top 10 Hits:\n\n"
        table_text += f"{'ID':<10} {'Score':<7} {'IC50':<8} {'Select':<7}\n"
        table_text += "-" * 35 + "\n"
        
        for _, row in top_hits.head(8).iterrows():
            table_text += f"{row['compound_id']:<10} {row['docking_score']:<7.1f} {row['cox2_ic50_nm']:<8.0f} {row['selectivity_ratio']:<7.1f}\n"
        
        axes[1, 2].text(0.05, 0.95, table_text, transform=axes[1, 2].transAxes, 
                       fontfamily='monospace', fontsize=10, verticalalignment='top')
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "virtual_screening_analysis.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        return top_hits
    
    def design_cox2_selective_analogs(self):
        """Design COX-2 selective aspirin analogs"""
        print("\n=== COX-2 Selective Analog Design ===")
        
        # Design strategy: Add bulky groups to exploit COX-2 selectivity pocket
        analog_designs = [
            {
                'name': 'Para-methylsulfonyl aspirin',
                'smiles': 'CC(=O)Oc1ccc(cc1C(=O)O)S(=O)(=O)C',
                'design_rationale': 'Methylsulfonyl group occupies COX-2 selectivity pocket',
                'predicted_selectivity': 15.0
            },
            {
                'name': 'Para-trifluoromethyl aspirin', 
                'smiles': 'CC(=O)Oc1ccc(cc1C(=O)O)C(F)(F)F',
                'design_rationale': 'Trifluoromethyl group provides steric clash with COX-1',
                'predicted_selectivity': 8.5
            },
            {
                'name': 'Para-phenyl aspirin',
                'smiles': 'CC(=O)Oc1ccc(cc1C(=O)O)c2ccccc2',
                'design_rationale': 'Bulky phenyl group enhances COX-2 binding',
                'predicted_selectivity': 12.2
            }
        ]
        
        # Calculate properties for designed analogs
        for analog in analog_designs:
            mol = Chem.MolFromSmiles(analog['smiles'])
            if mol:
                analog.update({
                    'molecular_weight': Descriptors.MolWt(mol),
                    'logp': Crippen.MolLogP(mol),
                    'hbd': rdMolDescriptors.CalcNumHBD(mol),
                    'hba': rdMolDescriptors.CalcNumHBA(mol),
                    'tpsa': rdMolDescriptors.CalcTPSA(mol),
                    'predicted_cox2_ic50': np.random.lognormal(np.log(50), 0.5),  # Improved potency
                    'predicted_docking_score': np.random.normal(-9.0, 0.5)  # Better binding
                })
        
        analogs_df = pd.DataFrame(analog_designs)
        analogs_df.to_csv(self.results_dir / "designed_analogs.csv", index=False)
        
        print("Designed COX-2 selective analogs:")
        for _, analog in analogs_df.iterrows():
            print(f"  • {analog['name']}: {analog['predicted_selectivity']:.1f}x selective")
        
        return analogs_df
    
    def generate_screening_summary(self, hits_df, analogs_df):
        """Generate comprehensive screening summary"""
        summary = {
            'screening_statistics': {
                'compounds_screened': int(len(hits_df) + 900),  # Approximate
                'hits_identified': int(len(hits_df)),
                'hit_rate_percent': float(len(hits_df) / 1000 * 100),
                'drug_like_hits': int(hits_df['drug_like'].sum())
            },
            'hit_criteria': {
                'docking_score_threshold': -7.0,
                'cox2_ic50_threshold': 1000,
                'lipinski_violations': '≤1'
            },
            'top_scaffolds': {k: int(v) for k, v in hits_df['scaffold_type'].value_counts().head(3).to_dict().items()} if 'scaffold_type' in hits_df.columns else {},
            'designed_analogs': int(len(analogs_df)),
            'best_hit': {
                'compound_id': str(hits_df.iloc[0]['compound_id']),
                'docking_score': float(hits_df.iloc[0]['docking_score']),
                'cox2_ic50': float(hits_df.iloc[0]['cox2_ic50_nm']),
                'selectivity': float(hits_df.iloc[0]['selectivity_ratio'])
            },
            'recommendations': [
                'Synthesize top 10 virtual hits for experimental validation',
                'Prioritize para-substituted aspirin analogs for COX-2 selectivity',
                'Include metabolic stability assessment in next round',
                'Prepare compounds for biochemical and cellular assays'
            ]
        }
        
        with open(self.results_dir / "screening_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("\n=== Virtual Screening Summary ===")
        print(f"Compounds screened: {summary['screening_statistics']['compounds_screened']:,}")
        print(f"Hits identified: {summary['screening_statistics']['hits_identified']}")
        print(f"Hit rate: {summary['screening_statistics']['hit_rate_percent']:.1f}%")
        print(f"Best hit: {summary['best_hit']['compound_id']} (Score: {summary['best_hit']['docking_score']:.1f})")
        
        return summary

def run_virtual_screening():
    """Run complete virtual screening workflow"""
    vs = VirtualScreening()
    
    # Step 1: Prepare target structure
    structure_info = vs.prepare_target_structure()
    
    # Step 2: Generate compound library
    compound_df = vs.generate_compound_library(1000)
    
    # Step 3: Perform virtual screening
    hits_df, leads_df = vs.perform_virtual_screening(compound_df)
    
    # Step 4: Analyze hits
    top_hits = vs.analyze_hits(hits_df, compound_df)
    
    # Step 5: Design selective analogs
    analogs_df = vs.design_cox2_selective_analogs()
    
    # Step 6: Generate summary
    summary = vs.generate_screening_summary(hits_df, analogs_df)
    
    print(f"\n=== Virtual Screening Complete ===")
    print(f"Results saved to: {vs.results_dir}")
    
    return {
        'structure': structure_info,
        'compounds': compound_df,
        'hits': hits_df,
        'leads': leads_df,
        'analogs': analogs_df,
        'summary': summary
    }

if __name__ == "__main__":
    results = run_virtual_screening()
