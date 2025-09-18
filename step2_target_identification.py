
# step2_target_identification.py
"""
Modern Drug Discovery Pipeline - Step 2: Target Identification and Validation
Identifies COX-2 as therapeutic target using genomic data analysis
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from bioservices import ChEMBL, KEGG
import requests
import json
from pathlib import Path

class TargetIdentification:
    def __init__(self):
        self.results_dir = Path("results/targets")
        self.data_dir = Path("data/genomics")
        self.chembl = ChEMBL(verbose=False)
        
    def analyze_gene_expression(self, condition="inflammation"):
        """Analyze differential gene expression for target identification"""
        print("=== Target Identification: Gene Expression Analysis ===")
        
        # Simulate gene expression data (in practice, load from GTEx/TCGA)
        genes = ['PTGS1', 'PTGS2', 'IL1B', 'TNF', 'IL6', 'COX1', 'COX2']
        conditions = ['healthy', 'inflamed']
        
        # Simulate expression data
        np.random.seed(42)
        n_samples = 50
        
        data = []
        for condition in conditions:
            for i in range(n_samples):
                sample_data = {'condition': condition, 'sample_id': f"{condition}_{i}"}
                
                for gene in genes:
                    if gene in ['PTGS2', 'COX2']:  # COX-2 upregulated in inflammation
                        if condition == 'inflamed':
                            expression = np.random.normal(8.5, 1.2)  # High expression
                        else:
                            expression = np.random.normal(3.2, 0.8)  # Low expression
                    elif gene in ['PTGS1', 'COX1']:  # COX-1 constitutive
                        expression = np.random.normal(5.0, 0.5)  # Stable expression
                    else:  # Other inflammatory genes
                        if condition == 'inflamed':
                            expression = np.random.normal(6.0, 1.0)
                        else:
                            expression = np.random.normal(2.5, 0.6)
                    
                    sample_data[gene] = expression
                
                data.append(sample_data)
        
        df = pd.DataFrame(data)
        
        # Differential expression analysis
        results = []
        for gene in genes:
            healthy_expr = df[df['condition'] == 'healthy'][gene]
            inflamed_expr = df[df['condition'] == 'inflamed'][gene]
            
            # Statistical test
            fold_change = inflamed_expr.mean() / healthy_expr.mean()
            t_stat, p_value = stats.ttest_ind(inflamed_expr, healthy_expr)
            
            results.append({
                'gene': gene,
                'healthy_mean': healthy_expr.mean(),
                'inflamed_mean': inflamed_expr.mean(),
                'fold_change': fold_change,
                'log2_fold_change': np.log2(fold_change),
                'p_value': p_value,
                't_statistic': t_stat
            })
        
        results_df = pd.DataFrame(results)
        results_df['significant'] = results_df['p_value'] < 0.05
        
        # Save results
        results_df.to_csv(self.results_dir / "differential_expression.csv", index=False)
        
        # Visualization
        plt.figure(figsize=(12, 8))
        
        # Volcano plot
        plt.subplot(2, 2, 1)
        scatter = plt.scatter(results_df['log2_fold_change'], 
                            -np.log10(results_df['p_value']),
                            c=results_df['significant'], 
                            cmap='RdYlBu', alpha=0.7)
        
        # Highlight COX-2
        cox2_idx = results_df['gene'] == 'PTGS2'
        plt.scatter(results_df.loc[cox2_idx, 'log2_fold_change'],
                   -np.log10(results_df.loc[cox2_idx, 'p_value']),
                   c='red', s=100, marker='*', label='PTGS2 (COX-2)')
        
        plt.axhline(-np.log10(0.05), color='red', linestyle='--', alpha=0.5)
        plt.xlabel('Log2 Fold Change')
        plt.ylabel('-Log10 P-value')
        plt.title('Volcano Plot: Inflammation vs Healthy')
        plt.legend()
        
        # Expression heatmap
        plt.subplot(2, 2, 2)
        expr_matrix = df.groupby('condition')[genes].mean().T
        sns.heatmap(expr_matrix, annot=True, cmap='RdYlBu_r', center=0)
        plt.title('Mean Gene Expression by Condition')
        
        # COX-2 expression distribution
        plt.subplot(2, 2, 3)
        healthy_cox2 = df[df['condition'] == 'healthy']['PTGS2']
        inflamed_cox2 = df[df['condition'] == 'inflamed']['PTGS2']
        
        plt.hist(healthy_cox2, alpha=0.7, label='Healthy', bins=15)
        plt.hist(inflamed_cox2, alpha=0.7, label='Inflamed', bins=15)
        plt.xlabel('PTGS2 Expression')
        plt.ylabel('Frequency')
        plt.title('COX-2 Expression Distribution')
        plt.legend()
        
        # Fold change bar plot
        plt.subplot(2, 2, 4)
        colors = ['red' if x else 'gray' for x in results_df['significant']]
        bars = plt.bar(results_df['gene'], results_df['log2_fold_change'], color=colors)
        plt.axhline(1, color='red', linestyle='--', alpha=0.5, label='2-fold change')
        plt.xlabel('Gene')
        plt.ylabel('Log2 Fold Change')
        plt.title('Differential Expression (Inflamed vs Healthy)')
        plt.xticks(rotation=45)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "target_identification.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Top upregulated genes:")
        top_genes = results_df.nlargest(3, 'log2_fold_change')
        print(top_genes[['gene', 'log2_fold_change', 'p_value']])
        
        return results_df
    
    def validate_cox2_target(self):
        """Validate COX-2 as therapeutic target using bioactivity data"""
        print("\n=== Target Validation: COX-2 Bioactivity Analysis ===")
        
        # Query ChEMBL for COX-2 data (CHEMBL230 is COX-2)
        try:
            target_data = self.chembl.get_target_by_chemblId('CHEMBL230')
            print(f"COX-2 Target: {target_data['pref_name']}")
            print(f"Target Type: {target_data['target_type']}")
            print(f"Organism: {target_data['organism']}")
            
            # Get bioactivity data
            bioactivities = self.chembl.get_target_bioactivity('CHEMBL230')
            
            if bioactivities:
                # Process bioactivity data
                ic50_data = []
                for activity in bioactivities['activities'][:100]:  # First 100 records
                    if (activity.get('standard_type') == 'IC50' and 
                        activity.get('standard_value') and
                        activity.get('standard_units') == 'nM'):
                        
                        ic50_data.append({
                            'compound_id': activity['molecule_chembl_id'],
                            'ic50_nm': float(activity['standard_value']),
                            'assay_type': activity.get('assay_description', 'Unknown')
                        })
                
                if ic50_data:
                    bioact_df = pd.DataFrame(ic50_data)
                    bioact_df['pIC50'] = -np.log10(bioact_df['ic50_nm'] * 1e-9)
                    
                    print(f"Found {len(bioact_df)} IC50 measurements for COX-2")
                    print(f"IC50 range: {bioact_df['ic50_nm'].min():.1f} - {bioact_df['ic50_nm'].max():.1f} nM")
                    print(f"Median IC50: {bioact_df['ic50_nm'].median():.1f} nM")
                    
                    # Save bioactivity data
                    bioact_df.to_csv(self.results_dir / "cox2_bioactivity.csv", index=False)
                    
                    return bioact_df
                
        except Exception as e:
            print(f"ChEMBL query failed: {e}")
            print("Using simulated COX-2 bioactivity data...")
            
            # Simulate bioactivity data
            np.random.seed(42)
            n_compounds = 100
            
            simulated_data = []
            for i in range(n_compounds):
                # Log-normal distribution for IC50 values
                ic50 = np.random.lognormal(np.log(100), 1.5)  # Median ~100 nM
                simulated_data.append({
                    'compound_id': f'CHEMBL{1000000 + i}',
                    'ic50_nm': ic50,
                    'pIC50': -np.log10(ic50 * 1e-9),
                    'assay_type': 'COX-2 enzyme assay'
                })
            
            bioact_df = pd.DataFrame(simulated_data)
            bioact_df.to_csv(self.results_dir / "cox2_bioactivity_simulated.csv", index=False)
            
            print(f"Generated {len(bioact_df)} simulated IC50 measurements")
            print(f"IC50 range: {bioact_df['ic50_nm'].min():.1f} - {bioact_df['ic50_nm'].max():.1f} nM")
            
            return bioact_df
    
    def pathway_analysis(self):
        """Analyze COX-2 in biological pathways"""
        print("\n=== Pathway Analysis: COX-2 in Arachidonic Acid Metabolism ===")
        
        # Simulate pathway data
        pathway_genes = {
            'PLA2G4A': 'Phospholipase A2',
            'PTGS1': 'COX-1',
            'PTGS2': 'COX-2', 
            'PTGES': 'PGE synthase',
            'PTGIS': 'PGI synthase',
            'TBXAS1': 'Thromboxane synthase',
            'PTGDS': 'PGD synthase'
        }
        
        # Simulate expression in inflammation
        pathway_expr = {
            'PLA2G4A': 2.1,
            'PTGS1': 1.1,    # Minimal change
            'PTGS2': 4.8,    # Strong upregulation
            'PTGES': 3.2,
            'PTGIS': 1.8,
            'TBXAS1': 1.4,
            'PTGDS': 2.6
        }
        
        pathway_df = pd.DataFrame({
            'gene': list(pathway_genes.keys()),
            'protein': list(pathway_genes.values()),
            'fold_change': list(pathway_expr.values())
        })
        
        pathway_df['log2_fc'] = np.log2(pathway_df['fold_change'])
        pathway_df.to_csv(self.results_dir / "pathway_analysis.csv", index=False)
        
        # Visualize pathway
        plt.figure(figsize=(10, 6))
        colors = ['red' if gene == 'PTGS2' else 'skyblue' for gene in pathway_df['gene']]
        bars = plt.bar(pathway_df['gene'], pathway_df['log2_fc'], color=colors)
        
        plt.axhline(1, color='red', linestyle='--', alpha=0.5, label='2-fold upregulation')
        plt.xlabel('Gene')
        plt.ylabel('Log2 Fold Change (Inflamed vs Healthy)')
        plt.title('Arachidonic Acid Pathway Expression in Inflammation')
        plt.xticks(rotation=45)
        plt.legend()
        
        # Highlight COX-2
        for i, (gene, fc) in enumerate(zip(pathway_df['gene'], pathway_df['log2_fc'])):
            if gene == 'PTGS2':
                plt.annotate('COX-2\n(Target)', xy=(i, fc), xytext=(i, fc+0.5),
                           arrowprops=dict(arrowstyle='->', color='red'),
                           ha='center', fontweight='bold', color='red')
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "pathway_analysis.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        print("COX-2 shows highest upregulation in inflammatory pathway")
        return pathway_df
    
    def generate_target_summary(self):
        """Generate comprehensive target identification summary"""
        summary = {
            'target_gene': 'PTGS2',
            'target_protein': 'Cyclooxygenase-2 (COX-2)',
            'rationale': [
                'Highly upregulated in inflammation (>4-fold)',
                'Key enzyme in prostaglandin synthesis',
                'Inducible isoform vs constitutive COX-1',
                'Well-validated therapeutic target',
                'Extensive bioactivity data available'
            ],
            'validation_evidence': {
                'genomic': 'Differential expression analysis',
                'functional': 'Pathway analysis',
                'pharmacological': 'ChEMBL bioactivity data',
                'clinical': 'Known NSAID target'
            },
            'selectivity_hypothesis': 'COX-2 selective inhibition should reduce inflammation while sparing COX-1 dependent gastric protection',
            'next_steps': 'Structure-based drug design and virtual screening'
        }
        
        # Save summary
        with open(self.results_dir / "target_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("\n=== Target Identification Summary ===")
        print(f"Primary Target: {summary['target_protein']}")
        print("Validation Evidence:")
        for evidence_type, description in summary['validation_evidence'].items():
            print(f"  • {evidence_type.title()}: {description}")
        
        return summary

def run_target_identification():
    """Run complete target identification workflow"""
    target_id = TargetIdentification()
    
    # Step 1: Gene expression analysis
    expr_results = target_id.analyze_gene_expression()
    
    # Step 2: Target validation
    bioactivity_data = target_id.validate_cox2_target()
    
    # Step 3: Pathway analysis
    pathway_data = target_id.pathway_analysis()
    
    # Step 4: Summary report
    summary = target_id.generate_target_summary()
    
    print(f"\n=== Target Identification Complete ===")
    print(f"Results saved to: {target_id.results_dir}")
    
    return {
        'expression': expr_results,
        'bioactivity': bioactivity_data,
        'pathway': pathway_data,
        'summary': summary
    }

if __name__ == "__main__":
    results = run_target_identification()
