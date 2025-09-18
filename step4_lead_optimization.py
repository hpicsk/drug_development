
# step4_lead_optimization.py
"""
Modern Drug Discovery Pipeline - Step 4: Lead Optimization and ADMET Prediction
Optimizes hit compounds for improved potency, selectivity, and drug-like properties
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors
import json
from pathlib import Path

def convert_numpy_types(obj):
    """Convert numpy types to Python native types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

class LeadOptimization:
    def __init__(self):
        self.results_dir = Path("results/leads")
        self.data_dir = Path("data/compounds")
        
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Target Candidate Profile (TCP)
        self.tcp = {
            'potency': {
                'cox2_ic50_target': '<100 nM',
                'cox1_selectivity': '>100-fold'
            },
            'admet': {
                'oral_bioavailability': '>40%',
                'half_life_human': '>2 hours',
                'solubility': '>10 μg/mL',
                'herg_ic50': '>30 μM',
                'cyp_inhibition': '<50% at 10 μM'
            },
            'safety': {
                'ames_test': 'Negative',
                'herg_liability': 'Low risk',
                'reactive_metabolites': 'None predicted'
            }
        }
    
    def load_hit_compounds(self):
        """Load hit compounds from virtual screening"""
        try:
            hits_df = pd.read_csv("results/hits/virtual_hits.csv")
            
            # Ensure required columns exist
            if 'series' not in hits_df.columns:
                # Create series based on scaffold_type or compound groups
                if 'scaffold_type' in hits_df.columns:
                    hits_df['series'] = hits_df['scaffold_type']
                else:
                    # Group compounds by structural similarity (simplified approach)
                    hits_df['series'] = 'Series_' + (hits_df.index // 10 + 1).astype(str)
            
            # Ensure optimization_cycle column exists
            if 'optimization_cycle' not in hits_df.columns:
                hits_df['optimization_cycle'] = 0
                
            print(f"Loaded {len(hits_df)} hit compounds for optimization")
            return hits_df
        except FileNotFoundError:
            # Fallback mechanism: If virtual_hits.csv doesn't exist (e.g., step 3 wasn't run),
            # generate simulated hit compounds to allow the optimization pipeline to proceed.
            # This ensures the pipeline can be tested/demonstrated independently.
            print("Hit compounds not found, generating simulated data...")
            return self._generate_simulated_hits()
    
    def _generate_simulated_hits(self):
        """Generate simulated hit compounds for optimization"""
        np.random.seed(42)
        n_hits = 50
        
        hits = []
        for i in range(n_hits):
            # Simulate diverse chemical modifications
            cox2_ic50 = np.random.lognormal(np.log(200), 1.0)  # 50-800 nM range
            cox1_ic50 = cox2_ic50 * np.random.lognormal(np.log(5), 1.5)  # Variable selectivity
            
            hits.append({
                'compound_id': f'HIT_{i:03d}',
                'series': f'Series_{i//10 + 1}',
                'cox2_ic50_nm': cox2_ic50,
                'cox1_ic50_nm': cox1_ic50,
                'selectivity_ratio': cox1_ic50 / cox2_ic50,
                'molecular_weight': np.random.normal(250, 50),
                'logp': np.random.normal(2.5, 1.0),
                'tpsa': np.random.normal(80, 20),
                'optimization_cycle': 0
            })
        
        return pd.DataFrame(hits)
    
    def design_optimization_cycle(self, hits_df, cycle=1):
        """Design next optimization cycle with improved compounds"""
        print(f"\n=== Optimization Cycle {cycle} ===")
        
        # Select best compounds from each series for optimization
        best_hits = hits_df.loc[hits_df.groupby('series')['selectivity_ratio'].idxmax()]
        
        optimized_compounds = []
        
        for _, hit in best_hits.iterrows():
            # Generate 3-5 analogs per hit with systematic modifications
            base_id = hit['compound_id']
            
            for mod_id in range(1, 6):
                # Simulate SAR-guided optimization
                # Improve potency while maintaining selectivity
                potency_improvement = np.random.uniform(0.3, 0.8)  # 30-80% improvement
                selectivity_change = np.random.uniform(0.8, 1.5)   # ±50% change
                
                new_cox2_ic50 = hit['cox2_ic50_nm'] * potency_improvement
                new_cox1_ic50 = new_cox2_ic50 * hit['selectivity_ratio'] * selectivity_change
                
                # Simulate property changes from chemical modifications
                mw_change = np.random.normal(0, 20)
                logp_change = np.random.normal(0, 0.5)
                tpsa_change = np.random.normal(0, 15)
                
                optimized_compounds.append({
                    'compound_id': f'{base_id}_C{cycle}_{mod_id:02d}',
                    'parent_id': base_id,
                    'series': hit['series'],
                    'cox2_ic50_nm': new_cox2_ic50,
                    'cox1_ic50_nm': new_cox1_ic50,
                    'selectivity_ratio': new_cox1_ic50 / new_cox2_ic50,
                    'molecular_weight': hit['molecular_weight'] + mw_change,
                    'logp': hit['logp'] + logp_change,
                    'tpsa': hit['tpsa'] + tpsa_change,
                    'optimization_cycle': cycle
                })
        
        optimized_df = pd.DataFrame(optimized_compounds)
        
        # Filter for improvements
        improved_compounds = optimized_df[
            (optimized_df['cox2_ic50_nm'] < 100) &  # Target potency
            (optimized_df['selectivity_ratio'] > 10)  # Minimum selectivity
        ]
        
        print(f"Generated {len(optimized_df)} analogs")
        print(f"Improved compounds: {len(improved_compounds)}")
        
        return improved_compounds
    
    def predict_admet_properties(self, compounds_df):
        """Predict ADMET properties using ML models"""
        print("\n=== ADMET Property Prediction ===")
        
        # Simulate ADMET predictions (in practice, use ADMET-AI or similar)
        np.random.seed(42)
        
        admet_predictions = []
        
        for _, compound in compounds_df.iterrows():
            # Simulate property predictions based on molecular descriptors
            mw = compound['molecular_weight']
            logp = compound['logp']
            tpsa = compound['tpsa']
            
            # Oral bioavailability model (simplified)
            bioav_score = 100 / (1 + np.exp((mw - 400) / 50)) * \
                         (1 - abs(logp - 2.5) / 5) * \
                         (1 - max(0, tpsa - 140) / 100)
            bioav_score = max(10, min(95, bioav_score + np.random.normal(0, 10)))
            
            # Half-life prediction (hours)
            half_life = np.exp(np.random.normal(np.log(3), 0.5))
            
            # Solubility (μg/mL)
            solubility = np.exp(np.random.normal(np.log(50), 1.0))
            
            # hERG IC50 (μM) - higher is safer
            herg_ic50 = np.exp(np.random.normal(np.log(20), 1.2))
            
            # CYP inhibition (% at 10 μM) - lower is better
            cyp_inhibition = max(0, np.random.normal(15, 10))
            
            admet_predictions.append({
                'compound_id': compound['compound_id'],
                'oral_bioavailability_%': bioav_score,
                'half_life_hours': half_life,
                'solubility_ug_ml': solubility,
                'herg_ic50_um': herg_ic50,
                'cyp_inhibition_%': cyp_inhibition,
                'ames_prediction': 'Negative' if np.random.random() > 0.15 else 'Positive',
                'bbb_penetration': np.random.choice(['High', 'Medium', 'Low'], p=[0.2, 0.4, 0.4])
            })
        
        admet_df = pd.DataFrame(admet_predictions)
        
        # Merge with compound data
        compounds_with_admet = compounds_df.merge(admet_df, on='compound_id')
        
        # Calculate ADMET compliance score
        compounds_with_admet['admet_score'] = self._calculate_admet_score(compounds_with_admet)
        
        print(f"ADMET predictions completed for {len(compounds_with_admet)} compounds")
        
        return compounds_with_admet
    
    def _calculate_admet_score(self, df):
        """Calculate composite ADMET score (0-100)"""
        scores = []
        
        for _, row in df.iterrows():
            score = 0
            
            # Bioavailability (25 points)
            if row['oral_bioavailability_%'] >= 40:
                score += 25
            else:
                score += row['oral_bioavailability_%'] / 40 * 25
            
            # Half-life (20 points)
            if row['half_life_hours'] >= 2:
                score += 20
            else:
                score += row['half_life_hours'] / 2 * 20
            
            # Solubility (20 points)
            if row['solubility_ug_ml'] >= 10:
                score += 20
            else:
                score += min(20, row['solubility_ug_ml'] / 10 * 20)
            
            # Safety (35 points total)
            # hERG (15 points)
            if row['herg_ic50_um'] >= 30:
                score += 15
            else:
                score += row['herg_ic50_um'] / 30 * 15
            
            # CYP inhibition (10 points)
            if row['cyp_inhibition_%'] <= 20:
                score += 10
            else:
                score += max(0, 10 - (row['cyp_inhibition_%'] - 20) / 5)
            
            # Ames test (10 points)
            if row['ames_prediction'] == 'Negative':
                score += 10
            
            scores.append(min(100, max(0, score)))
        
        return scores
    
    def identify_lead_candidates(self, compounds_df):
        """Identify lead candidates meeting TCP criteria"""
        print("\n=== Lead Candidate Selection ===")
        
        # Apply TCP criteria
        tcp_criteria = (
            (compounds_df['cox2_ic50_nm'] < 100) &           # Potency
            (compounds_df['selectivity_ratio'] > 100) &       # Selectivity
            (compounds_df['oral_bioavailability_%'] > 40) &   # Bioavailability
            (compounds_df['half_life_hours'] > 2) &           # Stability
            (compounds_df['herg_ic50_um'] > 30) &             # Safety
            (compounds_df['ames_prediction'] == 'Negative')   # Genotoxicity
        )
        
        lead_candidates = compounds_df[tcp_criteria].copy()
        
        # Rank by composite score
        lead_candidates['composite_score'] = (
            lead_candidates['selectivity_ratio'] / 100 * 30 +      # 30% selectivity
            (100 / lead_candidates['cox2_ic50_nm']) * 30 +          # 30% potency
            lead_candidates['admet_score'] / 100 * 40                # 40% ADMET
        )
        
        lead_candidates = lead_candidates.sort_values('composite_score', ascending=False)
        
        print(f"Lead candidates identified: {len(lead_candidates)}")
        if len(lead_candidates) > 0:
            print(f"Best candidate: {lead_candidates.iloc[0]['compound_id']}")
            print(f"  COX-2 IC50: {lead_candidates.iloc[0]['cox2_ic50_nm']:.1f} nM")
            print(f"  Selectivity: {lead_candidates.iloc[0]['selectivity_ratio']:.1f}x")
            print(f"  ADMET Score: {lead_candidates.iloc[0]['admet_score']:.1f}")
        
        # Save lead candidates
        lead_candidates.to_csv(self.results_dir / "lead_candidates.csv", index=False)
        
        return lead_candidates
    
    def create_sar_analysis(self, compounds_df):
        """Create structure-activity relationship analysis"""
        print("\n=== SAR Analysis ===")
        
        # Group by chemical series
        series_analysis = compounds_df.groupby('series').agg({
            'cox2_ic50_nm': ['mean', 'min', 'std'],
            'selectivity_ratio': ['mean', 'max', 'std'],
            'admet_score': ['mean', 'max', 'std']
        }).round(2)
        
        print("SAR by Chemical Series:")
        print(series_analysis)
        
        # Create SAR visualization
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Potency vs Selectivity
        scatter = axes[0, 0].scatter(compounds_df['cox2_ic50_nm'], compounds_df['selectivity_ratio'],
                                   c=compounds_df['admet_score'], cmap='viridis', alpha=0.7)
        axes[0, 0].set_xlabel('COX-2 IC50 (nM)')
        axes[0, 0].set_ylabel('Selectivity Ratio')
        axes[0, 0].set_xscale('log')
        axes[0, 0].set_yscale('log')
        axes[0, 0].set_title('Potency vs Selectivity')
        plt.colorbar(scatter, ax=axes[0, 0], label='ADMET Score')
        
        # TCP target region
        axes[0, 0].axvline(100, color='red', linestyle='--', alpha=0.5, label='Potency target')
        axes[0, 0].axhline(100, color='red', linestyle='--', alpha=0.5, label='Selectivity target')
        axes[0, 0].legend()
        
        # 2. Molecular weight vs LogP
        axes[0, 1].scatter(compounds_df['molecular_weight'], compounds_df['logp'],
                         c=compounds_df['cox2_ic50_nm'], cmap='RdYlBu', alpha=0.7)
        axes[0, 1].set_xlabel('Molecular Weight')
        axes[0, 1].set_ylabel('LogP')
        axes[0, 1].set_title('Chemical Space Analysis')
        
        # 3. ADMET score distribution
        axes[0, 2].hist(compounds_df['admet_score'], bins=20, alpha=0.7, color='skyblue')
        axes[0, 2].axvline(compounds_df['admet_score'].mean(), color='red', 
                         linestyle='--', label=f'Mean: {compounds_df["admet_score"].mean():.1f}')
        axes[0, 2].set_xlabel('ADMET Score')
        axes[0, 2].set_ylabel('Count')
        axes[0, 2].set_title('ADMET Score Distribution')
        axes[0, 2].legend()
        
        # 4. Series comparison
        series_means = compounds_df.groupby('series')['composite_score'].mean().sort_values(ascending=False)
        axes[1, 0].bar(series_means.index, series_means.values)
        axes[1, 0].set_xlabel('Chemical Series')
        axes[1, 0].set_ylabel('Mean Composite Score')
        axes[1, 0].set_title('Series Performance Comparison')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. Optimization progress
        if 'optimization_cycle' in compounds_df.columns:
            cycle_progress = compounds_df.groupby('optimization_cycle').agg({
                'cox2_ic50_nm': 'mean',
                'selectivity_ratio': 'mean',
                'admet_score': 'mean'
            })
            
            ax1 = axes[1, 1]
            ax2 = ax1.twinx()
            
            line1 = ax1.plot(cycle_progress.index, cycle_progress['cox2_ic50_nm'], 
                           'b-o', label='COX-2 IC50')
            line2 = ax2.plot(cycle_progress.index, cycle_progress['selectivity_ratio'], 
                           'r-s', label='Selectivity')
            
            ax1.set_xlabel('Optimization Cycle')
            ax1.set_ylabel('COX-2 IC50 (nM)', color='b')
            ax2.set_ylabel('Selectivity Ratio', color='r')
            ax1.set_title('Optimization Progress')
            
            # Combine legends
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax1.legend(lines, labels, loc='upper right')
        
        # 6. Lead candidate properties
        if len(compounds_df[compounds_df['composite_score'] > compounds_df['composite_score'].quantile(0.9)]) > 0:
            top_compounds = compounds_df.nlargest(10, 'composite_score')
            
            properties = ['cox2_ic50_nm', 'selectivity_ratio', 'admet_score']
            prop_matrix = top_compounds[properties].T
            
            im = axes[1, 2].imshow(prop_matrix, cmap='RdYlGn', aspect='auto')
            axes[1, 2].set_xticks(range(len(top_compounds)))
            axes[1, 2].set_xticklabels([c[:10] for c in top_compounds['compound_id']], rotation=45)
            axes[1, 2].set_yticks(range(len(properties)))
            axes[1, 2].set_yticklabels(properties)
            axes[1, 2].set_title('Top 10 Compounds Properties')
            plt.colorbar(im, ax=axes[1, 2])
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "sar_analysis.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        return series_analysis
    
    def generate_optimization_report(self, compounds_df, lead_candidates):
        """Generate comprehensive optimization report"""
        report = {
            'optimization_summary': {
                'compounds_evaluated': len(compounds_df),
                'lead_candidates': len(lead_candidates),
                'success_rate': len(lead_candidates) / len(compounds_df) * 100,
                'cycles_completed': compounds_df['optimization_cycle'].max() if 'optimization_cycle' in compounds_df.columns else 1
            },
            'tcp_compliance': {
                'potency_compliant': (compounds_df['cox2_ic50_nm'] < 100).sum(),
                'selectivity_compliant': (compounds_df['selectivity_ratio'] > 100).sum(),
                'admet_compliant': (compounds_df['admet_score'] > 70).sum(),
                'fully_compliant': len(lead_candidates)
            },
            'best_compound': {},
            'series_ranking': compounds_df.groupby('series')['composite_score'].mean().sort_values(ascending=False).to_dict(),
            'recommendations': []
        }
        
        if len(lead_candidates) > 0:
            best = lead_candidates.iloc[0]
            report['best_compound'] = {
                'compound_id': best['compound_id'],
                'cox2_ic50_nm': best['cox2_ic50_nm'],
                'selectivity_ratio': best['selectivity_ratio'],
                'admet_score': best['admet_score'],
                'composite_score': best['composite_score'],
                'oral_bioavailability_%': best['oral_bioavailability_%'],
                'half_life_hours': best['half_life_hours']
            }
            
            report['recommendations'] = [
                f"Advance {best['compound_id']} to preclinical development",
                f"Synthesize backup compounds from {list(report['series_ranking'].keys())[:2]}",
                "Validate ADMET predictions with experimental data",
                "Conduct preliminary toxicology assessment",
                "Develop analytical methods for lead compound"
            ]
        else:
            report['recommendations'] = [
                "Continue optimization to improve TCP compliance",
                "Focus on improving selectivity and ADMET properties",
                "Consider alternative scaffolds",
                "Expand SAR around promising series"
            ]
        
        # Save report
        with open(self.results_dir / "optimization_report.json", 'w') as f:
            json.dump(convert_numpy_types(report), f, indent=2)
        
        print("\n=== Lead Optimization Summary ===")
        print(f"Compounds evaluated: {report['optimization_summary']['compounds_evaluated']}")
        print(f"Lead candidates: {report['optimization_summary']['lead_candidates']}")
        print(f"Success rate: {report['optimization_summary']['success_rate']:.1f}%")
        
        if report['best_compound']:
            print(f"\nBest Compound: {report['best_compound']['compound_id']}")
            print(f"  COX-2 IC50: {report['best_compound']['cox2_ic50_nm']:.1f} nM")
            print(f"  Selectivity: {report['best_compound']['selectivity_ratio']:.1f}x")
            print(f"  ADMET Score: {report['best_compound']['admet_score']:.1f}")
        
        return report

def run_lead_optimization():
    """Run complete lead optimization workflow"""
    opt = LeadOptimization()
    
    # Step 1: Load hit compounds
    hits_df = opt.load_hit_compounds()
    
    # Step 2: Design optimization cycles
    cycle1_compounds = opt.design_optimization_cycle(hits_df, cycle=1)
    cycle2_compounds = opt.design_optimization_cycle(cycle1_compounds, cycle=2)
    
    # Combine all compounds
    all_compounds = pd.concat([hits_df, cycle1_compounds, cycle2_compounds], ignore_index=True)
    
    # Step 3: Predict ADMET properties
    compounds_with_admet = opt.predict_admet_properties(all_compounds)
    
    # Step 4: Identify lead candidates
    lead_candidates = opt.identify_lead_candidates(compounds_with_admet)
    
    # Step 5: SAR analysis
    # Add composite score to all compounds for SAR analysis (lead candidates already have it)
    if 'composite_score' not in compounds_with_admet.columns:
        compounds_with_admet['composite_score'] = (
            compounds_with_admet['selectivity_ratio'] / 100 * 30 +      # 30% selectivity
            (100 / compounds_with_admet['cox2_ic50_nm']) * 30 +          # 30% potency
            compounds_with_admet['admet_score'] / 100 * 40                # 40% ADMET
        )
    sar_analysis = opt.create_sar_analysis(compounds_with_admet)
    
    # Step 6: Generate optimization report
    report = opt.generate_optimization_report(compounds_with_admet, lead_candidates)
    
    print(f"\n=== Lead Optimization Complete ===")
    print(f"Results saved to: {opt.results_dir}")
    
    return {
        'all_compounds': compounds_with_admet,
        'lead_candidates': lead_candidates,
        'sar_analysis': sar_analysis,
        'report': report
    }

if __name__ == "__main__":
    results = run_lead_optimization()
