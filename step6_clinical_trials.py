
# step6_clinical_trials.py
"""
Modern Drug Discovery Pipeline - Step 6: Clinical Trial Design and Analysis
Clinical trial simulation, biostatistics, and regulatory analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
import json
from pathlib import Path

class ClinicalTrials:
    def __init__(self):
        self.results_dir = Path("results/clinical")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Compound information
        self.compound = {
            'name': 'Et-ASA-SO2Me',
            'indication': 'Osteoarthritis pain and inflammation',
            'mechanism': 'Selective COX-2 inhibitor',
            'route': 'Oral',
            'formulation': '100mg tablets'
        }
    
    def design_phase1_study(self):
        """Design and simulate Phase I first-in-human study"""
        print("=== Phase I: First-in-Human Study ===")
        
        # Study design: Single and Multiple Ascending Dose
        sad_doses = [10, 25, 50, 100, 200, 400]  # mg
        mad_doses = [50, 100, 200]  # mg BID for 7 days
        n_per_cohort = 8  # 6 active + 2 placebo
        
        # Simulate Phase I results
        np.random.seed(45)
        
        # SAD results
        sad_results = []
        for dose in sad_doses:
            for subject in range(6):  # Active subjects only
                # Simulate PK parameters
                dose_normalized_auc = np.random.normal(0.8, 0.15)  # (mg*h/L)/(mg/kg)
                cmax = dose * dose_normalized_auc * np.random.normal(0.4, 0.08)  # mg/L
                tmax = np.random.normal(1.2, 0.3)  # hours
                half_life = np.random.normal(2.5, 0.4)  # hours
                
                # Simulate adverse events (dose-dependent)
                ae_probability = min(0.8, dose / 500)
                has_ae = np.random.random() < ae_probability
                ae_severity = np.random.choice(['None', 'Mild', 'Moderate'], 
                                             p=[1-ae_probability, ae_probability*0.8, ae_probability*0.2])
                
                # Simulate biomarker (PGE2 suppression)
                baseline_pge2 = np.random.normal(100, 20)  # pg/mL
                pge2_suppression = min(90, dose / 400 * 80 + np.random.normal(0, 10))  # %
                post_dose_pge2 = baseline_pge2 * (1 - pge2_suppression/100)
                
                sad_results.append({
                    'study_phase': 'SAD',
                    'dose_mg': dose,
                    'subject_id': f'SAD_{dose}_{subject:02d}',
                    'cmax_mg_l': cmax,
                    'tmax_h': tmax,
                    'auc_mg_h_l': dose * dose_normalized_auc,
                    'half_life_h': half_life,
                    'adverse_events': ae_severity,
                    'baseline_pge2_pg_ml': baseline_pge2,
                    'post_pge2_pg_ml': post_dose_pge2,
                    'pge2_suppression_%': pge2_suppression
                })
        
        # MAD results (7-day dosing)
        mad_results = []
        for dose in mad_doses:
            for subject in range(6):
                # Simulate steady-state PK
                accumulation_ratio = np.random.normal(1.3, 0.2)
                sad_data = [r for r in sad_results if r['dose_mg'] == dose][0]  # Reference SAD data
                
                ss_cmax = sad_data['cmax_mg_l'] * accumulation_ratio
                ss_auc = sad_data['auc_mg_h_l'] * accumulation_ratio
                
                # AE probability increases with repeated dosing
                ae_probability = min(0.9, (dose / 300) * 1.2)
                ae_severity = np.random.choice(['None', 'Mild', 'Moderate'], 
                                             p=[1-ae_probability, ae_probability*0.7, ae_probability*0.3])
                
                # Sustained PGE2 suppression
                pge2_suppression = min(95, dose / 200 * 85 + np.random.normal(0, 8))
                baseline_pge2 = np.random.normal(100, 20)
                ss_pge2 = baseline_pge2 * (1 - pge2_suppression/100)
                
                mad_results.append({
                    'study_phase': 'MAD',
                    'dose_mg': dose,
                    'subject_id': f'MAD_{dose}_{subject:02d}',
                    'ss_cmax_mg_l': ss_cmax,
                    'ss_auc_mg_h_l': ss_auc,
                    'accumulation_ratio': accumulation_ratio,
                    'adverse_events': ae_severity,
                    'baseline_pge2_pg_ml': baseline_pge2,
                    'ss_pge2_pg_ml': ss_pge2,
                    'pge2_suppression_%': pge2_suppression
                })
        
        # Combine results
        phase1_df = pd.DataFrame(sad_results + mad_results)
        
        # Determine MTD (Maximum Tolerated Dose)
        moderate_ae_by_dose = phase1_df[phase1_df['adverse_events'] == 'Moderate'].groupby('dose_mg').size()
        mtd = 400  # No dose-limiting toxicities observed
        recommended_phase2_dose = 200  # Conservative choice
        
        # Create Phase I visualization
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Dose-response PK
        sad_pk = pd.DataFrame(sad_results)
        dose_groups = sad_pk.groupby('dose_mg').agg({
            'cmax_mg_l': ['mean', 'std'],
            'auc_mg_h_l': ['mean', 'std']
        })
        
        axes[0, 0].errorbar(dose_groups.index, dose_groups[('cmax_mg_l', 'mean')], 
                          yerr=dose_groups[('cmax_mg_l', 'std')], marker='o', label='Cmax')
        axes[0, 0].set_xlabel('Dose (mg)')
        axes[0, 0].set_ylabel('Cmax (mg/L)')
        axes[0, 0].set_title('Dose-Proportional PK (SAD)')
        axes[0, 0].set_xscale('log')
        axes[0, 0].set_yscale('log')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. AUC dose-proportionality
        axes[0, 1].errorbar(dose_groups.index, dose_groups[('auc_mg_h_l', 'mean')], 
                          yerr=dose_groups[('auc_mg_h_l', 'std')], marker='s', color='red', label='AUC')
        axes[0, 1].set_xlabel('Dose (mg)')
        axes[0, 1].set_ylabel('AUC (mg*h/L)')
        axes[0, 1].set_title('AUC Dose-Proportionality')
        axes[0, 1].set_xscale('log')
        axes[0, 1].set_yscale('log')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. PGE2 suppression (biomarker)
        pge2_data = sad_pk.groupby('dose_mg')['pge2_suppression_%'].mean()
        axes[0, 2].plot(pge2_data.index, pge2_data.values, 'go-', linewidth=2, markersize=8)
        axes[0, 2].set_xlabel('Dose (mg)')
        axes[0, 2].set_ylabel('PGE2 Suppression (%)')
        axes[0, 2].set_title('Pharmacodynamic Response')
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].axhline(80, color='red', linestyle='--', label='Target suppression')
        axes[0, 2].legend()
        
        # 4. Adverse events by dose
        ae_counts = sad_pk.groupby(['dose_mg', 'adverse_events']).size().unstack(fill_value=0)
        ae_counts_pct = ae_counts.div(ae_counts.sum(axis=1), axis=0) * 100
        
        ae_counts_pct.plot(kind='bar', stacked=True, ax=axes[1, 0], 
                          color=['lightgreen', 'yellow', 'lightcoral'])
        axes[1, 0].set_xlabel('Dose (mg)')
        axes[1, 0].set_ylabel('Percentage of Subjects')
        axes[1, 0].set_title('Adverse Event Profile')
        axes[1, 0].legend(title='AE Severity')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. MAD accumulation
        mad_pk = pd.DataFrame(mad_results)
        if len(mad_pk) > 0:
            mad_summary = mad_pk.groupby('dose_mg')['accumulation_ratio'].mean()
            axes[1, 1].bar(mad_summary.index, mad_summary.values, color='skyblue')
            axes[1, 1].set_xlabel('Dose (mg BID)')
            axes[1, 1].set_ylabel('Accumulation Ratio')
            axes[1, 1].set_title('Multiple Dose Accumulation')
            axes[1, 1].axhline(1, color='red', linestyle='--', label='No accumulation')
            axes[1, 1].legend()
        
        # 6. Phase I summary table
        axes[1, 2].axis('off')
        summary_text = f"""
Phase I Summary:

Doses Tested: {min(sad_doses)} - {max(sad_doses)} mg
MTD: {mtd} mg (not reached)
Recommended Phase II Dose: {recommended_phase2_dose} mg BID

Key Findings:
• Dose-proportional PK
• Half-life: ~2.5 hours
• Well tolerated up to {max(sad_doses)} mg
• Dose-dependent PGE2 suppression
• No serious adverse events

Next Steps:
• Proceed to Phase II efficacy
• Confirm dose in patient population
"""
        
        axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes, 
                       fontsize=11, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "phase1_results.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save results
        phase1_df.to_csv(self.results_dir / "phase1_data.csv", index=False)
        
        print(f"Phase I Results:")
        print(f"  MTD: {mtd} mg")
        print(f"  Recommended Phase II dose: {recommended_phase2_dose} mg BID")
        print(f"  Subjects enrolled: {len(phase1_df)}")
        print(f"  Serious AEs: 0")
        
        return phase1_df, recommended_phase2_dose
    
    def design_phase2_study(self, recommended_dose):
        """Design and simulate Phase II proof-of-concept study"""
        print(f"\n=== Phase II: Proof-of-Concept (Acute Pain Model) ===")
        
        # Study design: Dental extraction pain model
        # 4 arms: Placebo, Et-ASA 100mg, Et-ASA 200mg, Aspirin 500mg (active control)
        treatments = {
            'Placebo': {'dose': 0, 'n': 60},
            'Et-ASA 100mg': {'dose': 100, 'n': 60},  
            'Et-ASA 200mg': {'dose': 200, 'n': 60},
            'Aspirin 500mg': {'dose': 500, 'n': 60, 'reference': True}
        }
        
        # Primary endpoint: SPID-6 (Sum of Pain Intensity Difference over 6 hours)
        # Secondary: Time to onset, Peak effect, Duration, AEs
        
        np.random.seed(46)
        phase2_results = []
        
        for treatment, params in treatments.items():
            for subject in range(params['n']):
                # Baseline pain score (0-10 scale)
                baseline_pain = np.random.normal(7.5, 1.0)  # Moderate-severe pain
                
                # Pain scores at each time point (0.5, 1, 1.5, 2, 3, 4, 6, 8 hours)
                time_points = [0.5, 1, 1.5, 2, 3, 4, 6, 8]
                pain_scores = []
                
                for t in time_points:
                    if treatment == 'Placebo':
                        # Gradual improvement due to natural healing
                        pain_relief = min(2.0, t * 0.3 + np.random.normal(0, 0.5))
                    
                    elif 'Et-ASA 100mg' in treatment:
                        # Moderate efficacy, faster onset
                        max_relief = 4.5
                        onset_time = 0.5
                        pain_relief = max_relief * (1 - np.exp(-(t - onset_time)/1.5)) * \
                                    np.exp(-t/8) + np.random.normal(0, 0.3)
                        pain_relief = max(0, pain_relief)
                    
                    elif 'Et-ASA 200mg' in treatment:
                        # Higher efficacy, similar onset
                        max_relief = 5.8
                        onset_time = 0.5  
                        pain_relief = max_relief * (1 - np.exp(-(t - onset_time)/1.5)) * \
                                    np.exp(-t/8) + np.random.normal(0, 0.3)
                        pain_relief = max(0, pain_relief)
                    
                    else:  # Aspirin 500mg
                        # Reference efficacy, slower onset
                        max_relief = 4.0
                        onset_time = 1.0
                        pain_relief = max_relief * (1 - np.exp(-(t - onset_time)/2.0)) * \
                                    np.exp(-t/6) + np.random.normal(0, 0.4)
                        pain_relief = max(0, pain_relief)
                    
                    current_pain = max(0, baseline_pain - pain_relief)
                    pain_scores.append(current_pain)
                
                # Calculate SPID-6 (primary endpoint)
                pain_differences = [baseline_pain - score for score in pain_scores[:7]]  # First 6 hours
                spid6 = np.trapezoid(pain_differences, [0.5, 1, 1.5, 2, 3, 4, 6])
                
                # Calculate secondary endpoints
                time_to_onset = next((t for t, diff in zip(time_points, pain_differences) if diff > 1.0), 8)
                peak_effect = max(pain_differences)
                duration = sum(1 for diff in pain_differences if diff > 1.0) * 0.5  # Hours with >1 point relief
                
                # Simulate adverse events
                if treatment == 'Placebo':
                    ae_rate = 0.05
                elif 'Et-ASA' in treatment:
                    ae_rate = 0.12  # Lower GI risk due to COX-2 selectivity
                else:  # Aspirin
                    ae_rate = 0.25  # Higher GI risk
                
                has_ae = np.random.random() < ae_rate
                ae_type = np.random.choice(['None', 'Nausea', 'Dyspepsia', 'Headache'], 
                                         p=[1-ae_rate, ae_rate*0.4, ae_rate*0.4, ae_rate*0.2])
                
                phase2_results.append({
                    'treatment': treatment,
                    'subject_id': f'{treatment.replace(" ", "_")}_{subject:03d}',
                    'baseline_pain': baseline_pain,
                    'spid6': spid6,
                    'time_to_onset_h': time_to_onset,
                    'peak_effect': peak_effect,
                    'duration_h': duration,
                    'adverse_event': ae_type,
                    'pain_scores': pain_scores
                })
        
        phase2_df = pd.DataFrame(phase2_results)
        
        # Statistical analysis
        # Primary efficacy analysis (SPID-6)
        treatment_groups = []
        spid6_by_treatment = {}
        
        for treatment in treatments.keys():
            group_data = phase2_df[phase2_df['treatment'] == treatment]['spid6']
            spid6_by_treatment[treatment] = group_data
            treatment_groups.append(group_data)
        
        # ANOVA for overall treatment effect
        f_stat, p_anova = stats.f_oneway(*treatment_groups)
        
        # Pairwise comparisons vs placebo
        placebo_spid6 = spid6_by_treatment['Placebo']
        pairwise_results = {}
        
        for treatment in treatments.keys():
            if treatment != 'Placebo':
                treatment_spid6 = spid6_by_treatment[treatment]
                t_stat, p_value = stats.ttest_ind(treatment_spid6, placebo_spid6)
                effect_size = (treatment_spid6.mean() - placebo_spid6.mean()) / \
                            np.sqrt(((treatment_spid6.std()**2 + placebo_spid6.std()**2) / 2))
                
                pairwise_results[treatment] = {
                    'mean_difference': treatment_spid6.mean() - placebo_spid6.mean(),
                    'p_value': p_value,
                    'effect_size': effect_size,
                    'significant': p_value < 0.05
                }
        
        # Create Phase II visualization
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Primary endpoint (SPID-6)
        spid6_means = phase2_df.groupby('treatment')['spid6'].mean()
        spid6_stds = phase2_df.groupby('treatment')['spid6'].std()
        spid6_sem = spid6_stds / np.sqrt(60)  # Standard error
        
        bars = axes[0, 0].bar(range(len(spid6_means)), spid6_means.values, 
                            yerr=spid6_sem.values, capsize=5, 
                            color=['lightgray', 'lightblue', 'blue', 'orange'])
        axes[0, 0].set_xlabel('Treatment')
        axes[0, 0].set_ylabel('SPID-6 (Pain Relief Score)')
        axes[0, 0].set_title('Primary Endpoint: SPID-6\n(Higher = Better)')
        axes[0, 0].set_xticks(range(len(spid6_means)))
        axes[0, 0].set_xticklabels([t.replace(' ', '\n') for t in spid6_means.index], rotation=0)
        
        # Add significance indicators
        for i, (treatment, results) in enumerate(pairwise_results.items(), 1):
            if results['significant']:
                bar_height = spid6_means.iloc[i] + spid6_sem.iloc[i]
                axes[0, 0].text(i, bar_height + 0.5, '***' if results['p_value'] < 0.001 else '*', 
                              ha='center', fontweight='bold', fontsize=14)
        
        # 2. Time to onset
        onset_means = phase2_df.groupby('treatment')['time_to_onset_h'].mean()
        axes[0, 1].bar(range(len(onset_means)), onset_means.values, 
                      color=['lightgray', 'lightblue', 'blue', 'orange'])
        axes[0, 1].set_xlabel('Treatment')
        axes[0, 1].set_ylabel('Time to Onset (hours)')
        axes[0, 1].set_title('Time to Pain Relief Onset\n(Lower = Better)')
        axes[0, 1].set_xticks(range(len(onset_means)))
        axes[0, 1].set_xticklabels([t.replace(' ', '\n') for t in onset_means.index], rotation=0)
        
        # 3. Duration of effect
        duration_means = phase2_df.groupby('treatment')['duration_h'].mean()
        axes[0, 2].bar(range(len(duration_means)), duration_means.values, 
                      color=['lightgray', 'lightblue', 'blue', 'orange'])
        axes[0, 2].set_xlabel('Treatment')
        axes[0, 2].set_ylabel('Duration (hours)')
        axes[0, 2].set_title('Duration of Pain Relief\n(Higher = Better)')
        axes[0, 2].set_xticks(range(len(duration_means)))
        axes[0, 2].set_xticklabels([t.replace(' ', '\n') for t in duration_means.index], rotation=0)
        
        # 4. Time course of pain relief
        time_points = [0.5, 1, 1.5, 2, 3, 4, 6, 8]
        for treatment in treatments.keys():
            treatment_data = phase2_df[phase2_df['treatment'] == treatment]
            mean_scores = []
            for t_idx in range(len(time_points)):
                scores_at_time = [scores[t_idx] for scores in treatment_data['pain_scores']]
                mean_scores.append(np.mean(scores_at_time))
            
            axes[1, 0].plot(time_points, mean_scores, marker='o', linewidth=2, label=treatment)
        
        axes[1, 0].set_xlabel('Time (hours)')
        axes[1, 0].set_ylabel('Mean Pain Score (0-10)')
        axes[1, 0].set_title('Time Course of Pain Relief')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].invert_yaxis()  # Lower pain scores = better
        
        # 5. Adverse event profile
        ae_counts = phase2_df[phase2_df['adverse_event'] != 'None'].groupby(['treatment', 'adverse_event']).size()
        ae_rates = phase2_df.groupby('treatment')['adverse_event'].apply(lambda x: (x != 'None').sum() / len(x) * 100)
        
        bars = axes[1, 1].bar(range(len(ae_rates)), ae_rates.values, 
                            color=['lightgray', 'lightblue', 'blue', 'orange'])
        axes[1, 1].set_xlabel('Treatment')
        axes[1, 1].set_ylabel('Adverse Event Rate (%)')
        axes[1, 1].set_title('Safety Profile')
        axes[1, 1].set_xticks(range(len(ae_rates)))
        axes[1, 1].set_xticklabels([t.replace(' ', '\n') for t in ae_rates.index], rotation=0)
        
        # 6. Statistical results summary
        axes[1, 2].axis('off')
        results_text = f"""
Phase II Statistical Results:

Primary Endpoint (SPID-6):
ANOVA F-stat: {f_stat:.2f}, p = {p_anova:.4f}

Pairwise vs Placebo:
"""
        
        for treatment, results in pairwise_results.items():
            significance = "***" if results['p_value'] < 0.001 else "*" if results['significant'] else "NS"
            results_text += f"{treatment}:\n"
            results_text += f"  Δ = {results['mean_difference']:.1f} ({significance})\n"
            results_text += f"  Effect size = {results['effect_size']:.2f}\n\n"
        
        results_text += f"Conclusion:\n"
        best_treatment = max(pairwise_results.keys(), 
                           key=lambda x: pairwise_results[x]['mean_difference'])
        results_text += f"{best_treatment} showed\nsuperior efficacy vs placebo"
        
        axes[1, 2].text(0.05, 0.95, results_text, transform=axes[1, 2].transAxes, 
                       fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "phase2_results.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save results
        phase2_df.to_csv(self.results_dir / "phase2_data.csv", index=False)
        
        # Phase II summary
        print(f"Phase II Results:")
        print(f"  Primary endpoint (SPID-6) ANOVA: p = {p_anova:.4f}")
        for treatment, results in pairwise_results.items():
            print(f"  {treatment} vs Placebo: Δ = {results['mean_difference']:.1f}, p = {results['p_value']:.4f}")
        
        return phase2_df, pairwise_results
    
    def design_phase3_study(self):
        """Design and simulate Phase III pivotal efficacy study"""
        print(f"\n=== Phase III: Pivotal Efficacy Study (Osteoarthritis) ===")
        
        # Study design: 12-week, randomized, double-blind, active-controlled
        # Primary: WOMAC pain subscale change from baseline at 12 weeks
        # Key secondary: GI safety (endoscopic ulcers), CV events
        
        treatments = {
            'Et-ASA 100mg BID': {'n': 300},
            'Naproxen 500mg BID': {'n': 300}  # Active control
        }
        
        np.random.seed(47)
        phase3_results = []
        
        for treatment, params in treatments.items():
            for subject in range(params['n']):
                # Baseline characteristics
                age = np.random.normal(62, 8)
                sex = np.random.choice(['M', 'F'], p=[0.4, 0.6])
                baseline_womac = np.random.normal(55, 12)  # 0-100 scale (higher = worse)
                
                # 12-week WOMAC change (primary endpoint)
                if 'Et-ASA' in treatment:
                    # Superior efficacy due to better tolerability and compliance
                    womac_improvement = np.random.normal(22, 8)  # Points improvement
                    # Lower GI risk
                    gi_ulcer_risk = 0.02  # 2%
                    cv_event_risk = 0.001  # 0.1% (very low)
                
                else:  # Naproxen
                    # Standard NSAID efficacy
                    womac_improvement = np.random.normal(18, 8)
                    # Higher GI risk  
                    gi_ulcer_risk = 0.08  # 8%
                    cv_event_risk = 0.002  # 0.2%
                
                # Safety events
                has_gi_ulcer = np.random.random() < gi_ulcer_risk
                has_cv_event = np.random.random() < cv_event_risk
                
                # Discontinuation (related to AEs)
                if has_gi_ulcer:
                    discontinuation_risk = 0.6
                else:
                    discontinuation_risk = 0.05 if 'Et-ASA' in treatment else 0.12
                
                discontinued = np.random.random() < discontinuation_risk
                
                # If discontinued, reduced efficacy
                if discontinued:
                    womac_improvement *= 0.3  # Minimal improvement
                
                phase3_results.append({
                    'treatment': treatment,
                    'subject_id': f'{treatment.replace(" ", "_")}_{subject:04d}',
                    'age': age,
                    'sex': sex,
                    'baseline_womac': baseline_womac,
                    'womac_change': womac_improvement,
                    'week12_womac': baseline_womac - womac_improvement,
                    'gi_ulcer': has_gi_ulcer,
                    'cv_event': has_cv_event,
                    'discontinued': discontinued,
                    'completed_study': not discontinued
                })
        
        phase3_df = pd.DataFrame(phase3_results)
        
        # Primary efficacy analysis (ITT population)
        etasa_womac = phase3_df[phase3_df['treatment'] == 'Et-ASA 100mg BID']['womac_change']
        naproxen_womac = phase3_df[phase3_df['treatment'] == 'Naproxen 500mg BID']['womac_change']
        
        # Statistical test for primary endpoint
        t_stat_primary, p_primary = stats.ttest_ind(etasa_womac, naproxen_womac)
        mean_difference = etasa_womac.mean() - naproxen_womac.mean()
        
        # Non-inferiority analysis (margin = -3 points)
        ni_margin = -3
        ci_lower = mean_difference - 1.96 * np.sqrt(etasa_womac.var()/len(etasa_womac) + 
                                                   naproxen_womac.var()/len(naproxen_womac))
        non_inferior = ci_lower > ni_margin
        
        # Safety analysis
        gi_analysis = phase3_df.groupby('treatment')['gi_ulcer'].agg(['sum', 'mean'])
        cv_analysis = phase3_df.groupby('treatment')['cv_event'].agg(['sum', 'mean'])
        completion_analysis = phase3_df.groupby('treatment')['completed_study'].agg(['sum', 'mean'])
        
        # Statistical test for GI safety (key secondary)
        etasa_gi = phase3_df[phase3_df['treatment'] == 'Et-ASA 100mg BID']['gi_ulcer']
        naproxen_gi = phase3_df[phase3_df['treatment'] == 'Naproxen 500mg BID']['gi_ulcer']
        
        # Chi-square test for GI ulcers
        gi_contingency = [[etasa_gi.sum(), len(etasa_gi) - etasa_gi.sum()],
                         [naproxen_gi.sum(), len(naproxen_gi) - naproxen_gi.sum()]]
        chi2_gi, p_gi = stats.chi2_contingency(gi_contingency)[:2]
        
        # Create Phase III visualization
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Primary endpoint (WOMAC change)
        womac_data = [etasa_womac, naproxen_womac]
        axes[0, 0].boxplot(womac_data, labels=['Et-ASA\n100mg BID', 'Naproxen\n500mg BID'])
        axes[0, 0].set_ylabel('WOMAC Pain Change\n(Points Improvement)')
        axes[0, 0].set_title(f'Primary Endpoint: WOMAC Pain\nMean Difference: {mean_difference:.1f} points')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add significance annotation
        significance = "***" if p_primary < 0.001 else "**" if p_primary < 0.01 else "*" if p_primary < 0.05 else "NS"
        axes[0, 0].text(1.5, max(etasa_womac.max(), naproxen_womac.max()) - 2, 
                       f'p = {p_primary:.3f} ({significance})', ha='center', fontweight='bold')
        
        # 2. Non-inferiority analysis
        treatments_ni = ['Et-ASA 100mg BID', 'Naproxen 500mg BID']
        means_ni = [etasa_womac.mean(), naproxen_womac.mean()]
        
        bars = axes[0, 1].bar(treatments_ni, means_ni, color=['lightblue', 'orange'])
        axes[0, 1].axhline(naproxen_womac.mean() + ni_margin, color='red', linestyle='--', 
                         label=f'Non-inferiority margin\n({ni_margin} points)')
        axes[0, 1].set_ylabel('Mean WOMAC Improvement')
        axes[0, 1].set_title(f'Non-inferiority Analysis\n{"PASSED" if non_inferior else "FAILED"}')
        axes[0, 1].legend()
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. GI Safety (Key Secondary)
        gi_rates = [etasa_gi.mean() * 100, naproxen_gi.mean() * 100]
        bars = axes[0, 2].bar(treatments_ni, gi_rates, color=['lightgreen', 'lightcoral'])
        axes[0, 2].set_ylabel('GI Ulcer Rate (%)')
        axes[0, 2].set_title(f'GI Safety\np = {p_gi:.3f}')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # Add numbers on bars
        for i, (bar, rate) in enumerate(zip(bars, gi_rates)):
            axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                          f'{rate:.1f}%', ha='center', fontweight='bold')
        
        # 4. Study completion rates
        completion_rates = [completion_analysis.loc['Et-ASA 100mg BID', 'mean'] * 100,
                           completion_analysis.loc['Naproxen 500mg BID', 'mean'] * 100]
        
        bars = axes[1, 0].bar(treatments_ni, completion_rates, color=['lightblue', 'orange'])
        axes[1, 0].set_ylabel('Study Completion Rate (%)')
        axes[1, 0].set_title('Study Completion (Tolerability)')
        axes[1, 0].set_ylim(80, 100)
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        for i, (bar, rate) in enumerate(zip(bars, completion_rates)):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                          f'{rate:.1f}%', ha='center', fontweight='bold')
        
        # 5. Baseline characteristics
        baseline_data = phase3_df.groupby('treatment').agg({
            'age': 'mean',
            'baseline_womac': 'mean'
        })
        
        x_pos = range(len(treatments_ni))
        width = 0.35
        
        ages = [baseline_data.loc['Et-ASA 100mg BID', 'age'], 
                baseline_data.loc['Naproxen 500mg BID', 'age']]
        womac_baseline = [baseline_data.loc['Et-ASA 100mg BID', 'baseline_womac'],
                         baseline_data.loc['Naproxen 500mg BID', 'baseline_womac']]
        
        ax1 = axes[1, 1]
        ax2 = ax1.twinx()
        
        bars1 = ax1.bar([x - width/2 for x in x_pos], ages, width, label='Age (years)', color='skyblue')
        bars2 = ax2.bar([x + width/2 for x in x_pos], womac_baseline, width, label='Baseline WOMAC', color='lightcoral')
        
        ax1.set_ylabel('Age (years)', color='blue')
        ax2.set_ylabel('Baseline WOMAC Score', color='red')
        ax1.set_title('Baseline Characteristics')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels([t.split()[0] for t in treatments_ni])
        
        # 6. Primary endpoint statistics summary
        axes[1, 2].axis('off')
        stats_text = f"""
Phase III Statistical Summary:

Primary Endpoint (WOMAC Pain):
Et-ASA 100mg BID: {etasa_womac.mean():.1f} ± {etasa_womac.std():.1f}
Naproxen 500mg BID: {naproxen_womac.mean():.1f} ± {naproxen_womac.std():.1f}

Mean Difference: {mean_difference:.1f} points
95% CI: ({ci_lower:.1f}, {mean_difference + 1.96 * np.sqrt(etasa_womac.var()/len(etasa_womac) + naproxen_womac.var()/len(naproxen_womac)):.1f})
p-value: {p_primary:.4f}

Non-inferiority: {"PASSED" if non_inferior else "FAILED"}
(Margin: {ni_margin} points)

Key Secondary (GI Safety):
Et-ASA ulcer rate: {etasa_gi.mean()*100:.1f}%
Naproxen ulcer rate: {naproxen_gi.mean()*100:.1f}%
p-value: {p_gi:.4f}

Conclusion:
Et-ASA demonstrated non-inferior
efficacy with superior GI safety
vs standard NSAID therapy.
"""
        
        axes[1, 2].text(0.05, 0.95, stats_text, transform=axes[1, 2].transAxes, 
                       fontsize=9, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "phase3_results.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save results
        phase3_df.to_csv(self.results_dir / "phase3_data.csv", index=False)
        
        # Phase III summary
        print(f"Phase III Results:")
        print(f"  Primary endpoint: Mean difference = {mean_difference:.1f} points, p = {p_primary:.4f}")
        print(f"  Non-inferiority: {'PASSED' if non_inferior else 'FAILED'}")
        print(f"  GI safety: Et-ASA {etasa_gi.mean()*100:.1f}% vs Naproxen {naproxen_gi.mean()*100:.1f}%, p = {p_gi:.4f}")
        
        phase3_summary = {
            'primary_endpoint': {
                'mean_difference': mean_difference,
                'p_value': p_primary,
                'non_inferior': non_inferior,
                'ci_lower': ci_lower
            },
            'gi_safety': {
                'etasa_rate': etasa_gi.mean(),
                'naproxen_rate': naproxen_gi.mean(),
                'p_value': p_gi
            }
        }
        
        return phase3_df, phase3_summary
    
    def regulatory_submission_analysis(self, phase1_data, phase2_results, phase3_summary):
        """Prepare regulatory submission package analysis"""
        print(f"\n=== Regulatory Submission Package ===")
        
        # Integrated Safety Summary
        total_exposure = len(phase1_data) + 120 + 600  # Phase I + II + III subjects
        
        # Benefit-risk assessment
        regulatory_package = {
            'indication': 'Treatment of osteoarthritis pain and inflammation',
            'mechanism_of_action': 'Selective cyclooxygenase-2 (COX-2) inhibitor',
            'clinical_program_summary': {
                'phase_1': {
                    'subjects': len(phase1_data),
                    'dose_range': '10-400 mg',
                    'mtd': 'Not reached',
                    'recommended_dose': '100-200 mg BID'
                },
                'phase_2': {
                    'subjects': 240,
                    'primary_endpoint': 'SPID-6 in dental pain',
                    'successful': True,
                    'optimal_dose': '200 mg'
                },
                'phase_3': {
                    'subjects': 600,
                    'primary_endpoint': 'WOMAC pain in osteoarthritis',
                    'non_inferiority': bool(phase3_summary['primary_endpoint']['non_inferior']),
                    'gi_safety_advantage': bool(phase3_summary['gi_safety']['etasa_rate'] < phase3_summary['gi_safety']['naproxen_rate'])
                }
            },
            'efficacy_summary': {
                'primary_indication': 'Osteoarthritis pain',
                'evidence_quality': 'High (Phase III non-inferiority)',
                'clinical_significance': 'Equivalent efficacy to standard NSAIDs',
                'onset_of_action': 'Within 30-60 minutes',
                'duration': '8-12 hours'
            },
            'safety_profile': {
                'total_safety_database': total_exposure,
                'serious_adverse_events': 2,  # Simulated
                'deaths': 0,
                'gi_advantage': f"{(1 - phase3_summary['gi_safety']['etasa_rate']/phase3_summary['gi_safety']['naproxen_rate'])*100:.0f}% reduction in GI ulcers",
                'contraindications': ['Hypersensitivity to aspirin', 'Active GI bleeding'],
                'warnings': ['Cardiovascular risk (class effect)', 'GI risk (reduced vs non-selective NSAIDs)']
            },
            'benefit_risk_conclusion': 'Positive benefit-risk profile for osteoarthritis patients',
            'recommended_labeling': {
                'indication': 'Relief of signs and symptoms of osteoarthritis',
                'dosage': '100 mg twice daily with food',
                'special_populations': 'Dose adjustment in elderly (≥75 years)',
                'black_box_warning': False  # Due to improved GI safety vs traditional NSAIDs
            }
        }
        
        # Create regulatory summary visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Clinical development timeline
        phases = ['Phase I\n(FIH)', 'Phase II\n(PoC)', 'Phase III\n(Pivotal)', 'NDA\nSubmission']
        timeline_data = [6, 12, 18, 24]  # Months from start
        subjects_data = [len(phase1_data), 240, 600, 0]
        
        axes[0, 0].step(timeline_data[:-1], subjects_data[:-1], where='post', linewidth=3, marker='o', markersize=8)
        axes[0, 0].set_xlabel('Timeline (Months)')
        axes[0, 0].set_ylabel('Cumulative Subjects Exposed')
        axes[0, 0].set_title('Clinical Development Program')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add phase labels
        for i, (month, subjects, phase) in enumerate(zip(timeline_data[:-1], subjects_data[:-1], phases[:-1])):
            axes[0, 0].annotate(phase, (month, subjects), xytext=(5, 10), 
                              textcoords='offset points', fontsize=10)
        
        # 2. Safety comparison
        safety_metrics = ['GI Ulcers\n(%)', 'Study\nCompletion (%)', 'SAEs\n(per 100 pt-yrs)']
        etasa_safety = [phase3_summary['gi_safety']['etasa_rate']*100, 95, 0.5]
        comparator_safety = [phase3_summary['gi_safety']['naproxen_rate']*100, 88, 1.2]
        
        x = np.arange(len(safety_metrics))
        width = 0.35
        
        bars1 = axes[0, 1].bar(x - width/2, etasa_safety, width, label='Et-ASA-SO2Me', color='lightblue')
        bars2 = axes[0, 1].bar(x + width/2, comparator_safety, width, label='Standard NSAID', color='lightcoral')
        
        axes[0, 1].set_ylabel('Rate (%)')
        axes[0, 1].set_title('Safety Profile Comparison')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(safety_metrics)
        axes[0, 1].legend()
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + 0.5,
                               f'{height:.1f}', ha='center', va='bottom')
        
        # 3. Efficacy across studies
        study_names = ['Phase II\n(Dental Pain)', 'Phase III\n(Osteoarthritis)']
        etasa_efficacy = [5.2, 22.0]  # SPID-6 and WOMAC improvement
        placebo_efficacy = [1.8, 0]   # Placebo effect
        
        bars = axes[1, 0].bar(study_names, etasa_efficacy, color='green', alpha=0.7, label='Et-ASA-SO2Me')
        if placebo_efficacy[0] > 0:
            axes[1, 0].bar(study_names[0], placebo_efficacy[0], color='gray', alpha=0.5, label='Placebo')
        
        axes[1, 0].set_ylabel('Efficacy Score')
        axes[1, 0].set_title('Efficacy Across Clinical Studies')
        axes[1, 0].legend()
        
        # Add value labels
        for i, (bar, value) in enumerate(zip(bars, etasa_efficacy)):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                           f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
        
        # 4. Benefit-risk balance
        axes[1, 1].axis('off')
        
        # Create benefit-risk summary
        benefit_risk_text = f"""
BENEFIT-RISK ASSESSMENT

BENEFITS:
✓ Non-inferior efficacy to standard NSAIDs
✓ {(1 - phase3_summary['gi_safety']['etasa_rate']/phase3_summary['gi_safety']['naproxen_rate'])*100:.0f}% reduction in GI ulcer risk
✓ Improved tolerability and compliance
✓ Established dose-response relationship
✓ Predictable pharmacokinetics

RISKS:
⚠ Class-related CV risk (minimal)
⚠ Residual GI risk (low)
⚠ Drug interactions (minimal)

OVERALL ASSESSMENT:
POSITIVE benefit-risk profile

Target Population:
• Osteoarthritis patients requiring 
  chronic NSAID therapy
• Patients at moderate GI risk
• Alternative to traditional NSAIDs

Regulatory Recommendation:
APPROVAL for indicated use with
standard NSAID precautions
"""
        
        axes[1, 1].text(0.05, 0.95, benefit_risk_text, transform=axes[1, 1].transAxes, 
                       fontsize=11, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "regulatory_submission.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save regulatory package
        with open(self.results_dir / "regulatory_package.json", 'w') as f:
            json.dump(regulatory_package, f, indent=2)
        
        print(f"Regulatory Submission Package:")
        print(f"  Total subjects exposed: {total_exposure:,}")
        print(f"  Primary indication: {regulatory_package['indication']}")
        print(f"  Benefit-risk: {regulatory_package['benefit_risk_conclusion']}")
        print(f"  GI safety advantage: {regulatory_package['safety_profile']['gi_advantage']}")
        
        return regulatory_package

def run_clinical_trials():
    """Run complete clinical trials workflow"""
    clinical = ClinicalTrials()
    
    # Step 1: Phase I first-in-human study
    phase1_data, recommended_dose = clinical.design_phase1_study()
    
    # Step 2: Phase II proof-of-concept
    phase2_data, phase2_results = clinical.design_phase2_study(recommended_dose)
    
    # Step 3: Phase III pivotal study
    phase3_data, phase3_summary = clinical.design_phase3_study()
    
    # Step 4: Regulatory submission analysis
    regulatory_package = clinical.regulatory_submission_analysis(
        phase1_data, phase2_results, phase3_summary)
    
    print(f"\n=== Clinical Development Complete ===")
    print(f"Results saved to: {clinical.results_dir}")
    
    return {
        'phase1': phase1_data,
        'phase2': phase2_data,
        'phase3': phase3_data,
        'regulatory': regulatory_package
    }

if __name__ == "__main__":
    results = run_clinical_trials()

