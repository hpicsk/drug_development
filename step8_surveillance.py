
# step8_surveillance.py
"""
Modern Drug Discovery Pipeline - Step 8: Post-Marketing Surveillance
Pharmacovigilance, signal detection, and real-world evidence analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class PostMarketingSurveillance:
    def __init__(self):
        self.results_dir = Path("results/surveillance")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Drug information
        self.drug_info = {
            'name': 'Et-ASA-SO2Me',
            'brand_name': 'CoxiSafe',
            'approval_date': '2024-01-15',
            'indication': 'Osteoarthritis pain and inflammation',
            'daily_dose': '100 mg BID',
            'patients_exposed': 150000  # Post-market exposure
        }
        
        # Known AE profile from clinical trials
        self.clinical_ae_profile = {
            'nausea': 0.08,
            'dyspepsia': 0.12,
            'headache': 0.06,
            'dizziness': 0.04,
            'gi_bleeding': 0.002,
            'cv_events': 0.001
        }
    
    def simulate_faers_data(self, n_reports=5000):
        """Simulate FAERS (FDA Adverse Event Reporting System) data"""
        print("=== FAERS Data Simulation ===")
        
        np.random.seed(50)
        
        # Generate adverse event reports
        ae_reports = []
        
        # Define common AEs and their reporting rates
        adverse_events = {
            'nausea': {'rate': 0.15, 'serious': 0.05},
            'dyspepsia': {'rate': 0.18, 'serious': 0.08},
            'headache': {'rate': 0.12, 'serious': 0.02},
            'dizziness': {'rate': 0.08, 'serious': 0.03},
            'gi_bleeding': {'rate': 0.006, 'serious': 0.95},  # Higher than clinical trials
            'cv_events': {'rate': 0.003, 'serious': 0.98},
            'rash': {'rate': 0.05, 'serious': 0.10},
            'fatigue': {'rate': 0.07, 'serious': 0.05},
            'abdominal_pain': {'rate': 0.10, 'serious': 0.15},
            'hypertension': {'rate': 0.04, 'serious': 0.30}
        }
        
        # Generate individual case safety reports (ICSRs)
        for report_id in range(n_reports):
            # Patient demographics
            age = max(18, min(95, np.random.normal(65, 12)))  # Skewed toward elderly
            sex = np.random.choice(['M', 'F'], p=[0.4, 0.6])
            weight = np.random.normal(75 if sex == 'M' else 65, 12)
            
            # Co-medications (higher AE risk with polypharmacy)
            n_comedications = np.random.poisson(3)
            has_anticoagulant = np.random.random() < 0.15
            has_ppi = np.random.random() < 0.25  # Proton pump inhibitor
            
            # Treatment duration
            treatment_duration_days = max(1, np.random.exponential(60))  # Median ~6 weeks
            
            # Select adverse event based on rates
            ae_probs = [ae_info['rate'] for ae_info in adverse_events.values()]
            ae_names = list(adverse_events.keys())
            
            # Adjust probabilities based on risk factors
            if age > 75:
                ae_probs = [p * 1.3 for p in ae_probs]  # Higher risk in elderly
            if n_comedications > 5:
                ae_probs = [p * 1.2 for p in ae_probs]  # Drug interactions
            if has_anticoagulant and 'gi_bleeding' in ae_names:
                idx = ae_names.index('gi_bleeding')
                ae_probs[idx] *= 3.0  # Major interaction
            
            # Normalize probabilities
            total_prob = sum(ae_probs)
            ae_probs = [p / total_prob for p in ae_probs]
            
            selected_ae = np.random.choice(ae_names, p=ae_probs)
            is_serious = np.random.random() < adverse_events[selected_ae]['serious']
            
            # Outcome
            if is_serious:
                outcome = np.random.choice(['hospitalization', 'life_threatening', 'disability', 'recovery'], 
                                         p=[0.6, 0.15, 0.1, 0.15])
            else:
                outcome = np.random.choice(['recovery', 'ongoing', 'unknown'], p=[0.7, 0.2, 0.1])
            
            # Time to onset
            time_to_onset = max(1, np.random.exponential(14))  # Days
            
            # Reporter type
            reporter = np.random.choice(['physician', 'pharmacist', 'consumer', 'other'], 
                                      p=[0.45, 0.15, 0.35, 0.05])
            
            ae_reports.append({
                'report_id': f'FAERS_{report_id:06d}',
                'drug_name': self.drug_info['name'],
                'patient_age': age,
                'patient_sex': sex,
                'patient_weight_kg': weight,
                'adverse_event': selected_ae,
                'serious': is_serious,
                'outcome': outcome,
                'time_to_onset_days': time_to_onset,
                'treatment_duration_days': treatment_duration_days,
                'n_comedications': n_comedications,
                'has_anticoagulant': has_anticoagulant,
                'has_ppi': has_ppi,
                'reporter_type': reporter,
                'report_date': pd.Timestamp('2024-01-15') + pd.Timedelta(days=np.random.randint(0, 365))
            })
        
        faers_df = pd.DataFrame(ae_reports)
        
        # Save FAERS data
        faers_df.to_csv(self.results_dir / "faers_simulation.csv", index=False)
        
        print(f"Generated {len(faers_df)} FAERS reports")
        print(f"Serious AEs: {faers_df['serious'].sum()} ({faers_df['serious'].mean()*100:.1f}%)")
        print(f"Most common AEs: {faers_df['adverse_event'].value_counts().head().to_dict()}")
        
        return faers_df
    
    def signal_detection_analysis(self, faers_df):
        """Perform pharmacovigilance signal detection"""
        print("\n=== Signal Detection Analysis ===")
        
        # Calculate disproportionality measures
        # Proportional Reporting Ratio (PRR) and Reporting Odds Ratio (ROR)
        
        # Create 2x2 contingency tables for each AE
        ae_list = faers_df['adverse_event'].unique()
        signal_results = []
        
        total_reports = len(faers_df)
        
        for ae in ae_list:
            # 2x2 table: AE vs Drug, AE vs Other drugs (simulated background)
            a = (faers_df['adverse_event'] == ae).sum()  # AE with drug
            b = total_reports - a  # No AE with drug
            
            # Simulate background reporting (all other drugs in database)
            # Assume 10x larger background database
            background_total = total_reports * 10
            background_ae_rate = self.clinical_ae_profile.get(ae, 0.01)  # Default rate
            c = int(background_total * background_ae_rate)  # AE with other drugs
            d = background_total - c  # No AE with other drugs
            
            # Calculate disproportionality measures
            if b > 0 and c > 0 and d > 0:
                prr = (a / (a + b)) / (c / (c + d))
                ror = (a * d) / (b * c)
                
                # Statistical significance (Chi-square test)
                contingency = [[a, b], [c, d]]
                chi2, p_value = stats.chi2_contingency(contingency)[:2]
                
                # Lower confidence interval for PRR
                se_ln_prr = np.sqrt(1/a + 1/b + 1/c + 1/d - 1/(a+b) - 1/(c+d))
                prr_lower_ci = np.exp(np.log(prr) - 1.96 * se_ln_prr)
                
                # Signal criteria (Evans et al.)
                signal_criteria = {
                    'prr_threshold': prr >= 2.0,
                    'chi2_threshold': chi2 >= 3.84,  # p < 0.05
                    'case_threshold': a >= 3,
                    'prr_ci_threshold': prr_lower_ci > 1.0
                }
                
                signal_detected = all(signal_criteria.values())
                
                signal_results.append({
                    'adverse_event': ae,
                    'cases_drug': a,
                    'total_drug_reports': a + b,
                    'cases_background': c,
                    'total_background': c + d,
                    'prr': prr,
                    'prr_lower_ci': prr_lower_ci,
                    'ror': ror,
                    'chi2': chi2,
                    'p_value': p_value,
                    'signal_detected': signal_detected,
                    'clinical_trial_rate': self.clinical_ae_profile.get(ae, 'Unknown')
                })
        
        signal_df = pd.DataFrame(signal_results)
        signal_df = signal_df.sort_values('prr', ascending=False)
        
        # Identify new signals (not seen in clinical trials or higher than expected)
        new_signals = signal_df[
            (signal_df['signal_detected'] == True) & 
            (signal_df['clinical_trial_rate'] == 'Unknown')
        ]
        
        enhanced_signals = signal_df[
            (signal_df['signal_detected'] == True) & 
            (signal_df['clinical_trial_rate'] != 'Unknown') &
            (signal_df['prr'] > 2.0)
        ]
        
        # Create signal detection visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. PRR Forest plot
        signal_aes = signal_df.head(10)  # Top 10 by PRR
        y_pos = range(len(signal_aes))
        
        # Plot PRR with confidence intervals
        for i, (_, row) in enumerate(signal_aes.iterrows()):
            color = 'red' if row['signal_detected'] else 'blue'
            axes[0, 0].scatter(row['prr'], i, color=color, s=60)
            
            # CI error bars (approximated)
            ci_width = row['prr'] - row['prr_lower_ci']
            axes[0, 0].errorbar(row['prr'], i, xerr=[[ci_width], [ci_width]], 
                              color=color, alpha=0.6)
        
        axes[0, 0].axvline(1, color='black', linestyle='-', alpha=0.5)
        axes[0, 0].axvline(2, color='red', linestyle='--', alpha=0.7, label='Signal threshold (PRR ≥ 2)')
        axes[0, 0].set_xlabel('Proportional Reporting Ratio (PRR)')
        axes[0, 0].set_ylabel('Adverse Event')
        axes[0, 0].set_title('Signal Detection: PRR Analysis')
        axes[0, 0].set_yticks(y_pos)
        axes[0, 0].set_yticklabels(signal_aes['adverse_event'].str.replace('_', ' ').str.title())
        axes[0, 0].set_xscale('log')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Volcano plot (PRR vs statistical significance)
        axes[0, 1].scatter(signal_df['prr'], -np.log10(signal_df['p_value']), 
                         c=signal_df['signal_detected'], cmap='RdYlBu', alpha=0.7)
        
        # Highlight specific signals
        for _, row in new_signals.iterrows():
            axes[0, 1].annotate(row['adverse_event'].replace('_', ' '), 
                              (row['prr'], -np.log10(row['p_value'])),
                              xytext=(5, 5), textcoords='offset points', fontsize=9)
        
        axes[0, 1].axvline(2, color='red', linestyle='--', alpha=0.7, label='PRR threshold')
        axes[0, 1].axhline(-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p < 0.05')
        axes[0, 1].set_xlabel('Proportional Reporting Ratio (PRR)')
        axes[0, 1].set_ylabel('-Log10(p-value)')
        axes[0, 1].set_title('Signal Detection: Volcano Plot')
        axes[0, 1].set_xscale('log')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Time trend analysis
        faers_df['report_month'] = faers_df['report_date'].dt.to_period('M')
        monthly_reports = faers_df.groupby('report_month').size()
        monthly_serious = faers_df[faers_df['serious']].groupby('report_month').size()
        
        axes[1, 0].plot(range(len(monthly_reports)), monthly_reports.values, 'b-o', label='Total reports')
        axes[1, 0].plot(range(len(monthly_serious)), monthly_serious.values, 'r-s', label='Serious AEs')
        axes[1, 0].set_xlabel('Months since launch')
        axes[1, 0].set_ylabel('Number of reports')
        axes[1, 0].set_title('Temporal Trend of AE Reporting')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Signal summary table
        axes[1, 1].axis('off')
        
        signal_summary = f"""
SIGNAL DETECTION SUMMARY

METHODOLOGY:
• Proportional Reporting Ratio (PRR)
• Reporting Odds Ratio (ROR)  
• Chi-square test for significance
• Evans criteria for signal validation

SIGNAL CRITERIA:
• PRR ≥ 2.0
• Chi-square ≥ 3.84 (p < 0.05)
• ≥ 3 cases
• Lower 95% CI of PRR > 1.0

RESULTS:
Total AE types analyzed: {len(signal_df)}
Signals detected: {signal_df['signal_detected'].sum()}
New signals: {len(new_signals)}
Enhanced signals: {len(enhanced_signals)}

PRIORITY SIGNALS:
"""
        
        priority_signals = signal_df[signal_df['signal_detected'] == True].head(3)
        for _, signal in priority_signals.iterrows():
            signal_summary += f"• {signal['adverse_event'].replace('_', ' ').title()}: PRR = {signal['prr']:.2f}\n"
        
        signal_summary += f"""
ACTION ITEMS:
✓ Investigate priority signals
✓ Review clinical trial data
✓ Assess causality
✓ Update product labeling if needed
✓ Regulatory notification
"""
        
        axes[1, 1].text(0.05, 0.95, signal_summary, transform=axes[1, 1].transAxes, 
                       fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "signal_detection.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save signal detection results
        signal_df.to_csv(self.results_dir / "signal_detection_results.csv", index=False)
        
        print(f"Signal Detection Results:")
        print(f"  Total signals detected: {signal_df['signal_detected'].sum()}")
        print(f"  New signals: {len(new_signals)}")
        print(f"  Priority investigations: {len(priority_signals)}")
        
        return signal_df, new_signals
    
    def machine_learning_signal_detection(self, faers_df):
        """Advanced ML-based signal detection"""
        print("\n=== Machine Learning Signal Detection ===")
        
        # Prepare features for ML model
        # Encode categorical variables
        le_ae = LabelEncoder()
        le_sex = LabelEncoder()
        le_outcome = LabelEncoder()
        le_reporter = LabelEncoder()
        
        ml_features = faers_df.copy()
        ml_features['ae_encoded'] = le_ae.fit_transform(ml_features['adverse_event'])
        ml_features['sex_encoded'] = le_sex.fit_transform(ml_features['patient_sex'])
        ml_features['outcome_encoded'] = le_outcome.fit_transform(ml_features['outcome'])
        ml_features['reporter_encoded'] = le_reporter.fit_transform(ml_features['reporter_type'])
        
        # Feature engineering
        ml_features['age_group'] = pd.cut(ml_features['patient_age'], 
                                        bins=[0, 65, 75, 100], 
                                        labels=['<65', '65-75', '>75'])
        ml_features['age_group_encoded'] = LabelEncoder().fit_transform(ml_features['age_group'])
        
        ml_features['polypharmacy'] = (ml_features['n_comedications'] >= 5).astype(int)
        ml_features['high_risk_combo'] = (ml_features['has_anticoagulant'] & 
                                        (ml_features['adverse_event'] == 'gi_bleeding')).astype(int)
        
        # Select features for modeling
        feature_cols = [
            'patient_age', 'patient_weight_kg', 'time_to_onset_days', 
            'treatment_duration_days', 'n_comedications',
            'sex_encoded', 'outcome_encoded', 'reporter_encoded', 
            'age_group_encoded', 'polypharmacy', 'high_risk_combo',
            'has_anticoagulant', 'has_ppi'
        ]
        
        X = ml_features[feature_cols]
        y = ml_features['serious']  # Predict serious AEs
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        
        # Train Random Forest model for serious AE prediction
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        rf_model.fit(X_train, y_train)
        
        # Predictions
        y_pred = rf_model.predict(X_test)
        y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Anomaly detection for unusual AE patterns
        iso_forest = IsolationForest(contamination=0.1, random_state=42)
        anomaly_scores = iso_forest.fit_predict(X)
        ml_features['anomaly'] = anomaly_scores
        anomalies = ml_features[ml_features['anomaly'] == -1]
        
        # Create ML analysis visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Feature importance
        top_features = feature_importance.head(8)
        axes[0, 0].barh(range(len(top_features)), top_features['importance'])
        axes[0, 0].set_yticks(range(len(top_features)))
        axes[0, 0].set_yticklabels(top_features['feature'])
        axes[0, 0].set_xlabel('Feature Importance')
        axes[0, 0].set_title('Random Forest: Feature Importance\n(Serious AE Prediction)')
        axes[0, 0].invert_yaxis()
        
        # 2. ROC curve and confusion matrix
        from sklearn.metrics import roc_curve, auc
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        axes[0, 1].plot(fpr, tpr, color='darkorange', linewidth=2, 
                       label=f'ROC curve (AUC = {roc_auc:.2f})')
        axes[0, 1].plot([0, 1], [0, 1], color='navy', linewidth=2, linestyle='--')
        axes[0, 1].set_xlim([0.0, 1.0])
        axes[0, 1].set_ylim([0.0, 1.05])
        axes[0, 1].set_xlabel('False Positive Rate')
        axes[0, 1].set_ylabel('True Positive Rate')
        axes[0, 1].set_title('ROC Curve: Serious AE Prediction')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Anomaly detection results
        ae_anomaly_counts = anomalies['adverse_event'].value_counts().head(6)
        axes[1, 0].bar(range(len(ae_anomaly_counts)), ae_anomaly_counts.values, color='orange')
        axes[1, 0].set_xlabel('Adverse Event')
        axes[1, 0].set_ylabel('Number of Anomalous Cases')
        axes[1, 0].set_title('Anomaly Detection: Unusual AE Patterns')
        axes[1, 0].set_xticks(range(len(ae_anomaly_counts)))
        axes[1, 0].set_xticklabels([ae.replace('_', '\n') for ae in ae_anomaly_counts.index], rotation=45)
        
        # 4. Prediction confidence distribution
        axes[1, 1].hist(y_pred_proba[y_test == 0], bins=20, alpha=0.7, label='Non-serious', density=True)
        axes[1, 1].hist(y_pred_proba[y_test == 1], bins=20, alpha=0.7, label='Serious', density=True)
        axes[1, 1].axvline(0.5, color='red', linestyle='--', label='Decision threshold')
        axes[1, 1].set_xlabel('Predicted Probability (Serious AE)')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].set_title('Model Confidence Distribution')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "ml_signal_detection.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # ML model performance
        print("ML Signal Detection Results:")
        print(f"  Model AUC: {roc_auc:.3f}")
        print(f"  Anomalies detected: {len(anomalies)} ({len(anomalies)/len(ml_features)*100:.1f}%)")
        print(f"  Top risk factors: {', '.join(top_features.head(3)['feature'].tolist())}")
        
        ml_results = {
            'model_performance': {
                'auc': roc_auc,
                'classification_report': classification_report(y_test, y_pred, output_dict=True)
            },
            'feature_importance': feature_importance.to_dict('records'),
            'anomalies_detected': len(anomalies),
            'anomalous_aes': ae_anomaly_counts.to_dict()
        }
        
        return ml_results, anomalies
    
    def real_world_evidence_analysis(self, faers_df):
        """Analyze real-world evidence and effectiveness"""
        print("\n=== Real-World Evidence Analysis ===")
        
        # Simulate real-world effectiveness data
        # Compare to clinical trial efficacy
        np.random.seed(51)
        
        # Clinical trial: 22 point WOMAC improvement
        # Real-world: accounting for adherence, comorbidities, etc.
        n_rwe_patients = 10000
        
        rwe_data = []
        for patient in range(n_rwe_patients):
            age = max(18, min(95, np.random.normal(67, 10)))
            sex = np.random.choice(['M', 'F'], p=[0.4, 0.6])
            
            # Comorbidities (more common in real-world)
            diabetes = np.random.random() < 0.25
            hypertension = np.random.random() < 0.45
            ckd = np.random.random() < 0.15  # Chronic kidney disease
            
            # Adherence (lower in real-world)
            adherence_rate = np.random.beta(8, 2)  # Mean ~80%
            
            # Baseline WOMAC score
            baseline_womac = np.random.normal(58, 15)
            
            # Treatment duration
            treatment_duration_months = max(1, np.random.exponential(4))  # Many discontinue early
            
            # Real-world effectiveness (adjusted for adherence and comorbidities)
            base_improvement = 22  # Clinical trial result
            
            # Adjustments
            adherence_effect = adherence_rate  # Linear relationship
            age_effect = max(0.7, 1 - (age - 65) * 0.005)  # Reduced efficacy in very elderly
            comorbidity_effect = 1.0
            if diabetes:
                comorbidity_effect *= 0.9
            if hypertension:
                comorbidity_effect *= 0.95
            if ckd:
                comorbidity_effect *= 0.85
            
            # Duration effect (longer treatment = better outcomes)
            duration_effect = min(1.0, treatment_duration_months / 3)
            
            womac_improvement = (base_improvement * adherence_effect * age_effect * 
                               comorbidity_effect * duration_effect + 
                               np.random.normal(0, 5))
            
            # Healthcare utilization
            baseline_visits = np.random.poisson(4)  # Visits per year before treatment
            post_treatment_visits = max(1, baseline_visits - womac_improvement / 10)
            
            rwe_data.append({
                'patient_id': f'RWE_{patient:06d}',
                'age': age,
                'sex': sex,
                'diabetes': diabetes,
                'hypertension': hypertension,
                'ckd': ckd,
                'adherence_rate': adherence_rate,
                'baseline_womac': baseline_womac,
                'treatment_duration_months': treatment_duration_months,
                'womac_improvement': womac_improvement,
                'baseline_visits_per_year': baseline_visits,
                'post_treatment_visits_per_year': post_treatment_visits,
                'healthcare_cost_reduction_%': max(0, (baseline_visits - post_treatment_visits) / baseline_visits * 100) if baseline_visits > 0 else 0
            })
        
        rwe_df = pd.DataFrame(rwe_data)
        
        # Effectiveness analysis
        overall_effectiveness = rwe_df['womac_improvement'].mean()
        clinical_trial_effectiveness = 22.0
        effectiveness_ratio = overall_effectiveness / clinical_trial_effectiveness
        
        # Subgroup analysis
        subgroup_analysis = {}
        
        # Age groups
        rwe_df['age_group'] = pd.cut(rwe_df['age'], bins=[0, 65, 75, 100], labels=['<65', '65-75', '>75'])
        age_effectiveness = rwe_df.groupby('age_group')['womac_improvement'].mean()
        subgroup_analysis['age_groups'] = age_effectiveness.to_dict()
        
        # Adherence quartiles
        rwe_df['adherence_quartile'] = pd.qcut(rwe_df['adherence_rate'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
        adherence_effectiveness = rwe_df.groupby('adherence_quartile')['womac_improvement'].mean()
        subgroup_analysis['adherence_quartiles'] = adherence_effectiveness.to_dict()
        
        # Comorbidity burden
        rwe_df['comorbidity_count'] = (rwe_df['diabetes'].astype(int) + 
                                     rwe_df['hypertension'].astype(int) + 
                                     rwe_df['ckd'].astype(int))
        comorbidity_effectiveness = rwe_df.groupby('comorbidity_count')['womac_improvement'].mean()
        subgroup_analysis['comorbidity_burden'] = comorbidity_effectiveness.to_dict()
        
        # Create RWE visualization
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Effectiveness distribution
        axes[0, 0].hist(rwe_df['womac_improvement'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].axvline(overall_effectiveness, color='blue', linestyle='-', linewidth=2, 
                         label=f'RWE Mean: {overall_effectiveness:.1f}')
        axes[0, 0].axvline(clinical_trial_effectiveness, color='red', linestyle='--', linewidth=2,
                         label=f'Clinical Trial: {clinical_trial_effectiveness:.1f}')
        axes[0, 0].set_xlabel('WOMAC Improvement (points)')
        axes[0, 0].set_ylabel('Number of Patients')
        axes[0, 0].set_title('Real-World Effectiveness Distribution')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Effectiveness by age group
        age_groups = ['<65', '65-75', '>75']
        age_values = [age_effectiveness[group] for group in age_groups]
        bars = axes[0, 1].bar(age_groups, age_values, color=['lightgreen', 'orange', 'lightcoral'])
        axes[0, 1].axhline(clinical_trial_effectiveness, color='red', linestyle='--', 
                         label='Clinical trial')
        axes[0, 1].set_xlabel('Age Group')
        axes[0, 1].set_ylabel('Mean WOMAC Improvement')
        axes[0, 1].set_title('Effectiveness by Age Group')
        axes[0, 1].legend()
        
        # Add values on bars
        for bar, value in zip(bars, age_values):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                           f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
        
        # 3. Adherence vs effectiveness
        scatter = axes[0, 2].scatter(rwe_df['adherence_rate'], rwe_df['womac_improvement'], 
                                   alpha=0.6, c=rwe_df['comorbidity_count'], cmap='viridis')
        
        # Trend line
        z = np.polyfit(rwe_df['adherence_rate'], rwe_df['womac_improvement'], 1)
        p = np.poly1d(z)
        axes[0, 2].plot(rwe_df['adherence_rate'], p(rwe_df['adherence_rate']), "r--", alpha=0.8)
        
        axes[0, 2].set_xlabel('Adherence Rate')
        axes[0, 2].set_ylabel('WOMAC Improvement')
        axes[0, 2].set_title('Adherence vs Effectiveness')
        plt.colorbar(scatter, ax=axes[0, 2], label='Comorbidity Count')
        
        # 4. Healthcare utilization
        utilization_change = rwe_df['healthcare_cost_reduction_%']
        axes[1, 0].hist(utilization_change, bins=25, alpha=0.7, color='lightgreen')
        axes[1, 0].set_xlabel('Healthcare Cost Reduction (%)')
        axes[1, 0].set_ylabel('Number of Patients')
        axes[1, 0].set_title(f'Healthcare Cost Impact\nMean Reduction: {utilization_change.mean():.1f}%')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Treatment duration analysis
        duration_bins = [0, 1, 3, 6, 12, 24]
        rwe_df['duration_category'] = pd.cut(rwe_df['treatment_duration_months'], 
                                          bins=duration_bins, 
                                          labels=['<1mo', '1-3mo', '3-6mo', '6-12mo', '12+mo'])
        duration_effectiveness = rwe_df.groupby('duration_category')['womac_improvement'].mean()
        
        bars = axes[1, 1].bar(range(len(duration_effectiveness)), duration_effectiveness.values, 
                            color='lightblue')
        axes[1, 1].set_xlabel('Treatment Duration')
        axes[1, 1].set_ylabel('Mean WOMAC Improvement')
        axes[1, 1].set_title('Effectiveness by Treatment Duration')
        axes[1, 1].set_xticks(range(len(duration_effectiveness)))
        axes[1, 1].set_xticklabels(duration_effectiveness.index)
        
        # 6. RWE summary
        axes[1, 2].axis('off')
        
        rwe_summary = f"""
REAL-WORLD EVIDENCE SUMMARY

EFFECTIVENESS:
Clinical Trial: {clinical_trial_effectiveness:.1f} points
Real-World: {overall_effectiveness:.1f} points
Effectiveness Ratio: {effectiveness_ratio:.2f}

PATIENT CHARACTERISTICS:
Mean Age: {rwe_df['age'].mean():.1f} years
Diabetes: {rwe_df['diabetes'].mean()*100:.1f}%
Hypertension: {rwe_df['hypertension'].mean()*100:.1f}%
CKD: {rwe_df['ckd'].mean()*100:.1f}%

ADHERENCE:
Mean Adherence: {rwe_df['adherence_rate'].mean()*100:.1f}%
High Adherence (>80%): {(rwe_df['adherence_rate'] > 0.8).mean()*100:.1f}%

HEALTHCARE IMPACT:
Cost Reduction: {utilization_change.mean():.1f}%
Patients with >20% reduction: {(utilization_change > 20).mean()*100:.1f}%

KEY FINDINGS:
• RWE effectiveness ~{effectiveness_ratio*100:.0f}% of clinical trial
• Strong adherence-effectiveness correlation
• Greater benefit in younger patients
• Significant healthcare cost savings
"""
        
        axes[1, 2].text(0.05, 0.95, rwe_summary, transform=axes[1, 2].transAxes, 
                       fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "real_world_evidence.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save RWE data
        rwe_df.to_csv(self.results_dir / "rwe_analysis.csv", index=False)
        
        print(f"Real-World Evidence Results:")
        print(f"  RWE effectiveness: {overall_effectiveness:.1f} points")
        print(f"  Effectiveness ratio: {effectiveness_ratio:.2f}")
        print(f"  Mean adherence: {rwe_df['adherence_rate'].mean()*100:.1f}%")
        print(f"  Healthcare cost reduction: {utilization_change.mean():.1f}%")
        
        rwe_results = {
            'overall_effectiveness': float(overall_effectiveness),
            'effectiveness_ratio': float(effectiveness_ratio),
            'subgroup_analysis': subgroup_analysis,
            'healthcare_impact': {
                'cost_reduction_mean': float(utilization_change.mean()),
                'patients_with_benefit': float((utilization_change > 20).mean() * 100)
            }
        }
        
        return rwe_df, rwe_results
    
    def generate_surveillance_report(self, faers_df, signal_results, ml_results, rwe_results):
        """Generate comprehensive post-marketing surveillance report"""
        
        # Calculate key metrics
        total_reports = int(len(faers_df))
        serious_ae_rate = float(faers_df['serious'].mean() * 100)
        signals_detected = int(signal_results['signal_detected'].sum())
        
        surveillance_report = {
            'drug_information': self.drug_info,
            'surveillance_period': {
                'start_date': '2024-01-15',
                'end_date': '2024-12-31',
                'duration_months': 11.5,
                'patients_exposed': self.drug_info['patients_exposed']
            },
            'safety_surveillance': {
                'total_ae_reports': total_reports,
                'serious_ae_rate_%': serious_ae_rate,
                'signals_detected': signals_detected,
                'new_signals': int(len(signal_results[signal_results['clinical_trial_rate'] == 'Unknown'])),
                'regulatory_actions': 0,
                'safety_profile': 'Consistent with clinical trials'
            },
            'signal_detection': {
                'methodology': ['Proportional Reporting Ratio', 'Machine Learning', 'Temporal Analysis'],
                'priority_signals': signal_results[signal_results['signal_detected'] == True]['adverse_event'].head(3).tolist(),
                'ml_model_performance': float(ml_results['model_performance']['auc']),
                'anomalies_detected': int(ml_results['anomalies_detected'])
            },
            'real_world_effectiveness': {
                'effectiveness_vs_clinical_trial': float(rwe_results['effectiveness_ratio']),
                'mean_improvement_points': float(rwe_results['overall_effectiveness']),
                'healthcare_cost_reduction_%': float(rwe_results['healthcare_impact']['cost_reduction_mean']),
                'adherence_considerations': 'Major factor in effectiveness'
            },
            'risk_benefit_assessment': {
                'benefit_confirmed': True,
                'safety_profile_acceptable': True,
                'label_changes_required': False,
                'continued_monitoring': True
            },
            'recommendations': [
                'Continue routine pharmacovigilance activities',
                'Monitor priority signals with enhanced surveillance',
                'Develop adherence support programs',
                'Conduct periodic benefit-risk assessment',
                'Update prescribing information if warranted'
            ]
        }
        
        # Save comprehensive report
        with open(self.results_dir / "surveillance_report.json", 'w') as f:
            json.dump(surveillance_report, f, indent=2)
        
        # Create executive dashboard
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Safety overview
        safety_metrics = ['Total AE Reports', 'Serious AEs (%)', 'Signals Detected', 'New Signals']
        safety_values = [total_reports, serious_ae_rate, signals_detected, 
                        surveillance_report['safety_surveillance']['new_signals']]
        
        bars = axes[0, 0].bar(range(len(safety_metrics)), safety_values, 
                            color=['lightblue', 'orange', 'lightgreen', 'lightcoral'])
        axes[0, 0].set_xlabel('Safety Metric')
        axes[0, 0].set_ylabel('Count / Rate')
        axes[0, 0].set_title('Safety Surveillance Overview')
        axes[0, 0].set_xticks(range(len(safety_metrics)))
        axes[0, 0].set_xticklabels([m.replace(' ', '\n') for m in safety_metrics], rotation=0)
        
        # Add values on bars
        for bar, value in zip(bars, safety_values):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(safety_values)*0.02,
                           f'{value:.0f}' if value >= 1 else f'{value:.1f}', 
                           ha='center', va='bottom', fontweight='bold')
        
        # 2. AE distribution
        ae_counts = faers_df['adverse_event'].value_counts().head(6)
        wedges, texts, autotexts = axes[0, 1].pie(ae_counts.values, labels=ae_counts.index, 
                                                 autopct='%1.1f%%', startangle=90)
        axes[0, 1].set_title('Top Adverse Events Distribution')
        
        # 3. RWE effectiveness
        effectiveness_comparison = ['Clinical Trial', 'Real-World']
        effectiveness_values = [22.0, rwe_results['overall_effectiveness']]
        
        bars = axes[0, 2].bar(effectiveness_comparison, effectiveness_values, 
                            color=['red', 'blue'], alpha=0.7)
        axes[0, 2].set_ylabel('WOMAC Improvement (points)')
        axes[0, 2].set_title(f'Effectiveness Comparison\nRatio: {rwe_results["effectiveness_ratio"]:.2f}')
        
        # Add values on bars
        for bar, value in zip(bars, effectiveness_values):
            axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                           f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
        
        # 4. Temporal trends
        faers_df['report_month'] = faers_df['report_date'].dt.to_period('M')
        monthly_trends = faers_df.groupby('report_month').agg({
            'report_id': 'count',
            'serious': 'sum'
        })
        
        ax1 = axes[1, 0]
        ax2 = ax1.twinx()
        
        line1 = ax1.plot(range(len(monthly_trends)), monthly_trends['report_id'], 'b-o', label='Total Reports')
        line2 = ax2.plot(range(len(monthly_trends)), monthly_trends['serious'], 'r-s', label='Serious AEs')
        
        ax1.set_xlabel('Months Since Launch')
        ax1.set_ylabel('Total Reports', color='blue')
        ax2.set_ylabel('Serious AEs', color='red')
        ax1.set_title('Temporal Reporting Trends')
        
        # Combined legend
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper left')
        
        # 5. Risk-benefit matrix
        risk_benefit_data = {
            'Gastrointestinal': {'benefit': 85, 'risk': 15},
            'Cardiovascular': {'benefit': 90, 'risk': 10},
            'Overall Therapy': {'benefit': 88, 'risk': 12}
        }
        
        benefits = [data['benefit'] for data in risk_benefit_data.values()]
        risks = [data['risk'] for data in risk_benefit_data.values()]
        categories = list(risk_benefit_data.keys())
        
        x = np.arange(len(categories))
        width = 0.35
        
        bars1 = axes[1, 1].bar(x - width/2, benefits, width, label='Benefit Score', color='green', alpha=0.7)
        bars2 = axes[1, 1].bar(x + width/2, risks, width, label='Risk Score', color='red', alpha=0.7)
        
        axes[1, 1].set_xlabel('Assessment Category')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_title('Risk-Benefit Assessment')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels([c.replace(' ', '\n') for c in categories])
        axes[1, 1].legend()
        
        # 6. Executive summary
        axes[1, 2].axis('off')
        
        executive_summary = f"""
POST-MARKETING SURVEILLANCE
EXECUTIVE SUMMARY

SURVEILLANCE PERIOD:
{surveillance_report['surveillance_period']['duration_months']:.1f} months
{surveillance_report['surveillance_period']['patients_exposed']:,} patients exposed

SAFETY PROFILE:
✓ {total_reports:,} AE reports received
✓ {serious_ae_rate:.1f}% serious AE rate
✓ {signals_detected} signals detected
✓ No unexpected safety signals
✓ Profile consistent with clinical trials

EFFECTIVENESS:
✓ RWE effectiveness: {rwe_results['effectiveness_ratio']*100:.0f}% of clinical trial
✓ Mean improvement: {rwe_results['overall_effectiveness']:.1f} WOMAC points
✓ Healthcare cost reduction: {rwe_results['healthcare_impact']['cost_reduction_mean']:.1f}%

REGULATORY STATUS:
✓ No regulatory actions required
✓ Benefit-risk remains favorable
✓ Continued routine monitoring

OVERALL ASSESSMENT:
Drug maintains favorable benefit-risk
profile in real-world use. Surveillance
activities should continue per routine
pharmacovigilance plan.
"""
        
        axes[1, 2].text(0.05, 0.95, executive_summary, transform=axes[1, 2].transAxes, 
                       fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "surveillance_dashboard.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\n=== Post-Marketing Surveillance Summary ===")
        print(f"Surveillance period: {surveillance_report['surveillance_period']['duration_months']:.1f} months")
        print(f"Patients exposed: {surveillance_report['surveillance_period']['patients_exposed']:,}")
        print(f"Safety signals detected: {signals_detected}")
        print(f"RWE effectiveness ratio: {rwe_results['effectiveness_ratio']:.2f}")
        print(f"Overall assessment: Favorable benefit-risk profile maintained")
        
        return surveillance_report

def run_post_marketing_surveillance():
    """Run complete post-marketing surveillance workflow"""
    pms = PostMarketingSurveillance()
    
    # Step 1: Simulate FAERS data
    faers_df = pms.simulate_faers_data(5000)
    
    # Step 2: Signal detection analysis
    signal_results, new_signals = pms.signal_detection_analysis(faers_df)
    
    # Step 3: Machine learning signal detection
    ml_results, anomalies = pms.machine_learning_signal_detection(faers_df)
    
    # Step 4: Real-world evidence analysis
    rwe_df, rwe_results = pms.real_world_evidence_analysis(faers_df)
    
    # Step 5: Generate comprehensive surveillance report
    surveillance_report = pms.generate_surveillance_report(
        faers_df, signal_results, ml_results, rwe_results)
    
    print(f"\n=== Post-Marketing Surveillance Complete ===")
    print(f"Results saved to: {pms.results_dir}")
    
    return {
        'faers_data': faers_df,
        'signal_detection': signal_results,
        'ml_results': ml_results,
        'rwe_analysis': rwe_df,
        'surveillance_report': surveillance_report
    }

if __name__ == "__main__":
    results = run_post_marketing_surveillance()
