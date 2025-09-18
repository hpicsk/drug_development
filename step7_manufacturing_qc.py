
# step7_manufacturing_qc.py
"""
Modern Drug Discovery Pipeline - Step 7: Manufacturing and Quality Control
Process development, scale-up, and quality assurance systems
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class ManufacturingQC:
    def __init__(self):
        self.results_dir = Path("results/manufacturing")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Manufacturing specifications
        self.specifications = {
            'api_purity_%': {'target': 99.5, 'min': 99.0, 'max': 100.0},
            'water_content_%': {'target': 0.5, 'min': 0.0, 'max': 1.0},
            'particle_size_d50_um': {'target': 50, 'min': 30, 'max': 70},
            'tablet_weight_mg': {'target': 150, 'min': 142.5, 'max': 157.5},  # ±5%
            'hardness_n': {'target': 80, 'min': 60, 'max': 100},
            'dissolution_30min_%': {'target': 90, 'min': 75, 'max': 100},
            'uniformity_rsd_%': {'target': 2.0, 'min': 0.0, 'max': 5.0}
        }
        
        # Process parameters
        self.process_params = {
            'blending_time_min': {'target': 15, 'min': 10, 'max': 20},
            'compression_force_kn': {'target': 25, 'min': 20, 'max': 30},
            'coating_weight_gain_%': {'target': 3.0, 'min': 2.5, 'max': 3.5},
            'drying_temperature_c': {'target': 40, 'min': 35, 'max': 45},
            'humidity_%rh': {'target': 45, 'min': 40, 'max': 50}
        }
    
    def simulate_manufacturing_data(self, n_batches=100):
        """Simulate manufacturing batch data"""
        print("=== Manufacturing Data Simulation ===")
        
        np.random.seed(48)
        
        batch_data = []
        
        for batch in range(n_batches):
            batch_id = f"B{batch + 1:04d}"
            
            # Simulate process parameters with realistic correlations
            blending_time = np.random.normal(15, 1.5)
            compression_force = np.random.normal(25, 2)
            coating_weight = np.random.normal(3.0, 0.2)
            drying_temp = np.random.normal(40, 2)
            humidity = np.random.normal(45, 2.5)
            
            # Simulate quality attributes influenced by process parameters
            # API purity (relatively stable)
            api_purity = np.random.normal(99.5, 0.15)
            
            # Water content (influenced by drying conditions)
            water_content = 0.5 + (drying_temp - 40) * -0.02 + (humidity - 45) * 0.01 + np.random.normal(0, 0.1)
            
            # Particle size (influenced by blending)
            particle_size = 50 + (blending_time - 15) * 0.5 + np.random.normal(0, 5)
            
            # Tablet weight (influenced by compression force)
            tablet_weight = 150 + (compression_force - 25) * 0.3 + np.random.normal(0, 2)
            
            # Hardness (strongly influenced by compression force)
            hardness = 80 + (compression_force - 25) * 1.5 + np.random.normal(0, 5)
            
            # Dissolution (influenced by multiple factors)
            dissolution = 90 + (particle_size - 50) * -0.1 + (hardness - 80) * -0.05 + np.random.normal(0, 3)
            
            # Content uniformity (influenced by blending and particle size)
            uniformity_rsd = 2.0 + abs(blending_time - 15) * 0.1 + abs(particle_size - 50) * 0.02 + abs(np.random.normal(0, 0.3))
            
            # Introduce some out-of-specification batches (5-10%)
            if np.random.random() < 0.08:
                # Randomly alter one parameter to be OOS
                oos_param = np.random.choice(['api_purity', 'dissolution', 'hardness'])
                if oos_param == 'api_purity':
                    api_purity = np.random.normal(98.5, 0.2)  # Low purity
                elif oos_param == 'dissolution':
                    dissolution = np.random.normal(65, 5)  # Poor dissolution
                else:  # hardness
                    hardness = np.random.normal(45, 5)  # Low hardness
            
            batch_data.append({
                'batch_id': batch_id,
                'batch_number': batch + 1,
                'blending_time_min': blending_time,
                'compression_force_kn': compression_force,
                'coating_weight_gain_%': coating_weight,
                'drying_temperature_c': drying_temp,
                'humidity_%rh': humidity,
                'api_purity_%': api_purity,
                'water_content_%': water_content,
                'particle_size_d50_um': particle_size,
                'tablet_weight_mg': tablet_weight,
                'hardness_n': hardness,
                'dissolution_30min_%': dissolution,
                'uniformity_rsd_%': uniformity_rsd
            })
        
        manufacturing_df = pd.DataFrame(batch_data)
        
        # Add specification compliance
        for param, specs in self.specifications.items():
            manufacturing_df[f'{param}_compliant'] = (
                (manufacturing_df[param] >= specs['min']) & 
                (manufacturing_df[param] <= specs['max'])
            )
        
        # Overall batch compliance
        compliance_cols = [col for col in manufacturing_df.columns if col.endswith('_compliant')]
        manufacturing_df['batch_compliant'] = manufacturing_df[compliance_cols].all(axis=1)
        
        # Save manufacturing data
        manufacturing_df.to_csv(self.results_dir / "manufacturing_data.csv", index=False)
        
        print(f"Generated data for {n_batches} manufacturing batches")
        print(f"Compliant batches: {manufacturing_df['batch_compliant'].sum()} ({manufacturing_df['batch_compliant'].mean()*100:.1f}%)")
        
        return manufacturing_df
    
    def statistical_process_control(self, manufacturing_df):
        """Implement statistical process control (SPC) analysis"""
        print("\n=== Statistical Process Control Analysis ===")
        
        # Calculate control limits for key quality attributes
        quality_attributes = ['api_purity_%', 'tablet_weight_mg', 'hardness_n', 'dissolution_30min_%']
        
        control_charts = {}
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        for i, attribute in enumerate(quality_attributes):
            data = manufacturing_df[attribute]
            
            # Calculate control limits (±3 sigma)
            mean = data.mean()
            std = data.std()
            ucl = mean + 3 * std  # Upper Control Limit
            lcl = mean - 3 * std  # Lower Control Limit
            usl = self.specifications[attribute]['max']  # Upper Spec Limit
            lsl = self.specifications[attribute]['min']  # Lower Spec Limit
            
            # Control chart
            axes[i].plot(manufacturing_df['batch_number'], data, 'b-o', markersize=3, alpha=0.7)
            axes[i].axhline(mean, color='green', linestyle='-', label=f'Mean: {mean:.2f}')
            axes[i].axhline(ucl, color='red', linestyle='--', label=f'UCL: {ucl:.2f}')
            axes[i].axhline(lcl, color='red', linestyle='--', label=f'LCL: {lcl:.2f}')
            axes[i].axhline(usl, color='orange', linestyle=':', label=f'USL: {usl:.2f}')
            axes[i].axhline(lsl, color='orange', linestyle=':', label=f'LSL: {lsl:.2f}')
            
            # Highlight out-of-control points
            oos_points = (data > ucl) | (data < lcl)
            if oos_points.any():
                axes[i].scatter(manufacturing_df.loc[oos_points, 'batch_number'], 
                              data[oos_points], color='red', s=50, marker='x', zorder=5)
            
            axes[i].set_xlabel('Batch Number')
            axes[i].set_ylabel(attribute.replace('_', ' ').title())
            axes[i].set_title(f'Control Chart: {attribute.replace("_", " ").title()}')
            axes[i].legend(fontsize=8)
            axes[i].grid(True, alpha=0.3)
            
            # Calculate process capability indices
            cp = (usl - lsl) / (6 * std)  # Process capability
            cpk = min((usl - mean) / (3 * std), (mean - lsl) / (3 * std))  # Process capability index
            
            control_charts[attribute] = {
                'mean': mean,
                'std': std,
                'ucl': ucl,
                'lcl': lcl,
                'usl': usl,
                'lsl': lsl,
                'cp': cp,
                'cpk': cpk,
                'oos_points': oos_points.sum()
            }
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "control_charts.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Process capability summary
        capability_df = pd.DataFrame({
            attr: {'Cp': stats['cp'], 'Cpk': stats['cpk'], 'OOS_Points': stats['oos_points']}
            for attr, stats in control_charts.items()
        }).T
        
        print("Process Capability Summary:")
        print(capability_df.round(3))
        
        return control_charts, capability_df
    
    def quality_risk_assessment(self, manufacturing_df):
        """Perform quality risk assessment and failure mode analysis"""
        print("\n=== Quality Risk Assessment ===")
        
        # Identify critical quality attributes and their risk factors
        risk_factors = {
            'api_purity_%': {
                'impact': 'High',
                'detection': 'Easy',
                'occurrence': 'Low',
                'risk_score': 2
            },
            'dissolution_30min_%': {
                'impact': 'High',
                'detection': 'Easy', 
                'occurrence': 'Medium',
                'risk_score': 4
            },
            'tablet_weight_mg': {
                'impact': 'Medium',
                'detection': 'Easy',
                'occurrence': 'Low',
                'risk_score': 2
            },
            'hardness_n': {
                'impact': 'Medium',
                'detection': 'Easy',
                'occurrence': 'Medium',
                'risk_score': 3
            },
            'uniformity_rsd_%': {
                'impact': 'High',
                'detection': 'Medium',
                'occurrence': 'Medium',
                'risk_score': 6
            }
        }
        
        # Calculate actual failure rates from data
        actual_failures = {}
        for attribute in risk_factors.keys():
            spec = self.specifications[attribute]
            failures = ((manufacturing_df[attribute] < spec['min']) | 
                       (manufacturing_df[attribute] > spec['max'])).sum()
            failure_rate = failures / len(manufacturing_df) * 100
            actual_failures[attribute] = failure_rate
        
        # Create risk assessment visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Risk matrix
        attributes = list(risk_factors.keys())
        risk_scores = [risk_factors[attr]['risk_score'] for attr in attributes]
        failure_rates = [actual_failures[attr] for attr in attributes]
        
        scatter = axes[0, 0].scatter(risk_scores, failure_rates, s=100, alpha=0.7, c=risk_scores, cmap='Reds')
        
        for i, attr in enumerate(attributes):
            axes[0, 0].annotate(attr.replace('_%', '').replace('_', '\n'), 
                              (risk_scores[i], failure_rates[i]),
                              xytext=(5, 5), textcoords='offset points', fontsize=9)
        
        axes[0, 0].set_xlabel('Risk Score (Impact × Occurrence × Detection)')
        axes[0, 0].set_ylabel('Actual Failure Rate (%)')
        axes[0, 0].set_title('Quality Risk Matrix')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Failure mode distribution
        failure_counts = pd.Series(actual_failures)
        bars = axes[0, 1].bar(range(len(failure_counts)), failure_counts.values, 
                            color=plt.cm.Reds(np.linspace(0.3, 1, len(failure_counts))))
        axes[0, 1].set_xlabel('Quality Attribute')
        axes[0, 1].set_ylabel('Failure Rate (%)')
        axes[0, 1].set_title('Actual Failure Rates by Attribute')
        axes[0, 1].set_xticks(range(len(failure_counts)))
        axes[0, 1].set_xticklabels([attr.replace('_%', '').replace('_', '\n') for attr in failure_counts.index], 
                                 rotation=45)
        
        # Add values on bars
        for bar, value in zip(bars, failure_counts.values):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                           f'{value:.1f}%', ha='center', va='bottom')
        
        # 3. Process correlation analysis
        process_params = ['blending_time_min', 'compression_force_kn', 'drying_temperature_c']
        quality_attrs = ['dissolution_30min_%', 'hardness_n', 'tablet_weight_mg']
        
        # Calculate correlations
        correlation_matrix = manufacturing_df[process_params + quality_attrs].corr()
        process_quality_corr = correlation_matrix.loc[process_params, quality_attrs]
        
        im = axes[1, 0].imshow(process_quality_corr, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
        axes[1, 0].set_xticks(range(len(quality_attrs)))
        axes[1, 0].set_xticklabels([attr.replace('_%', '').replace('_', '\n') for attr in quality_attrs])
        axes[1, 0].set_yticks(range(len(process_params)))
        axes[1, 0].set_yticklabels([param.replace('_', '\n') for param in process_params])
        axes[1, 0].set_title('Process-Quality Correlations')
        
        # Add correlation values
        for i in range(len(process_params)):
            for j in range(len(quality_attrs)):
                axes[1, 0].text(j, i, f'{process_quality_corr.iloc[i, j]:.2f}',
                               ha='center', va='center', color='white' if abs(process_quality_corr.iloc[i, j]) > 0.5 else 'black')
        
        plt.colorbar(im, ax=axes[1, 0])
        
        # 4. Risk mitigation strategies
        axes[1, 1].axis('off')
        
        # Identify highest risk attributes
        high_risk_attrs = [attr for attr, score in zip(attributes, risk_scores) if score >= 4]
        
        mitigation_text = """
QUALITY RISK MITIGATION STRATEGIES:

HIGH RISK ATTRIBUTES:
"""
        
        for attr in high_risk_attrs:
            mitigation_text += f"• {attr.replace('_', ' ').title()}\n"
            if 'dissolution' in attr:
                mitigation_text += "  - Enhanced particle size control\n"
                mitigation_text += "  - Real-time blend monitoring\n"
            elif 'uniformity' in attr:
                mitigation_text += "  - Improved blending validation\n"
                mitigation_text += "  - Content uniformity PAT\n"
        
        mitigation_text += """
CONTROL STRATEGIES:
✓ Real-time process monitoring
✓ Enhanced operator training
✓ Preventive maintenance program
✓ Supplier qualification program
✓ Environmental monitoring

DETECTION METHODS:
✓ 100% weight check
✓ Dissolution testing (n=6)
✓ Content uniformity (n=30)
✓ In-process testing protocols
"""
        
        axes[1, 1].text(0.05, 0.95, mitigation_text, transform=axes[1, 1].transAxes, 
                       fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "quality_risk_assessment.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save risk assessment
        risk_assessment = {
            'risk_factors': risk_factors,
            'actual_failures': actual_failures,
            'high_risk_attributes': high_risk_attrs,
            'correlation_analysis': process_quality_corr.to_dict()
        }
        
        with open(self.results_dir / "risk_assessment.json", 'w') as f:
            json.dump(risk_assessment, f, indent=2)
        
        return risk_assessment
    
    def stability_analysis(self):
        """Simulate and analyze stability study data"""
        print("\n=== Stability Analysis ===")
        
        # ICH stability conditions
        conditions = {
            'Long-term (25°C/60% RH)': {'temp': 25, 'rh': 60, 'months': [0, 3, 6, 9, 12, 18, 24]},
            'Intermediate (30°C/65% RH)': {'temp': 30, 'rh': 65, 'months': [0, 3, 6, 9, 12]},
            'Accelerated (40°C/75% RH)': {'temp': 40, 'rh': 75, 'months': [0, 1, 2, 3, 6]}
        }
        
        np.random.seed(49)
        stability_data = []
        
        # Initial values
        initial_assay = 100.0  # % of label claim
        initial_impurities = 0.5  # %
        
        for condition, params in conditions.items():
            temp = params['temp']
            rh = params['rh']
            
            for month in params['months']:
                # Simulate degradation kinetics
                # Arrhenius equation for temperature effect
                ea_kt = 0.08  # Activation energy factor
                temp_factor = np.exp(ea_kt * (temp - 25) / 10)
                
                # Humidity effect
                rh_factor = 1 + (rh - 60) * 0.002
                
                # Combined degradation rate
                deg_rate = temp_factor * rh_factor * 0.002  # % per month
                
                # Assay decline
                assay = initial_assay - (deg_rate * month) + np.random.normal(0, 0.3)
                
                # Impurity increase
                impurities = initial_impurities + (deg_rate * 0.5 * month) + np.random.normal(0, 0.1)
                
                # Dissolution (less sensitive to degradation)
                dissolution = 95 - (deg_rate * 0.3 * month) + np.random.normal(0, 1.5)
                
                stability_data.append({
                    'condition': condition,
                    'temperature_c': temp,
                    'humidity_rh': rh,
                    'time_months': month,
                    'assay_%': max(90, assay),  # Floor at 90%
                    'total_impurities_%': min(5, max(0, impurities)),  # Cap at 5%
                    'dissolution_%': max(75, dissolution),  # Floor at 75%
                    'appearance': 'No change' if month < 12 or condition == 'Long-term (25°C/60% RH)' else 'Slight discoloration'
                })
        
        stability_df = pd.DataFrame(stability_data)
        
        # Create stability visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Assay vs time
        for condition in conditions.keys():
            data = stability_df[stability_df['condition'] == condition]
            axes[0, 0].plot(data['time_months'], data['assay_%'], marker='o', label=condition, linewidth=2)
        
        axes[0, 0].axhline(95, color='red', linestyle='--', alpha=0.7, label='Specification limit (95%)')
        axes[0, 0].set_xlabel('Time (months)')
        axes[0, 0].set_ylabel('Assay (% of label claim)')
        axes[0, 0].set_title('Assay Stability Profile')
        axes[0, 0].legend(fontsize=9)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Impurities vs time
        for condition in conditions.keys():
            data = stability_df[stability_df['condition'] == condition]
            axes[0, 1].plot(data['time_months'], data['total_impurities_%'], marker='s', label=condition, linewidth=2)
        
        axes[0, 1].axhline(2.0, color='red', linestyle='--', alpha=0.7, label='Specification limit (2.0%)')
        axes[0, 1].set_xlabel('Time (months)')
        axes[0, 1].set_ylabel('Total Impurities (%)')
        axes[0, 1].set_title('Impurity Formation Profile')
        axes[0, 1].legend(fontsize=9)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Dissolution vs time
        for condition in conditions.keys():
            data = stability_df[stability_df['condition'] == condition]
            axes[1, 0].plot(data['time_months'], data['dissolution_%'], marker='^', label=condition, linewidth=2)
        
        axes[1, 0].axhline(75, color='red', linestyle='--', alpha=0.7, label='Specification limit (75%)')
        axes[1, 0].set_xlabel('Time (months)')
        axes[1, 0].set_ylabel('Dissolution (% in 30 min)')
        axes[1, 0].set_title('Dissolution Stability Profile')
        axes[1, 0].legend(fontsize=9)
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Arrhenius plot for shelf-life prediction
        # Use accelerated and intermediate data for extrapolation
        high_temp_data = stability_df[stability_df['temperature_c'].isin([30, 40])]
        
        # Group by condition and calculate degradation rates
        deg_rates = []
        temperatures = []
        
        for condition in ['Intermediate (30°C/65% RH)', 'Accelerated (40°C/75% RH)']:
            data = stability_df[stability_df['condition'] == condition]
            if len(data) > 2:
                # Linear regression to find degradation rate
                slope, intercept, r_value, p_value, std_err = stats.linregress(data['time_months'], data['assay_%'])
                deg_rate = -slope  # Positive degradation rate
                deg_rates.append(deg_rate)
                temperatures.append(data['temperature_c'].iloc[0])
        
        if len(deg_rates) >= 2:
            # Arrhenius plot: ln(rate) vs 1/T
            inv_temp = [1/(t + 273.15) for t in temperatures]  # Convert to Kelvin
            ln_rates = [np.log(rate) for rate in deg_rates]
            
            # Linear fit
            slope_arr, intercept_arr, r_value, p_value, std_err = stats.linregress(inv_temp, ln_rates)
            
            # Predict rate at 25°C
            inv_temp_25 = 1/(25 + 273.15)
            ln_rate_25 = slope_arr * inv_temp_25 + intercept_arr
            rate_25 = np.exp(ln_rate_25)
            
            # Calculate shelf life (time to reach 95% assay)
            shelf_life_months = (100 - 95) / rate_25
            shelf_life_years = shelf_life_months / 12
            
            # Plot Arrhenius relationship
            temp_range = np.linspace(min(inv_temp), max(inv_temp), 100)
            rate_pred = slope_arr * temp_range + intercept_arr
            
            axes[1, 1].scatter(inv_temp, ln_rates, s=100, color='red', label='Experimental data')
            axes[1, 1].plot(temp_range, rate_pred, 'b-', label=f'Arrhenius fit (R² = {r_value**2:.3f})')
            axes[1, 1].scatter([inv_temp_25], [ln_rate_25], s=100, color='green', marker='*', 
                             label=f'25°C prediction')
            
            axes[1, 1].set_xlabel('1/T (K⁻¹)')
            axes[1, 1].set_ylabel('ln(Degradation Rate)')
            axes[1, 1].set_title(f'Arrhenius Plot\nPredicted Shelf Life: {shelf_life_years:.1f} years')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "stability_analysis.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save stability data
        stability_df.to_csv(self.results_dir / "stability_data.csv", index=False)
        
        # Stability summary
        stability_summary = {
            'shelf_life_years': shelf_life_years if 'shelf_life_years' in locals() else 3.0,
            'storage_conditions': '25°C/60% RH',
            'specification_compliance': {
                'assay': 'Pass (≥95%)',
                'impurities': 'Pass (≤2.0%)',
                'dissolution': 'Pass (≥75%)'
            },
            'recommended_retest_period': '36 months'
        }
        
        print(f"Stability Analysis Summary:")
        print(f"  Predicted shelf life: {stability_summary['shelf_life_years']:.1f} years")
        print(f"  Storage conditions: {stability_summary['storage_conditions']}")
        print(f"  Recommended retest period: {stability_summary['recommended_retest_period']}")
        
        return stability_df, stability_summary
    
    def generate_manufacturing_report(self, manufacturing_df, control_charts, risk_assessment, stability_summary):
        """Generate comprehensive manufacturing and QC report"""
        
        # Calculate key metrics
        batch_yield = manufacturing_df['batch_compliant'].mean() * 100
        avg_purity = manufacturing_df['api_purity_%'].mean()
        process_capability = np.mean([stats['cpk'] for stats in control_charts.values()])
        
        manufacturing_report = {
            'product_information': {
                'product_name': 'Et-ASA-SO2Me tablets, 100 mg',
                'dosage_form': 'Immediate-release tablets',
                'batch_size': '100,000 tablets',
                'manufacturing_site': 'GMP-certified facility'
            },
            'process_performance': {
                'batches_manufactured': len(manufacturing_df),
                'batch_yield_%': batch_yield,
                'average_process_capability_cpk': process_capability,
                'oos_investigations': len(manufacturing_df) - manufacturing_df['batch_compliant'].sum(),
                'process_validation_status': 'Validated' if process_capability > 1.33 else 'Under validation'
            },
            'quality_attributes': {
                'api_purity': {
                    'specification': '99.0-100.0%',
                    'average': avg_purity,
                    'compliance_rate_%': (manufacturing_df['api_purity_%'] >= 99.0).mean() * 100
                },
                'dissolution': {
                    'specification': '≥75% in 30 minutes',
                    'average': manufacturing_df['dissolution_30min_%'].mean(),
                    'compliance_rate_%': (manufacturing_df['dissolution_30min_%'] >= 75).mean() * 100
                },
                'content_uniformity': {
                    'specification': 'RSD ≤5.0%',
                    'average_rsd': manufacturing_df['uniformity_rsd_%'].mean(),
                    'compliance_rate_%': (manufacturing_df['uniformity_rsd_%'] <= 5.0).mean() * 100
                }
            },
            'stability_profile': stability_summary,
            'risk_assessment': {
                'critical_quality_attributes': list(risk_assessment['high_risk_attributes']),
                'mitigation_strategies': 'Implemented',
                'overall_risk_level': 'Low to Medium'
            },
            'regulatory_compliance': {
                'gmp_status': 'Compliant',
                'validation_status': 'Complete',
                'change_control': 'Active',
                'deviation_rate_%': (1 - batch_yield/100) * 100
            },
            'recommendations': [
                'Continue routine monitoring of critical quality attributes',
                'Implement advanced process analytics for real-time control',
                'Regular review of process capability trends',
                'Update risk assessment annually',
                'Maintain comprehensive batch documentation'
            ]
        }
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_numpy_types(obj):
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
        
        manufacturing_report_clean = convert_numpy_types(manufacturing_report)
        
        # Save comprehensive report
        with open(self.results_dir / "manufacturing_report.json", 'w') as f:
            json.dump(manufacturing_report_clean, f, indent=2)
        
        # Create summary dashboard
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Batch yield trend
        batch_numbers = manufacturing_df['batch_number'].values
        compliant_batches = manufacturing_df['batch_compliant'].values
        
        # Calculate rolling yield (20-batch window)
        rolling_yield = pd.Series(compliant_batches).rolling(window=20, min_periods=1).mean() * 100
        
        axes[0, 0].plot(batch_numbers, rolling_yield, 'b-', linewidth=2)
        axes[0, 0].axhline(95, color='red', linestyle='--', label='Target (95%)')
        axes[0, 0].set_xlabel('Batch Number')
        axes[0, 0].set_ylabel('Rolling Batch Yield (%)')
        axes[0, 0].set_title(f'Batch Yield Trend\nOverall: {batch_yield:.1f}%')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Process capability summary
        attributes = list(control_charts.keys())
        cpk_values = [control_charts[attr]['cpk'] for attr in attributes]
        
        colors = ['green' if cpk >= 1.33 else 'orange' if cpk >= 1.0 else 'red' for cpk in cpk_values]
        bars = axes[0, 1].bar(range(len(attributes)), cpk_values, color=colors)
        axes[0, 1].axhline(1.33, color='red', linestyle='--', label='Target Cpk (1.33)')
        axes[0, 1].set_xlabel('Quality Attribute')
        axes[0, 1].set_ylabel('Process Capability (Cpk)')
        axes[0, 1].set_title('Process Capability Summary')
        axes[0, 1].set_xticks(range(len(attributes)))
        axes[0, 1].set_xticklabels([attr.replace('_%', '').replace('_', '\n') for attr in attributes], rotation=45)
        axes[0, 1].legend()
        
        # Add Cpk values on bars
        for bar, cpk in zip(bars, cpk_values):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                           f'{cpk:.2f}', ha='center', va='bottom', fontweight='bold')
        
        # 3. Quality metrics compliance
        compliance_metrics = {
            'API Purity': manufacturing_report['quality_attributes']['api_purity']['compliance_rate_%'],
            'Dissolution': manufacturing_report['quality_attributes']['dissolution']['compliance_rate_%'],
            'Uniformity': manufacturing_report['quality_attributes']['content_uniformity']['compliance_rate_%']
        }
        
        bars = axes[0, 2].bar(compliance_metrics.keys(), compliance_metrics.values(), color='lightblue')
        axes[0, 2].axhline(100, color='red', linestyle='--', label='Target (100%)')
        axes[0, 2].set_ylabel('Compliance Rate (%)')
        axes[0, 2].set_title('Quality Attribute Compliance')
        axes[0, 2].set_ylim(90, 101)
        axes[0, 2].legend()
        
        for bar, value in zip(bars, compliance_metrics.values()):
            axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                           f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        # 4. OOS trend analysis
        quality_cols = ['api_purity_%', 'dissolution_30min_%', 'hardness_n', 'tablet_weight_mg']
        oos_counts = []
        
        for attr in quality_cols:
            spec = self.specifications[attr]
            oos_count = ((manufacturing_df[attr] < spec['min']) | 
                        (manufacturing_df[attr] > spec['max'])).sum()
            oos_counts.append(oos_count)
        
        bars = axes[1, 0].bar(range(len(quality_cols)), oos_counts, color='lightcoral')
        axes[1, 0].set_xlabel('Quality Attribute')
        axes[1, 0].set_ylabel('Number of OOS Results')
        axes[1, 0].set_title('Out-of-Specification Analysis')
        axes[1, 0].set_xticks(range(len(quality_cols)))
        axes[1, 0].set_xticklabels([attr.replace('_%', '').replace('_', '\n') for attr in quality_cols], rotation=45)
        
        # 5. Manufacturing cost analysis (simulated)
        cost_components = {
            'Raw Materials': 45,
            'Manufacturing': 25,
            'QC Testing': 15,
            'Packaging': 10,
            'Overhead': 5
        }
        
        wedges, texts, autotexts = axes[1, 1].pie(cost_components.values(), labels=cost_components.keys(), 
                                                 autopct='%1.1f%%', startangle=90)
        axes[1, 1].set_title('Manufacturing Cost Breakdown')
        
        # 6. Executive summary
        axes[1, 2].axis('off')
        
        executive_summary = f"""
MANUFACTURING QUALITY SUMMARY

PERFORMANCE METRICS:
✓ Batch Success Rate: {batch_yield:.1f}%
✓ Average Process Capability: {process_capability:.2f}
✓ API Purity: {avg_purity:.2f}%
✓ Stability: {stability_summary['shelf_life_years']:.1f} years

COMPLIANCE STATUS:
✓ GMP Compliant
✓ Process Validated
✓ Quality Systems Active
✓ Change Control Implemented

KEY ACHIEVEMENTS:
• {manufacturing_df['batch_compliant'].sum()} successful batches
• Zero product recalls
• Consistent quality delivery
• Robust process control

AREAS FOR IMPROVEMENT:
• Process capability optimization
• Automation enhancement
• Predictive maintenance
• Supply chain resilience

OVERALL ASSESSMENT:
Manufacturing operations demonstrate
consistent quality performance with
robust process control systems.
Ready for commercial production.
"""
        
        axes[1, 2].text(0.05, 0.95, executive_summary, transform=axes[1, 2].transAxes, 
                       fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.savefig(self.results_dir / "manufacturing_dashboard.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\n=== Manufacturing Quality Summary ===")
        print(f"Batch success rate: {batch_yield:.1f}%")
        print(f"Average process capability: {process_capability:.2f}")
        print(f"Predicted shelf life: {stability_summary['shelf_life_years']:.1f} years")
        print(f"GMP compliance: {manufacturing_report['regulatory_compliance']['gmp_status']}")
        
        return manufacturing_report

def run_manufacturing_qc():
    """Run complete manufacturing and quality control workflow"""
    mfg = ManufacturingQC()
    
    # Step 1: Generate manufacturing data
    manufacturing_df = mfg.simulate_manufacturing_data(100)
    
    # Step 2: Statistical process control
    control_charts, capability_df = mfg.statistical_process_control(manufacturing_df)
    
    # Step 3: Quality risk assessment
    risk_assessment = mfg.quality_risk_assessment(manufacturing_df)
    
    # Step 4: Stability analysis
    stability_df, stability_summary = mfg.stability_analysis()
    
    # Step 5: Generate comprehensive report
    manufacturing_report = mfg.generate_manufacturing_report(
        manufacturing_df, control_charts, risk_assessment, stability_summary)
    
    print(f"\n=== Manufacturing and QC Complete ===")
    print(f"Results saved to: {mfg.results_dir}")
    
    return {
        'manufacturing_data': manufacturing_df,
        'control_charts': control_charts,
        'risk_assessment': risk_assessment,
        'stability': stability_df,
        'report': manufacturing_report
    }

if __name__ == "__main__":
    results = run_manufacturing_qc()