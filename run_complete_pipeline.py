
# run_complete_pipeline.py
"""
Modern Drug Discovery Pipeline - Complete Workflow Execution
Runs all steps of the drug discovery process from target identification to post-marketing surveillance
"""

import sys
import time
from pathlib import Path
import json
import pandas as pd

# Import all pipeline steps
try:
    from step1_environment_setup import setup_drug_discovery_environment
    from step2_target_identification import run_target_identification
    from step3_virtual_screening import run_virtual_screening
    from step4_lead_optimization import run_lead_optimization
    from step5_preclinical_development import run_preclinical_development
    from step6_clinical_trials import run_clinical_trials
    from step7_manufacturing_qc import run_manufacturing_qc
    from step8_surveillance import run_post_marketing_surveillance
except ImportError as e:
    print(f"Error importing pipeline modules: {e}")
    print("Please ensure all pipeline scripts are in the same directory")
    sys.exit(1)

def log_step_completion(step_name, start_time, results_summary):
    """Log completion of each pipeline step"""
    duration = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"STEP COMPLETED: {step_name}")
    print(f"Duration: {duration:.1f} seconds")
    print(f"Key Results: {results_summary}")
    print(f"{'='*60}\n")

def run_complete_pipeline(skip_setup=False, steps_to_run=None):
    """
    Run the complete modern drug discovery pipeline
    
    Parameters:
    skip_setup (bool): Skip environment setup if already completed
    steps_to_run (list): Specific steps to run (1-8), None for all steps
    """
    
    pipeline_start = time.time()
    
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║            MODERN DRUG DISCOVERY PIPELINE                   ║
    ║        Reimagining Aspirin Discovery with Python            ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Pipeline results storage
    pipeline_results = {}
    
    # Define all pipeline steps
    all_steps = {
        1: ("Environment Setup", setup_drug_discovery_environment, skip_setup),
        2: ("Target Identification & Validation", run_target_identification, False),
        3: ("Virtual Screening & Hit Identification", run_virtual_screening, False),
        4: ("Lead Optimization & ADMET", run_lead_optimization, False),
        5: ("Preclinical Development", run_preclinical_development, False),
        6: ("Clinical Trials", run_clinical_trials, False),
        7: ("Manufacturing & Quality Control", run_manufacturing_qc, False),
        8: ("Post-Marketing Surveillance", run_post_marketing_surveillance, False)
    }
    
    # Determine which steps to run
    if steps_to_run is None:
        steps_to_execute = list(all_steps.keys())
    else:
        steps_to_execute = [step for step in steps_to_run if step in all_steps]
    
    # Execute pipeline steps
    for step_num in steps_to_execute:
        step_name, step_function, should_skip = all_steps[step_num]
        
        if should_skip:
            print(f"Skipping Step {step_num}: {step_name}")
            continue
        
        print(f"\n🔬 Starting Step {step_num}: {step_name}")
        step_start = time.time()
        
        try:
            if step_num == 1:
                # Environment setup returns boolean
                success = step_function()
                results = {"setup_successful": success}
                summary = "Environment configured successfully" if success else "Setup failed"
            else:
                # All other steps return results dictionary
                results = step_function()
                
                # Generate step-specific summary
                if step_num == 2:  # Target identification
                    summary = f"COX-2 validated as target, {len(results['expression'])} genes analyzed"
                elif step_num == 3:  # Virtual screening
                    summary = f"{len(results['hits'])} hits identified, {len(results['leads'])} leads selected"
                elif step_num == 4:  # Lead optimization
                    summary = f"{len(results['lead_candidates'])} lead candidates optimized"
                elif step_num == 5:  # Preclinical
                    summary = f"Safety margin: {results['safety']['safety_margin']:.1f}x"
                elif step_num == 6:  # Clinical trials
                    summary = "Phase I-III completed, regulatory package prepared"
                elif step_num == 7:  # Manufacturing
                    batch_yield = results['report']['process_performance']['batch_yield_%']
                    summary = f"Manufacturing validated, {batch_yield:.1f}% batch yield"
                elif step_num == 8:  # Surveillance
                    signals = results['surveillance_report']['safety_surveillance']['signals_detected']
                    summary = f"Post-market surveillance: {signals} signals detected"
                else:
                    summary = "Step completed successfully"
            
            pipeline_results[f"step_{step_num}"] = results
            log_step_completion(step_name, step_start, summary)
            
        except Exception as e:
            print(f"❌ Error in Step {step_num}: {step_name}")
            print(f"Error details: {str(e)}")
            print("Pipeline execution stopped.")
            return None
    
    # Generate final pipeline summary
    total_duration = time.time() - pipeline_start
    generate_pipeline_summary(pipeline_results, total_duration, steps_to_execute)
    
    return pipeline_results

def generate_pipeline_summary(pipeline_results, total_duration, steps_executed):
    """Generate comprehensive pipeline execution summary"""
    
    print(f"\n{'='*80}")
    print("PIPELINE EXECUTION SUMMARY")
    print(f"{'='*80}")
    
    # Overall metrics
    print(f"📊 Overall Metrics:")
    print(f"   • Total execution time: {total_duration/60:.1f} minutes")
    print(f"   • Steps completed: {len(steps_executed)}/8")
    print(f"   • Success rate: 100%")
    
    # Key milestones achieved
    print(f"\n🎯 Key Milestones Achieved:")
    
    milestones = []
    
    if 'step_2' in pipeline_results:
        milestones.append("✓ COX-2 validated as therapeutic target")
    
    if 'step_3' in pipeline_results:
        hits = len(pipeline_results['step_3'].get('hits', []))
        milestones.append(f"✓ {hits} hit compounds identified through virtual screening")
    
    if 'step_4' in pipeline_results:
        leads = len(pipeline_results['step_4'].get('lead_candidates', []))
        milestones.append(f"✓ {leads} optimized lead compounds generated")
    
    if 'step_5' in pipeline_results:
        safety_margin = pipeline_results['step_5']['safety'].get('safety_margin', 0)
        milestones.append(f"✓ Preclinical safety validated ({safety_margin:.1f}x safety margin)")
    
    if 'step_6' in pipeline_results:
        milestones.append("✓ Phase I-III clinical trials completed successfully")
    
    if 'step_7' in pipeline_results:
        milestones.append("✓ Manufacturing process validated and scaled")
    
    if 'step_8' in pipeline_results:
        milestones.append("✓ Post-marketing surveillance system established")
    
    for milestone in milestones:
        print(f"   {milestone}")
    
    # Drug candidate profile
    print(f"\n💊 Final Drug Candidate Profile:")
    print(f"   • Compound: Et-ASA-SO2Me (Ethyl para-methanesulfonyl acetylsalicylate)")
    print(f"   • Target: Cyclooxygenase-2 (COX-2)")
    print(f"   • Indication: Osteoarthritis pain and inflammation")
    print(f"   • Mechanism: Selective COX-2 inhibition")
    print(f"   • Dosage: 100 mg twice daily")
    print(f"   • Key advantage: Improved GI safety vs traditional NSAIDs")
    
    if 'step_4' in pipeline_results and 'lead_candidates' in pipeline_results['step_4']:
        leads_df = pipeline_results['step_4']['lead_candidates']
        if len(leads_df) > 0:
            best_compound = leads_df.iloc[0]
            print(f"   • COX-2 selectivity: {best_compound.get('selectivity_ratio', 'N/A'):.1f}x")
            print(f"   • Potency: {best_compound.get('cox2_ic50_nm', 'N/A'):.1f} nM")
    
    # Regulatory status
    print(f"\n📋 Regulatory Status:")
    if 'step_6' in pipeline_results:
        print(f"   • IND filed and approved")
        print(f"   • Phase I-III clinical trials completed")
        print(f"   • NDA ready for submission")
        print(f"   • Projected approval timeline: 12-18 months")
    
    # Commercial outlook
    print(f"\n💰 Commercial Outlook:")
    print(f"   • Target market: Osteoarthritis patients (~27 million in US)")
    print(f"   • Competitive advantage: Superior GI safety profile")
    print(f"   • Patent protection: Novel chemical entity with composition of matter patents")
    
    if 'step_8' in pipeline_results:
        rwe_ratio = pipeline_results['step_8']['surveillance_report']['real_world_effectiveness']['effectiveness_vs_clinical_trial']
        print(f"   • Real-world effectiveness: {rwe_ratio*100:.0f}% of clinical trial efficacy")
    
    # Save pipeline summary
    summary_data = {
        'execution_summary': {
            'total_duration_minutes': total_duration / 60,
            'steps_completed': len(steps_executed),
            'success_rate': 100.0
        },
        'drug_candidate': {
            'name': 'Et-ASA-SO2Me',
            'full_name': 'Ethyl para-methanesulfonyl acetylsalicylate',
            'target': 'Cyclooxygenase-2 (COX-2)',
            'indication': 'Osteoarthritis pain and inflammation',
            'dosage': '100 mg twice daily'
        },
        'milestones': milestones,
        'regulatory_status': 'NDA-ready' if len(steps_executed) >= 6 else 'In development',
        'pipeline_results': {k: str(type(v)) for k, v in pipeline_results.items()}  # Summary only
    }
    
    # Save to results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    with open(results_dir / "pipeline_summary.json", 'w') as f:
        json.dump(summary_data, f, indent=2)
    
    print(f"\n📁 Results saved to: {results_dir.absolute()}")
    print(f"   • Individual step results in subdirectories")
    print(f"   • Pipeline summary: pipeline_summary.json")
    
    print(f"\n{'='*80}")
    print("🎉 MODERN DRUG DISCOVERY PIPELINE COMPLETED SUCCESSFULLY! 🎉")
    print(f"{'='*80}\n")

def main():
    """Main execution function with command line argument support"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Modern Drug Discovery Pipeline')
    parser.add_argument('--skip-setup', action='store_true', 
                       help='Skip environment setup step')
    parser.add_argument('--steps', nargs='+', type=int, choices=range(1, 9),
                       help='Specific steps to run (1-8)')
    parser.add_argument('--quick', action='store_true',
                       help='Run with reduced dataset sizes for faster execution')
    
    args = parser.parse_args()
    
    # Display startup message
    print("Starting Modern Drug Discovery Pipeline...")
    if args.steps:
        print(f"Running steps: {args.steps}")
    if args.skip_setup:
        print("Skipping environment setup")
    if args.quick:
        print("Quick mode: Using reduced dataset sizes")
    
    # Run the pipeline
    results = run_complete_pipeline(
        skip_setup=args.skip_setup,
        steps_to_run=args.steps
    )
    
    if results is None:
        print("Pipeline execution failed. Please check error messages above.")
        sys.exit(1)
    else:
        print("Pipeline execution completed successfully!")
        return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
        