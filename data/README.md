# Drug Discovery Pipeline Data

This directory contains all datasets required for the modern drug discovery pipeline.

## Data Categories

### 🧬 Genomics Data
- GTEx expression data for target validation
- Sample inflammatory response data
- Gene expression matrices for COX pathway analysis

### 🏗️ Protein Structures
- PDB structures for COX-1 and COX-2
- Structure metadata and validation reports
- Key structures: 1CX2, 5IKT, 6Y3C, 3NTG, 1EQG

### 💊 Chemical Data
- ChEMBL bioactivity data for COX enzymes
- Known COX inhibitor structures
- Virtual screening compound libraries
- ADMET reference datasets

### 🏥 Clinical Data
- Clinical trial information from ClinicalTrials.gov
- FDA drug approval and labeling data
- Reference clinical endpoints

### 🔒 Pharmacovigilance Data
- Sample FAERS adverse event data
- Post-marketing surveillance datasets
- Safety signal detection references

## Usage

Each subdirectory contains:
- Raw downloaded data files
- Processed/cleaned datasets
- Metadata and documentation files
- Analysis-ready formats (CSV, JSON)

## Data Sources

- Protein Data Bank (PDB): https://www.rcsb.org/
- ChEMBL Database: https://www.ebi.ac.uk/chembl/
- GTEx Portal: https://gtexportal.org/
- ClinicalTrials.gov: https://clinicaltrials.gov/
- FDA FAERS: https://fis.fda.gov/

## Directory Structure

```
data/
├── genomics/               # Gene expression and pathway data
├── proteins/              # PDB structures and metadata
├── compounds/             # Chemical libraries and bioactivity
├── clinical/              # Trial data and regulatory info
├── surveillance/          # Safety and adverse event data
└── processed/             # Analysis-ready datasets
```

## File Inventory

Total files: 34
Last updated: 2025-09-16 14:08:03

See `data_manifest.json` for complete file listing.
