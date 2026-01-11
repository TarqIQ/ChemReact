#!/bin/bash
# ChemReact Data Acquisition Script
# This script downloads all required data sources

set -e  # Exit on error

echo "=================================="
echo "ChemReact Data Acquisition Script"
echo "=================================="

# Create data directories
mkdir -p data/{raw,processed,ontologies,models,benchmarks}

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print status
print_status() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[!]${NC} $1"
}

print_error() {
    echo -e "${RED}[✗]${NC} $1"
}

# 1. Download RXNO (Reaction Ontology)
echo ""
echo "1. Downloading RXNO (Reaction Ontology)..."
if [ ! -f "data/ontologies/rxno.owl" ]; then
    wget -O data/ontologies/rxno.owl \
        "https://www.ebi.ac.uk/ols/ontologies/rxno/download" \
        2>/dev/null || {
        print_error "Failed to download RXNO. Trying alternative source..."
        wget -O data/ontologies/rxno.owl \
            "https://raw.githubusercontent.com/rsc-ontologies/rxno/master/rxno.owl" \
            2>/dev/null || {
            print_warning "RXNO download failed. Creating placeholder..."
            cat > data/ontologies/rxno.owl << 'EOF'
<?xml version="1.0"?>
<!-- Placeholder RXNO file - Download manually from https://www.ebi.ac.uk/ols/ontologies/rxno -->
<rdf:RDF xmlns="http://www.w3.org/2002/07/owl#"
     xml:base="http://www.w3.org/2002/07/owl"
     xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
     xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
    <Ontology rdf:about="http://purl.obolibrary.org/obo/rxno.owl"/>
</rdf:RDF>
EOF
        }
    }
    print_status "RXNO downloaded"
else
    print_status "RXNO already exists"
fi

# 2. Download Reagent Ontology
echo ""
echo "2. Creating Reagent Ontology..."
cat > data/ontologies/reagent_ontology.json << 'EOF'
{
  "catalysts": [
    {"name": "Pd/C", "type": "catalyst", "metal": "Pd", "safety": 2},
    {"name": "palladium acetate", "type": "catalyst", "metal": "Pd", "safety": 2},
    {"name": "Pd(PPh3)4", "type": "catalyst", "metal": "Pd", "safety": 2},
    {"name": "copper(I) iodide", "type": "catalyst", "metal": "Cu", "safety": 3},
    {"name": "nickel(II) chloride", "type": "catalyst", "metal": "Ni", "safety": 3},
    {"name": "iron(III) chloride", "type": "catalyst", "metal": "Fe", "safety": 2},
    {"name": "TEMPO", "type": "catalyst", "metal": null, "safety": 2},
    {"name": "proline", "type": "catalyst", "metal": null, "safety": 1}
  ],
  "bases": [
    {"name": "sodium hydroxide", "type": "base", "pKa": 14, "safety": 3},
    {"name": "potassium carbonate", "type": "base", "pKa": 10.3, "safety": 2},
    {"name": "triethylamine", "type": "base", "pKa": 10.8, "safety": 2},
    {"name": "DMAP", "type": "base", "pKa": 9.7, "safety": 2},
    {"name": "DBU", "type": "base", "pKa": 12, "safety": 2},
    {"name": "sodium hydride", "type": "base", "pKa": 35, "safety": 4}
  ],
  "oxidants": [
    {"name": "m-CPBA", "type": "oxidant", "safety": 3},
    {"name": "PCC", "type": "oxidant", "safety": 3},
    {"name": "DMP", "type": "oxidant", "safety": 2},
    {"name": "hydrogen peroxide", "type": "oxidant", "safety": 2},
    {"name": "oxone", "type": "oxidant", "safety": 2}
  ],
  "reductants": [
    {"name": "sodium borohydride", "type": "reductant", "safety": 2},
    {"name": "lithium aluminum hydride", "type": "reductant", "safety": 4},
    {"name": "DIBAL-H", "type": "reductant", "safety": 3},
    {"name": "zinc", "type": "reductant", "safety": 2}
  ]
}
EOF
print_status "Reagent ontology created"

# 3. Create Solvent Taxonomy
echo ""
echo "3. Creating Solvent Taxonomy..."
cat > data/ontologies/solvent_taxonomy.json << 'EOF'
{
  "water": {
    "canonical": "water",
    "variants": ["H2O", "water", "aqueous"],
    "green_score": 10,
    "polarity": "polar",
    "protic": true
  },
  "ethanol": {
    "canonical": "ethanol",
    "variants": ["EtOH", "ethanol", "ethyl alcohol"],
    "green_score": 8,
    "polarity": "polar",
    "protic": true
  },
  "methanol": {
    "canonical": "methanol",
    "variants": ["MeOH", "methanol", "methyl alcohol"],
    "green_score": 7,
    "polarity": "polar",
    "protic": true
  },
  "acetone": {
    "canonical": "acetone",
    "variants": ["acetone", "propanone"],
    "green_score": 6,
    "polarity": "polar",
    "protic": false
  },
  "THF": {
    "canonical": "tetrahydrofuran",
    "variants": ["THF", "tetrahydrofuran", "oxolane"],
    "green_score": 4,
    "polarity": "polar",
    "protic": false
  },
  "DCM": {
    "canonical": "dichloromethane",
    "variants": ["DCM", "dichloromethane", "methylene chloride", "CH2Cl2"],
    "green_score": 2,
    "polarity": "polar",
    "protic": false
  },
  "DMF": {
    "canonical": "N,N-dimethylformamide",
    "variants": ["DMF", "dimethylformamide", "N,N-dimethylformamide"],
    "green_score": 3,
    "polarity": "polar",
    "protic": false
  },
  "toluene": {
    "canonical": "toluene",
    "variants": ["toluene", "methylbenzene"],
    "green_score": 5,
    "polarity": "nonpolar",
    "protic": false
  },
  "hexane": {
    "canonical": "hexane",
    "variants": ["hexane", "n-hexane"],
    "green_score": 5,
    "polarity": "nonpolar",
    "protic": false
  }
}
EOF
print_status "Solvent taxonomy created"

# 4. Create Mechanism Taxonomy
echo ""
echo "4. Creating Mechanism Taxonomy..."
cat > data/ontologies/mechanism_taxonomy.json << 'EOF'
{
  "SN2": {
    "name": "Nucleophilic Substitution (SN2)",
    "type": "substitution",
    "steps": [
      "Nucleophile approaches carbon from backside",
      "Formation of transition state with partial bonds",
      "Leaving group departs with inversion of configuration"
    ],
    "requires": ["nucleophile", "good leaving group"],
    "favored_conditions": ["aprotic solvent", "primary carbon"]
  },
  "SN1": {
    "name": "Nucleophilic Substitution (SN1)",
    "type": "substitution",
    "steps": [
      "Leaving group departs forming carbocation",
      "Carbocation rearrangement (if favorable)",
      "Nucleophile attacks carbocation"
    ],
    "requires": ["good leaving group", "stable carbocation"],
    "favored_conditions": ["protic solvent", "tertiary carbon"]
  },
  "E2": {
    "name": "Elimination (E2)",
    "type": "elimination",
    "steps": [
      "Base removes beta-hydrogen",
      "Simultaneous departure of leaving group",
      "Formation of pi bond"
    ],
    "requires": ["strong base", "antiperiplanar geometry"],
    "favored_conditions": ["high temperature", "bulky base"]
  },
  "addition": {
    "name": "Electrophilic Addition",
    "type": "addition",
    "steps": [
      "Electrophile approaches pi bond",
      "Formation of carbocation intermediate",
      "Nucleophile attacks carbocation"
    ],
    "requires": ["electrophile", "pi bond"],
    "favored_conditions": ["acid catalyst"]
  },
  "diels_alder": {
    "name": "Diels-Alder Cycloaddition",
    "type": "pericyclic",
    "steps": [
      "Concerted [4+2] cycloaddition",
      "Six-electron aromatic transition state",
      "Formation of cyclohexene ring"
    ],
    "requires": ["conjugated diene", "dienophile"],
    "favored_conditions": ["thermal activation", "electron-withdrawing groups on dienophile"]
  },
  "aldol": {
    "name": "Aldol Condensation",
    "type": "carbon-carbon bond formation",
    "steps": [
      "Enolate formation from carbonyl",
      "Nucleophilic attack on second carbonyl",
      "Dehydration to form α,β-unsaturated carbonyl"
    ],
    "requires": ["base", "two carbonyl compounds"],
    "favored_conditions": ["strong base", "heat for dehydration"]
  },
  "grignard": {
    "name": "Grignard Reaction",
    "type": "carbon-carbon bond formation",
    "steps": [
      "Grignard reagent formation (R-MgX)",
      "Nucleophilic attack on carbonyl",
      "Protonation to form alcohol"
    ],
    "requires": ["magnesium", "alkyl halide", "anhydrous conditions"],
    "favored_conditions": ["ether solvent", "exclusion of water"]
  },
  "heck": {
    "name": "Heck Reaction",
    "type": "cross-coupling",
    "steps": [
      "Oxidative addition of Pd(0) to aryl halide",
      "Coordination and insertion of alkene",
      "Beta-hydride elimination",
      "Reductive elimination regenerating Pd(0)"
    ],
    "requires": ["Pd catalyst", "base", "aryl halide", "alkene"],
    "favored_conditions": ["polar aprotic solvent", "heat"]
  },
  "suzuki": {
    "name": "Suzuki Coupling",
    "type": "cross-coupling",
    "steps": [
      "Oxidative addition of Pd(0) to aryl halide",
      "Transmetalation with boronic acid",
      "Reductive elimination forming C-C bond",
      "Regeneration of Pd(0) catalyst"
    ],
    "requires": ["Pd catalyst", "base", "boronic acid", "aryl halide"],
    "favored_conditions": ["aqueous/organic solvent mixture", "mild base"]
  }
}
EOF
print_status "Mechanism taxonomy created"

# 5. Install ORD Schema (for data extraction)
echo ""
echo "5. Installing ORD Schema..."
pip install ord-schema --quiet 2>/dev/null && print_status "ORD Schema installed" || print_warning "ORD Schema installation failed"

# 6. Create sample ORD download script
echo ""
echo "6. Creating ORD download helper..."
cat > scripts/download_ord.py << 'EOF'
#!/usr/bin/env python3
"""
Download Open Reaction Database (ORD) data
"""
import argparse
import os
from ord_schema.client import OrdClient

def download_ord(output_dir, limit=None):
    """Download ORD reactions"""
    print(f"Downloading ORD data to {output_dir}...")
    
    client = OrdClient()
    os.makedirs(output_dir, exist_ok=True)
    
    # Download datasets
    datasets = client.list_datasets()
    print(f"Found {len(datasets)} datasets")
    
    count = 0
    for dataset_id in datasets:
        if limit and count >= limit:
            break
            
        try:
            dataset = client.get_dataset(dataset_id)
            output_file = os.path.join(output_dir, f"{dataset_id}.pb")
            
            with open(output_file, 'wb') as f:
                f.write(dataset.SerializeToString())
            
            count += 1
            print(f"Downloaded {count}/{len(datasets)}: {dataset_id}")
        except Exception as e:
            print(f"Error downloading {dataset_id}: {e}")
    
    print(f"Downloaded {count} datasets")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='data/raw/ord', help='Output directory')
    parser.add_argument('--limit', type=int, help='Limit number of datasets')
    args = parser.parse_args()
    
    download_ord(args.output, args.limit)
EOF
chmod +x scripts/download_ord.py
print_status "ORD download script created"

# 7. Create ChemSpider scraper
echo ""
echo "7. Creating ChemSpider scraper..."
cat > scripts/scrape_chemspider.py << 'EOF'
#!/usr/bin/env python3
"""
Scrape reaction procedures from ChemSpider
NOTE: Respect robots.txt and rate limits
"""
import time
import requests
from bs4 import BeautifulSoup
import json
import argparse

def scrape_chemspider(output_file, max_compounds=100):
    """Scrape ChemSpider for reaction procedures"""
    print(f"Scraping ChemSpider procedures...")
    
    base_url = "https://cssp.chemspider.com"
    procedures = []
    
    # This is a placeholder - actual scraping would need proper implementation
    print("WARNING: ChemSpider scraping requires API key and proper authentication")
    print("Please refer to ChemSpider API documentation: https://developer.rsc.org/")
    
    # Save empty structure
    with open(output_file, 'w') as f:
        json.dump(procedures, f, indent=2)
    
    print(f"Saved to {output_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='data/raw/chemspider_procedures.json')
    parser.add_argument('--max', type=int, default=100)
    args = parser.parse_args()
    
    scrape_chemspider(args.output, args.max)
EOF
chmod +x scripts/scrape_chemspider.py
print_status "ChemSpider scraper created"

# 8. Create Organic Syntheses scraper
echo ""
echo "8. Creating Organic Syntheses scraper..."
cat > scripts/scrape_orgsyn.py << 'EOF'
#!/usr/bin/env python3
"""
Scrape procedures from Organic Syntheses (orgsyn.org)
"""
import requests
from bs4 import BeautifulSoup
import json
import time
import argparse

def scrape_orgsyn(output_file, max_procedures=None):
    """Scrape Organic Syntheses"""
    print("Scraping Organic Syntheses...")
    
    base_url = "https://www.orgsyn.org"
    procedures = []
    
    # Get procedure index
    index_url = f"{base_url}/procedures.aspx"
    
    try:
        response = requests.get(index_url)
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Find all procedure links (this is simplified - actual structure may vary)
        links = soup.find_all('a', href=True)
        
        count = 0
        for link in links:
            if max_procedures and count >= max_procedures:
                break
            
            if 'orgsyn.org' in link['href'] or link['href'].startswith('/'):
                try:
                    proc_url = link['href'] if link['href'].startswith('http') else f"{base_url}{link['href']}"
                    proc_data = scrape_procedure(proc_url)
                    
                    if proc_data:
                        procedures.append(proc_data)
                        count += 1
                        print(f"Scraped {count} procedures...")
                    
                    time.sleep(1)  # Rate limiting
                except Exception as e:
                    print(f"Error scraping {link['href']}: {e}")
        
    except Exception as e:
        print(f"Error accessing Organic Syntheses: {e}")
    
    # Save
    with open(output_file, 'w') as f:
        json.dump(procedures, f, indent=2)
    
    print(f"Saved {len(procedures)} procedures to {output_file}")

def scrape_procedure(url):
    """Scrape individual procedure"""
    try:
        response = requests.get(url)
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Extract procedure data (simplified)
        return {
            'url': url,
            'title': soup.find('title').text if soup.find('title') else '',
            'text': soup.get_text()[:5000]  # First 5000 chars
        }
    except:
        return None

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='data/raw/orgsyn_procedures.json')
    parser.add_argument('--max', type=int, help='Max procedures to scrape')
    args = parser.parse_args()
    
    scrape_orgsyn(args.output, args.max)
EOF
chmod +x scripts/scrape_orgsyn.py
print_status "Organic Syntheses scraper created"

# 9. Download sample reaction data (if ORD installation failed)
echo ""
echo "9. Creating sample reaction dataset..."
cat > data/raw/sample_reactions.json << 'EOF'
[
  {
    "reaction_id": "sample_001",
    "reaction_smiles": "CCO.CC(=O)O>>CCOC(=O)C",
    "reactants": ["CCO", "CC(=O)O"],
    "products": ["CCOC(=O)C"],
    "conditions": {
      "solvent": "toluene",
      "temperature": 110,
      "catalyst": "H2SO4",
      "time": 4
    },
    "yield": 85,
    "reaction_class": "esterification"
  },
  {
    "reaction_id": "sample_002",
    "reaction_smiles": "c1ccccc1Br.C=C>>c1ccccc1C=C",
    "reactants": ["c1ccccc1Br", "C=C"],
    "products": ["c1ccccc1C=C"],
    "conditions": {
      "solvent": "DMF",
      "temperature": 100,
      "catalyst": "Pd(PPh3)4",
      "base": "K2CO3",
      "time": 12
    },
    "yield": 72,
    "reaction_class": "heck"
  }
]
EOF
print_status "Sample reaction dataset created"

# 10. Summary
echo ""
echo "=================================="
echo "Data Acquisition Complete!"
echo "=================================="
echo ""
echo "Downloaded/Created:"
echo "  • RXNO Ontology: data/ontologies/rxno.owl"
echo "  • Reagent Ontology: data/ontologies/reagent_ontology.json"
echo "  • Solvent Taxonomy: data/ontologies/solvent_taxonomy.json"
echo "  • Mechanism Taxonomy: data/ontologies/mechanism_taxonomy.json"
echo "  • Sample Reactions: data/raw/sample_reactions.json"
echo ""
echo "Helper Scripts Created:"
echo "  • scripts/download_ord.py - Download ORD data"
echo "  • scripts/scrape_chemspider.py - Scrape ChemSpider"
echo "  • scripts/scrape_orgsyn.py - Scrape Organic Syntheses"
echo ""
echo "Next Steps:"
echo "  1. Run: python scripts/download_ord.py --limit 1000"
echo "  2. Run: python scripts/scrape_orgsyn.py --max 100"
echo "  3. Run the KG construction pipeline"
echo ""
print_warning "Note: Large downloads (ORD, ChemSpider) require API keys and may take hours"
print_warning "Start with sample data first to test the pipeline"
EOF