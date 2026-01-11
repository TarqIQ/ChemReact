# pipeline/05_condition_annotation.py

import json
from typing import Dict, List
import re

class ConditionAnnotator:
    """Annotate and normalize reaction conditions"""
    
    def __init__(self):
        # Load reagent ontology
        self.reagent_ontology = {}
        try:
            with open('data/reagent_ontology.json') as f:
                self.reagent_ontology = json.load(f)
        except FileNotFoundError:
            print("Warning: reagent_ontology.json not found, using empty ontology")
        
        # Load solvent taxonomy
        self.solvent_taxonomy = {}
        try:
            with open('data/solvent_taxonomy.json') as f:
                self.solvent_taxonomy = json.load(f)
        except FileNotFoundError:
            print("Warning: solvent_taxonomy.json not found, using empty taxonomy")
    
    def parse_conditions(self, condition_text):
        """Parse free-text conditions into structured format"""
        if not isinstance(condition_text, str):
            return {
                'solvent': None,
                'temperature': None,
                'pressure': None,
                'time': None,
                'catalyst': None,
                'base': None,
                'acid': None,
                'additives': []
            }

        conditions = {
            'solvent': None,
            'temperature': None,
            'pressure': None,
            'time': None,
            'catalyst': None,
            'base': None,
            'acid': None,
            'additives': []
        }
        
        # Extract solvent
        conditions['solvent'] = self._extract_solvent(condition_text)
        
        # Extract temperature
        conditions['temperature'] = self._extract_temperature(condition_text)
        
        # Extract time
        conditions['time'] = self._extract_time(condition_text)
        
        # Extract catalyst
        conditions['catalyst'] = self._extract_catalyst(condition_text)
        
        # Extract other components
        conditions['base'] = self._extract_base(condition_text)
        conditions['acid'] = self._extract_acid(condition_text)
        
        return conditions
    
    def _extract_solvent(self, text):
        """Extract solvent from text"""
        # Use regex and ontology matching
        for solvent in self.solvent_taxonomy:
            if re.search(rf'\b{re.escape(solvent)}\b', text, re.IGNORECASE):
                return solvent
        return None
    
    def _extract_temperature(self, text):
        """Extract temperature (in Celsius)"""
        # Regex for temperature patterns
        patterns = [
            r'(\d+)\s*°C',
            r'(\d+)\s*degrees',
            r'room\s+temperature',
            r'rt',
            r'reflux'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                if pattern in ['room\\s+temperature', 'rt']:
                    return 25.0
                elif pattern == 'reflux':
                    return None  # Depends on solvent
                else:
                    return float(match.group(1))
        
        return None
    
    def _extract_time(self, text):
        """Extract reaction time (in hours)"""
        # Regex for time patterns
        patterns = [
            r'(\d+\.?\d*)\s*h(?:our)?s?',
            r'(\d+\.?\d*)\s*min(?:ute)?s?',
            r'overnight'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                if pattern == 'overnight':
                    return 16.0
                elif 'min' in pattern:
                    return float(match.group(1)) / 60.0
                else:
                    return float(match.group(1))
        
        return None
    
    def _extract_catalyst(self, text):
        """Extract catalyst"""
        # Use reagent ontology
        for reagent in self.reagent_ontology.get('catalysts', []):
            name = reagent.get('name')
            if not name:
                continue
            if re.search(rf'\b{re.escape(name)}\b', text, re.IGNORECASE):
                return name
        return None
    
    def _extract_base(self, text):
        """Extract base"""
        for reagent in self.reagent_ontology.get('bases', []):
            name = reagent.get('name')
            if not name:
                continue
            if re.search(rf'\b{re.escape(name)}\b', text, re.IGNORECASE):
                return name
        return None
    
    def _extract_acid(self, text):
        """Extract acid"""
        for reagent in self.reagent_ontology.get('acids', []):
            name = reagent.get('name')
            if not name:
                continue
            if re.search(rf'\b{re.escape(name)}\b', text, re.IGNORECASE):
                return name
        return None
    
    def normalize_conditions(self, conditions):
        """Normalize conditions to standard format"""
        normalized = conditions.copy()
        
        # Normalize solvent to canonical name
        if conditions['solvent']:
            normalized['solvent'] = self._normalize_solvent(conditions['solvent'])
        
        # Ensure temperature is in Celsius
        if conditions['temperature']:
            normalized['temperature'] = float(conditions['temperature'])
        
        # Ensure time is in hours
        if conditions['time']:
            normalized['time'] = float(conditions['time'])
        
        return normalized
    
    def _normalize_solvent(self, solvent):
        """Normalize solvent name"""
        # Map to canonical name in taxonomy
        for canonical, variants in self.solvent_taxonomy.items():
            if solvent.lower() in [v.lower() for v in variants]:
                return canonical
        return solvent