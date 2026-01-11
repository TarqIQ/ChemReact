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
