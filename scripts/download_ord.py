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
