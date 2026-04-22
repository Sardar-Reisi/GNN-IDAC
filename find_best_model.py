#!/usr/bin/env python3

from numpy import mean
import json
from pathlib import Path
from typing import Dict, Tuple, Optional


def get_mse(config_id: int) -> Optional[float]:
    """
    Extract MSE from metrics.json file for a given config ID.
    Returns the average MSE if it's a dict, otherwise returns the single value.
    Returns None if file doesn't exist or can't be read.
    """
    config_id_str = f"{config_id:02d}"
    metrics_path = Path(f'./experiments/{config_id_str}/{config_id_str}_metrics.json')
    
    if not metrics_path.exists():
        return None
    
    try:
        with open(metrics_path, 'r') as f:
            metrics_data = json.load(f)
            mse = 0
            for key in ['train', 'val', 'test']:
                mse += metrics_data[f'{key}_metrics'].get('mse', 0)
        
            mean_mse = mse / len(['train', 'val', 'test'])
            return mean_mse

    except Exception as e:
        print(f"Error reading metrics for config {config_id_str}: {e}")
        return None


def find_best_model(num_configs: int) -> Tuple[Optional[int], Optional[float], Dict]:
    """
    Find the best model based on lowest test MSE across all configs.
    
    Args:
        num_configs: Number of config files to check
    
    Returns:
        Tuple of (best_config_id, best_mse, all_results_dict)
    """
    results = {}
    best_mse = float('inf')
    best_config_id = None
    
    print(f"Scanning {num_configs} config experiments...\n")
    print(f"{'Config ID':<12} {'Mean Test MSE':<20} {'Status'}")
    print("-" * 50)
    
    for config_id in range(1, num_configs + 1):
        config_id_str = f"{config_id:02d}"
        mean_mse = get_mse(config_id)
        
        if mean_mse is not None:
            results[config_id_str] = mean_mse
            status = "✅"
            
            if mean_mse < best_mse:
                best_mse = mean_mse
                best_config_id = config_id
            
            print(f"Config {config_id_str:<6} {mean_mse:<20.6f} {status}")
        else:
            status = "❌ (metrics not found)"
            print(f"Config {config_id_str:<6} {'N/A':<20} {status}")
    
    print("-" * 50)
    print(f"\n{'='*50}")
    print("BEST MODEL FOUND")
    print(f"{'='*50}")
    
    if best_config_id is not None:
        print(f"Config ID: {best_config_id:02d}")
        print(f"Mean MSE: {best_mse:.6f}")
        print(f"\nModel saved at: ./experiments/{best_config_id:02d}/{best_config_id:02d}_gnn_model.pth")
    else:
        print("No valid metrics found!")
    
    return best_config_id, best_mse, results


if __name__ == "__main__":
    best_id, best_mse, all_results = find_best_model(num_configs=31)
    
    # Optionally save results to a file
    summary = {
        "best_config_id": best_id,
        "best_mean_test_mse": best_mse,
        "all_results": all_results
    }
    
    with open('./best_model_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to ./best_model_summary.json")
