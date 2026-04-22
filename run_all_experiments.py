#!/usr/bin/env python3
"""
Batch script to run training and testing for all config files
"""

import sys
import subprocess
import json
from pathlib import Path
from setup_project import setup_project

def run_config(config_id):
    """Run training and testing for a specific config. Returns (success, test_loss)"""
    config_id_str = f"{config_id:02d}"
    config_path = Path(f'./experiments/00_configs/{config_id_str}_config.json')
    
    if not config_path.exists():
        print(f"❌ Config file not found: {config_path}")
        return False, None
    
    print(f"\n{'='*60}")
    print(f"Running Experiment {config_id_str}")
    print(f"{'='*60}")
    
    # Read config to display info
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    gnn_type = config["model"]["gnn"]["gnn_type"]
    jk = config["model"]["gnn"]["jk"]
    pooling = config["model"]["gnn"]["graph_pooling"]
    neurons = config["model"]["gnn"]["neurons_message"]
    
    print(f"Config: gnn_type={gnn_type}, jk={jk}, pooling={pooling}, neurons={neurons}")
    
    try:
        # Run training
        print(f"\n[{config_id_str}] Training model...")
        train_result = subprocess.run(
            [sys.executable, 'train_model.py', config_id_str],
            capture_output=False,
            timeout=3600  # 1 hour timeout per training
        )
        
        if train_result.returncode != 0:
            print(f"❌ Training failed for config {config_id_str}")
            return False, None
        
        print(f"✅ Training completed for config {config_id_str}")
        
        # Run testing
        print(f"\n[{config_id_str}] Testing model...")
        test_result = subprocess.run(
            [sys.executable, 'test_model.py', config_id_str],
            capture_output=False,
            timeout=3600  # 1 hour timeout per testing
        )
        
        if test_result.returncode != 0:
            print(f"❌ Testing failed for config {config_id_str}")
            return False, None
        
        print(f"✅ Testing completed for config {config_id_str}")
        
        # Read test loss from metrics file
        metrics_path = Path(f'./experiments/{config_id_str}/{config_id_str}_metrics.json')
        test_loss = None
        if metrics_path.exists():
            with open(metrics_path, 'r') as f:
                metrics_data = json.load(f)
            test_metrics = metrics_data.get('test_metrics', {})
            test_mse = test_metrics.get('mse', {})
            if isinstance(test_mse, dict):
                mse_values = list(test_mse.values())
                if mse_values:
                    test_loss = sum(mse_values) / len(mse_values)
            else:
                test_loss = test_mse
        
        return True, test_loss
        
    except subprocess.TimeoutExpired:
        print(f"❌ Timeout for config {config_id_str}")
        return False, None
    except Exception as e:
        print(f"❌ Error running config {config_id_str}: {e}")
        return False, None


if __name__ == "__main__":
    # Setup project first
    setup_project()
    
    print("Starting batch experiments for all 32 configs...")
    
    # Generate list of config IDs to run
    if len(sys.argv) > 1:
        # Run specific configs if provided
        config_ids = [int(sys.argv[i]) for i in range(1, len(sys.argv))]
    else:
        # Run all 32 configs
        config_ids = list(range(1, 33))
    
    results = {}
    successful = 0
    failed = 0
    best_test_loss = float('inf')
    best_config_id = None
    
    for config_id in config_ids:
        success, test_loss = run_config(config_id)
        config_id_str = f"{config_id:02d}"
        results[config_id_str] = "✅ Success" if success else "❌ Failed"
        
        if success:
            successful += 1
        else:
            failed += 1
    
    # Print summary
    print(f"\n{'='*60}")
    print("BATCH RUN SUMMARY")
    print(f"{'='*60}")
    print(f"Total configs: {len(config_ids)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    
    print(f"\nDetailed Results:")
    for config_id in sorted(results.keys()):
        print(f"  Config {config_id}: {results[config_id]}")
    
    sys.exit(0 if failed == 0 else 1)
