import sys
import os
import random
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Add project root to path to import algorithms
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.algorithms.stage3 import solve_stage3_reconfiguration

def generate_gnn_dataset(
    num_samples,
    num_failed_lines,
    num_mes,
    buses_file,
    lines_file,
    mes_file,
    output_dir='../../data/processed'
):
    """
    Generates a dataset for GNN training by solving Stage 3 under random fault scenarios for ieee33 system.
    
    Args:
        num_samples (int): Number of scenarios to generate.
        num_failed_lines (int): Number of lines to fail per scenario.
        num_mes (int): Number of MES units available.
        data_dir (str): Path to raw grid data (buses.csv, lines.csv).
        output_dir (str): Path to save the processed .pt dataset.
    """
    
    print(f"Generating {num_samples} samples with {num_failed_lines} faults and {num_mes} MES units...")
    
    # # 1. Load Static Grid Data
    # if not os.path.exists(data_dir):
    #     # Fallback absolute path if relative fails
    #     data_dir = os.path.join(os.path.dirname(__file__), '../../data/raw')

    buses_df = pd.read_csv(buses_file).set_index('ID')
    lines_df = pd.read_csv(lines_file).set_index('ID')
    mes_df = pd.read_csv(mes_file).set_index('ID') 
    
    buses = buses_df.index.tolist()
    lines = lines_df.index.tolist()
    
    # Base Load (IEEE 33 Standard) - Static for now, could be randomized
    base_p = {
        1: 0.0, 2: 0.1, 3: 0.09, 4: 0.12, 5: 0.06, 6: 0.06, 7: 0.2, 8: 0.2, 
        9: 0.06, 10: 0.06, 11: 0.045, 12: 0.06, 13: 0.06, 14: 0.12, 15: 0.06, 
        16: 0.06, 17: 0.06, 18: 0.09, 19: 0.09, 20: 0.09, 21: 0.09, 22: 0.09, 
        23: 0.09, 24: 0.42, 25: 0.42, 26: 0.06, 27: 0.06, 28: 0.06, 29: 0.12, 
        30: 0.2, 31: 0.15, 32: 0.21, 33: 0.06
    }
    base_q = {k: v * 0.6 for k, v in base_p.items()} # Approx 0.6 PF for simplicity
    
    dataset_list = []
    
    # 2. Loop to Generate Samples
    for i in tqdm(range(num_samples)):
        
        # --- A. Create Random Scenario ---
        
        # 1. Random Load Variation (+/- 20%)
        load_p = {b: val * np.random.uniform(0.8, 1.2) for b, val in base_p.items()}
        load_q = {b: val * np.random.uniform(0.8, 1.2) for b, val in base_q.items()}
        
        # 2. Random VoLL (Criticality)
        # Assign high VoLL ($50k) to 3 random critical buses, low ($1k) to others
        critical_buses = np.random.choice(buses, size=3, replace=False)
        voll = {b: 50000.0 if b in critical_buses else 1000.0 for b in buses}
        
        # 3. Random Faults
        # Only fail lines 1-32 (feeders), not tie-lines 33-37 (backups) usually
        feeder_lines = [l for l in lines if l <= 32]
        failed_lines = list(np.random.choice(feeder_lines, size=num_failed_lines, replace=False))
        
        # 4. Generator Info (Substation)
        gen_info = {1: {'P_max': 10.0, 'Q_max': 10.0}} # MW
        
        # 5. MES Availability
        mes_avail = mes_df.sample(n=num_mes).index.tolist()

        # --- B. Solve Optimization (Label Generation) ---
        
        results = solve_stage3_reconfiguration(
            generator_info=gen_info,
            load_p_dict=load_p,
            load_q_dict=load_q,
            voll_dict=voll,
            mes_avail=mes_avail,
            failed_lines=failed_lines,
            buses_file=buses_file,
            lines_file=lines_file,
            mes_file=mes_file
        )
        
        if results['status'] != 'Optimal':
            continue # Skip infeasible scenarios
            
        # --- C. Format Data for GNN (PyTorch Geometric Style) ---
        
        # Node Features (X): [Active Load, Reactive Load, VoLL, Is_Gen]
        # Shape: [Num_Buses, 4]
        x_features = []
        for b in buses:
            x_features.append([
                load_p[b],
                load_q[b],
                voll[b] / 1000.0, # Normalize VoLL
                1.0 if b == 1 else 0.0 # Generator Flag
            ])
        x = torch.tensor(x_features, dtype=torch.float)
        
        # Edge Index & Edge Attributes
        # We include ALL lines (even failed ones) in the graph structure.
        # Edge Attr: [Resistance, Reactance, Capacity, Is_Failed]
        edge_index = []
        edge_attr = []
        
        for l in lines:
            src = lines_df.loc[l, 'Sending_Bus'] - 1 # 0-indexed for PyTorch
            dst = lines_df.loc[l, 'Receiving_Bus'] - 1
            
            r = lines_df.loc[l, 'Resistance']
            x_react = lines_df.loc[l, 'Reactance']
            cap = lines_df.loc[l, 'Flow_Limit']
            is_failed = 1.0 if l in failed_lines else 0.0
            
            # Add undirected edge (u -> v and v -> u)
            edge_index.append([src, dst])
            edge_attr.append([r, x_react, cap, is_failed])
            
            edge_index.append([dst, src])
            edge_attr.append([r, x_react, cap, is_failed])
            
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)
        
        # --- D. Targets (Y) ---
        
        # 1. MES Location (Node Classification)
        # 1 if MES is placed at bus, 0 otherwise
        mes_loc_target = torch.zeros(len(buses), dtype=torch.float)
        for k, data in results['mes_dispatch'].items():
            bus_idx = data['bus'] - 1
            mes_loc_target[bus_idx] = 1.0
            
        # 2. Load Shedding (Node Regression)
        # Fraction of load served (0.0 to 1.0)
        load_shed_target = torch.zeros(len(buses), dtype=torch.float)
        for b, served in results['load_served_fraction'].items():
            load_shed_target[b-1] = served
            
        # 3. Line Status (Edge Classification)
        # 1 if Closed, 0 if Open
        # We map this to the *edges* in PyTorch geometric order.
        # Note: Since we added edges twice (undirected), we repeat the label.
        line_status_target = []
        for l in lines:
            status = results['line_status'][l]
            line_status_target.append(status) # u->v
            line_status_target.append(status) # v->u
        line_status_target = torch.tensor(line_status_target, dtype=torch.float)
        
        # Pack into Data Object
        # We use a simple dict for now, can be converted to PyG Data later
        data_sample = {
            'x': x,
            'edge_index': edge_index,
            'edge_attr': edge_attr,
            'y_mes': mes_loc_target,
            'y_shed': load_shed_target,
            'y_line': line_status_target
        }
        
        dataset_list.append(data_sample)

    # 3. Save Dataset
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    save_path = os.path.join(output_dir, f'gnn_dataset_{num_samples}samples.pt')
    torch.save(dataset_list, save_path)
    print(f"Dataset saved to {save_path}")
    print(f"Total valid samples: {len(dataset_list)}")

if __name__ == "__main__":
    # Example Usage
    generate_gnn_dataset(
        num_samples=10, 
        num_failed_lines=2, 
        num_mes=1
    )