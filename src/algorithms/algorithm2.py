import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import networkx as nx
import os
from scipy.optimize import linear_sum_assignment, minimize_scalar

# Import GNN Architecture
from src.gnn.architecture import ResilienceGNN

# Import same helpers from Alg 1 for graph building
from src.algorithms.algorithm1 import (
    _build_transport_graph_and_mapping,
    function2_group_locations,
    function3_stochastic_1_median
)

# ==========================================
# Main Algorithm 2 Wrapper
# ==========================================

def solve_algorithm2(
    scenarios, 
    num_mes, 
    transport_failed_edges, 
    model_path,
    data_dir='../../data/raw',
    device='cpu'
):
    """
    Algorithm 2: Pre-location using GNN Inference.
    
    Replaces Stage 3 Optimization with GNN Predictions.
    
    Args:
        scenarios (list): List of scenario dicts.
        num_mes (int): Number of MES to place.
        transport_failed_edges (list): Damaged road edges.
        model_path (str): Path to the trained .pt model file.
        data_dir (str): Path to raw CSV data.
        
    Returns:
        list of dict: Optimal staging locations.
    """
    print(f"--- Running Algorithm 2 (GNN-Based) for {len(scenarios)} Scenarios ---")
    
    # 1. Load Pre-trained GNN Model
    model, static_graph_data = _load_model_and_graph(model_path, data_dir, device)
    
    # 2. Build Transportation Graph (Same as Alg 1)
    tn_graph, bus_to_tn_node = _build_transport_graph_and_mapping(data_dir, transport_failed_edges)
    
    # ----------------------------------------------------
    # Step 1: Predict Optimals for Each Scenario (Function 1 - GNN)
    # ----------------------------------------------------
    scenario_optimals = [] 
    
    model.eval()
    with torch.no_grad():
        for i, sc in enumerate(scenarios):
            # Convert scenario to PyTorch Geometric Data
            data = _scenario_to_gnn_input(sc, static_graph_data, device)
            
            # Predict
            optimal_buses = function1_gnn_predict(model, data, num_mes)
            scenario_optimals.append(optimal_buses)
            
            if i % 10 == 0:
                print(f"  Predicted Scenario {i}/{len(scenarios)}")
        
    # ----------------------------------------------------
    # Step 2: Grouping (Same as Alg 1)
    # ----------------------------------------------------
    print("Grouping GNN predictions...")
    clusters = function2_group_locations(scenario_optimals, tn_graph, bus_to_tn_node)
    
    # ----------------------------------------------------
    # Step 3: Stochastic 1-Median (Same as Alg 1)
    # ----------------------------------------------------
    final_locations = []
    probabilities = [sc['probability'] for sc in scenarios]
    
    print("Calculating optimal continuous staging locations...")
    for k, cluster_buses in enumerate(clusters):
        loc = function3_stochastic_1_median(
            cluster_buses, 
            probabilities, 
            tn_graph, 
            bus_to_tn_node
        )
        final_locations.append({
            'mes_id': k + 1,
            'optimal_location': loc
        })
        
    return final_locations


# ==========================================
# Helper: Load Model & Static Graph
# ==========================================

def _load_model_and_graph(model_path, data_dir, device):
    """
    Loads the GNN model and pre-loads static graph structure (topology)
    to save time during the loop.
    """
    # 1. Load Static CSVs
    buses_df = pd.read_csv(os.path.join(data_dir, 'buses.csv')).set_index('ID')
    lines_df = pd.read_csv(os.path.join(data_dir, 'lines.csv')).set_index('ID')
    
    # Clean Columns
    buses_df.columns = buses_df.columns.str.strip()
    lines_df.columns = lines_df.columns.str.strip()
    
    num_nodes = len(buses_df)
    num_edges = len(lines_df) * 2 # Undirected
    
    # 2. Init Model
    # Note: Ensure these dims match your training architecture!
    model = ResilienceGNN(
        num_node_features=4, # P, Q, VoLL, IsGen
        num_edge_features=4, # R, X, Cap, IsFailed
        hidden_dim=64, 
        heads=4
    ).to(device)
    
    # Load Weights
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("GNN Model loaded successfully.")
    else:
        raise FileNotFoundError(f"Model not found at {model_path}")

    # 3. Pre-build Edge Index & Static Edge Attributes
    # We build the topology once.
    edge_index = []
    edge_static_attr = [] # [R, X, Cap] only
    
    line_ids = lines_df.index.tolist()
    
    for l in line_ids:
        src = lines_df.loc[l, 'Sending_Bus'] - 1 # 0-indexed
        dst = lines_df.loc[l, 'Receiving_Bus'] - 1
        
        r = lines_df.loc[l, 'Resistance']
        x = lines_df.loc[l, 'Reactance']
        cap = lines_df.loc[l, 'Flow_Limit']
        
        # Undirected
        edge_index.append([src, dst])
        edge_static_attr.append([r, x, cap]) # We append 'Is_Failed' later
        
        edge_index.append([dst, src])
        edge_static_attr.append([r, x, cap])
        
    static_data = {
        'buses': buses_df.index.tolist(),
        'lines': line_ids,
        'edge_index': torch.tensor(edge_index, dtype=torch.long).t().contiguous().to(device),
        'edge_static_attr': torch.tensor(edge_static_attr, dtype=torch.float).to(device)
    }
    
    return model, static_data


# ==========================================
# Helper: Scenario -> GNN Input
# ==========================================

def _scenario_to_gnn_input(scenario, static_data, device):
    """
    Constructs the dynamic node features (Loads) and edge features (Faults).
    """
    buses = static_data['buses']
    
    # 1. Node Features: [P, Q, VoLL, IsGen]
    x_list = []
    for b in buses:
        p = scenario['load_p'].get(b, 0.0)
        q = scenario['load_q'].get(b, 0.0)
        v = scenario['voll'].get(b, 1000.0) / 1000.0 # Normalize VoLL
        is_gen = 1.0 if b == 1 else 0.0 # Assuming Bus 1 is slack
        
        x_list.append([p, q, v, is_gen])
        
    x = torch.tensor(x_list, dtype=torch.float).to(device)
    
    # 2. Edge Features: [R, X, Cap, Is_Failed]
    # We take static attr and append the dynamic 'Is_Failed' flag
    num_edges_double = static_data['edge_static_attr'].shape[0]
    
    # Create failure mask
    # We need to map Line ID -> Index in edge_index
    # Since we built edge_index linearly from lines_df, we know the order:
    # 0,1 are Line 1; 2,3 are Line 2, etc.
    
    is_failed = torch.zeros((num_edges_double, 1), device=device)
    
    # Map failed line IDs to tensor indices
    lines_list = static_data['lines']
    line_to_idx = {lid: i for i, lid in enumerate(lines_list)}
    
    for fail_id in scenario['failed_grid_lines']:
        if fail_id in line_to_idx:
            idx = line_to_idx[fail_id]
            # Set both directions to 1 (failed)
            is_failed[2*idx] = 1.0
            is_failed[2*idx + 1] = 1.0
            
    # Concatenate
    edge_attr = torch.cat([static_data['edge_static_attr'], is_failed], dim=1)
    
    # Pack into simple object
    class DataObj: pass
    data = DataObj()
    data.x = x
    data.edge_index = static_data['edge_index']
    data.edge_attr = edge_attr
    data.batch = torch.zeros(x.size(0), dtype=torch.long, device=device) # Single graph batch
    
    return data


# ==========================================
# Function 1: GNN Predict (Replaces Stage 3)
# ==========================================

def function1_gnn_predict(model, data, num_mes):
    """
    Uses the GNN 'mes_head' to select the top-k best buses.
    """
    # Forward Pass
    # Returns: mes_scores, shed_fractions, line_status
    mes_scores, _, _ = model(data.x, data.edge_index, data.edge_attr, data.batch)
    
    # mes_scores is shape [Num_Nodes] (logits)
    # We want the top 'num_mes' indices
    
    # Apply Softmax to interpret as probabilities (optional, but good for inspection)
    probs = F.softmax(mes_scores, dim=0)
    
    # Get Top K Indices
    # Note: These indices are 0-based from the tensor
    topk_vals, topk_indices = torch.topk(probs, k=num_mes)
    
    optimal_buses = []
    for idx in topk_indices:
        # Convert 0-based index back to Bus ID (1-based)
        # Assuming Bus List is [1, 2, ..., 33] in order
        bus_id = idx.item() + 1 
        optimal_buses.append(bus_id)
        
    return optimal_buses