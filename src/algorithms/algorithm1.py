import pandas as pd
import numpy as np
import networkx as nx
import os
from scipy.optimize import linear_sum_assignment, minimize_scalar
from src.algorithms.stage3 import solve_stage3_reconfiguration

# ==========================================
# Main Algorithm 1 Wrapper
# ==========================================

def solve_algorithm1(
    scenarios, 
    num_mes, 
    transport_failed_edges, 
    data_dir='../../data/raw'
):
    """
    Algorithm 1: MES Pre-location Before Outages.
    
    Args:
        scenarios (list of dict): Each dict contains:
            - 'id': int
            - 'probability': float (pi_s)
            - 'load_p': dict {bus: val}
            - 'load_q': dict {bus: val}
            - 'voll': dict {bus: val}
            - 'failed_grid_lines': list [line_ids]
        num_mes (int): Total number of MES units (K).
        transport_failed_edges (list): List of transport edge IDs that are damaged.
        data_dir (str): Path to data files.
        
    Returns:
        list of dict: Optimal staging locations. Each dict:
            {'mes_id': int, 'edge': (u, v), 'distance_from_u': float, 'coordinates': (x, y)}
    """
    print(f"--- Running Algorithm 1 for {len(scenarios)} Scenarios ---")
    
    # 1. Build Transportation Graph & Map Buses
    tn_graph, bus_to_tn_node = _build_transport_graph_and_mapping(data_dir, transport_failed_edges)
    
    # ----------------------------------------------------
    # Step 1 & 2: Solve Optimals for Each Scenario (Function 1)
    # ----------------------------------------------------
    scenario_optimals = [] # List of sets B_s
    
    for sc in scenarios:
        # print(f"Solving Scenario {sc['id']} (Prob: {sc['probability']:.2f})...")
        optimal_buses = function1_scenario_optimal(sc, num_mes, data_dir)
        scenario_optimals.append(optimal_buses)
        
    # ----------------------------------------------------
    # Step 3: Group Locations into Clusters (Function 2)
    # ----------------------------------------------------
    print("Grouping optimal locations across scenarios...")
    clusters = function2_group_locations(scenario_optimals, tn_graph, bus_to_tn_node)
    
    # ----------------------------------------------------
    # Step 4: Solve Stochastic 1-Median (Function 3)
    # ----------------------------------------------------
    final_locations = []
    probabilities = [sc['probability'] for sc in scenarios]
    
    print("Calculating optimal continuous staging locations...")
    for k, cluster_buses in enumerate(clusters):
        # cluster_buses is a list of Bus IDs [b_{1,k}, b_{2,k}, ...]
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
# Helper: Build Graph & Map Buses
# ==========================================

def _build_transport_graph_and_mapping(data_dir, failed_edges):
    """
    Reads raw CSVs, builds NetworkX graph, and maps Grid Buses to Transport Nodes
    based on matching (x, y) coordinates.
    """
    # Load Data
    tn_nodes_df = pd.read_csv(os.path.join(data_dir, 'transport_nodes.csv'))
    tn_edges_df = pd.read_csv(os.path.join(data_dir, 'transport_edges.csv'))
    buses_df = pd.read_csv(os.path.join(data_dir, 'buses.csv'))
    
    # Clean Columns
    tn_nodes_df.columns = tn_nodes_df.columns.str.strip()
    tn_edges_df.columns = tn_edges_df.columns.str.strip()
    buses_df.columns = buses_df.columns.str.strip()
    
    # 1. Build Graph
    G = nx.Graph()
    
    # Add Nodes
    for _, row in tn_nodes_df.iterrows():
        G.add_node(int(row['id']), pos=(float(row['x']), float(row['y'])))
        
    # Add Edges (Calculate Euclidean Distance)
    for _, row in tn_edges_df.iterrows():
        eid = int(row['id']) if 'id' in row else None
        
        # Skip failed edges
        if eid in failed_edges:
            continue
            
        u, v = int(row['node1']), int(row['node2'])
        pos_u = G.nodes[u]['pos']
        pos_v = G.nodes[v]['pos']
        dist = np.linalg.norm(np.array(pos_u) - np.array(pos_v))
        
        G.add_edge(u, v, weight=dist, id=eid)
        
    # 2. Map Buses to Transport Nodes
    # Logic: For each Grid Bus, find the Transport Node with minimum distance (ideally 0)
    bus_map = {}
    
    # Pre-extract TN coordinates for fast lookup
    tn_ids = tn_nodes_df['id'].values
    tn_coords = tn_nodes_df[['x', 'y']].values
    
    for _, row in buses_df.iterrows():
        bus_id = int(row['ID'])
        bus_x = float(row['x_coordinate'])
        bus_y = float(row['y_coordinate'])
        
        # Calculate distance to all transport nodes
        dists = np.sqrt(np.sum((tn_coords - np.array([bus_x, bus_y]))**2, axis=1))
        
        # Find closest
        min_idx = np.argmin(dists)
        closest_tn_id = tn_ids[min_idx]
        min_dist = dists[min_idx]
        
        # If distance is small (e.g., < 0.1), we assume it's the same location
        # Even if not perfect overlap, we map to the closest node for routing purposes
        bus_map[bus_id] = closest_tn_id
        
    return G, bus_map


# ==========================================
# Function 1: Scenario Optimal (Stage 3)
# ==========================================

def function1_scenario_optimal(scenario, num_mes, data_dir):
    """
    Returns optimal BUS IDs for MES placement for a specific scenario.
    """
    # Simulate available MES units
    mes_avail_ids = list(range(1, num_mes + 1))
    
    # Basic Generator Info (Can be customized)
    gen_info = {1: {'P_max': 500.0, 'Q_max': 500.0}}
    
    # Run Stage 3
    results = solve_stage3_reconfiguration(
        generator_info=gen_info,
        load_p_dict=scenario['load_p'],
        load_q_dict=scenario['load_q'],
        voll_dict=scenario['voll'],
        mes_avail=mes_avail_ids,
        failed_lines=scenario['failed_grid_lines'],
        data_dir=data_dir
    )
    
    optimal_buses = []
    if results['status'] == 'Optimal':
        # Extract locations
        for mes_id, data in results['mes_dispatch'].items():
            optimal_buses.append(data['bus'])
    else:
        # Default fallback
        optimal_buses = [1] * num_mes
        
    # Fill if fewer MES used than available
    while len(optimal_buses) < num_mes:
        optimal_buses.append(1)
        
    return optimal_buses[:num_mes]


# ==========================================
# Function 2: Grouping (Hungarian Algo)
# ==========================================

def function2_group_locations(scenario_optimals, tn_graph, bus_map):
    """
    Groups locations into K clusters.
    """
    num_scenarios = len(scenario_optimals)
    num_mes = len(scenario_optimals[0])
    
    # Initialize clusters with Scenario 1
    clusters = [[b] for b in scenario_optimals[0]]
    
    # Iterate through subsequent scenarios
    for s in range(1, num_scenarios):
        current_optimals = scenario_optimals[s]
        cost_matrix = np.zeros((num_mes, num_mes))
        
        for i in range(num_mes): # Cluster i
            # Centroid is roughly the last added bus
            prev_bus = clusters[i][-1]
            u = bus_map.get(prev_bus)
            
            for j in range(num_mes): # New candidate j
                new_bus = current_optimals[j]
                v = bus_map.get(new_bus)
                
                # Calculate Shortest Path Distance on TN
                if u and v:
                    try:
                        dist = nx.shortest_path_length(tn_graph, u, v, weight='weight')
                    except nx.NetworkXNoPath:
                        dist = 1e6
                else:
                    dist = 1e6
                
                cost_matrix[i, j] = dist
        
        # Min Weight Perfect Matching
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Assign
        for i, j in zip(row_ind, col_ind):
            clusters[i].append(current_optimals[j])
            
    return clusters


# ==========================================
# Function 3: Stochastic 1-Median
# ==========================================

def function3_stochastic_1_median(cluster_buses, probabilities, tn_graph, bus_map):
    """
    Finds optimal continuous location (x, y) on the transportation network.
    """
    best_cost = float('inf')
    best_loc = None
    
    # 1. Pre-calculate shortest paths from all nodes to target buses
    # targets[s] = (TransportNode, DistanceMap)
    targets = []
    
    for s, bus in enumerate(cluster_buses):
        t_node = bus_map.get(bus)
        if t_node:
            dists = nx.single_source_dijkstra_path_length(tn_graph, t_node, weight='weight')
            targets.append((t_node, dists))
        else:
            targets.append((None, {}))

    # 2. Iterate over every edge in the transport network
    for u, v, data in tn_graph.edges(data=True):
        length = data.get('weight', 0.0)
        if length == 0: continue
        
        # Objective function J(lambda)
        def objective(lam):
            expected_time = 0.0
            
            for s, (t_node, dist_map) in enumerate(targets):
                if t_node is None: continue
                
                prob = probabilities[s]
                
                # Distance from endpoints u and v to target
                d_u = dist_map.get(u, 1e6)
                d_v = dist_map.get(v, 1e6)
                
                # Travel time via u vs via v
                time = min(lam + d_u, (length - lam) + d_v)
                expected_time += prob * time
            
            return expected_time

        # Optimize scalar lambda
        res = minimize_scalar(objective, bounds=(0, length), method='bounded')
        
        if res.fun < best_cost:
            best_cost = res.fun
            
            # Interpolate coordinates
            pos_u = np.array(tn_graph.nodes[u]['pos'])
            pos_v = np.array(tn_graph.nodes[v]['pos'])
            ratio = res.x / length
            coords = pos_u + ratio * (pos_v - pos_u)
            
            best_loc = {
                'edge': (u, v),
                'lambda_from_u': res.x,
                'coordinates': tuple(coords),
                'expected_time': best_cost
            }
            
    return best_loc