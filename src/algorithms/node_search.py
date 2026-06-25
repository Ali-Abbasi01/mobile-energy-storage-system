import pandas as pd
import networkx as nx
import math

def find_optimal_placement(cluster, probabilities, nodes_file, lines_file):
    """
    Finds the optimal transportation node that minimizes the expected 
    shortest path distance to a cluster of target nodes.
    
    Args:
        cluster (list): List of node IDs in the cluster (e.g., [16, 10, 3]).
        probabilities (list): Corresponding probabilities for each node (e.g., [0.3, 0.4, 0.3]).
        nodes_file (str): Path to the transport nodes CSV (e.g., 'transportnode.csv').
        lines_file (str): Path to the transport lines CSV (e.g., 'transportline.csv').
        
    Returns:
        tuple: (optimal_node_id, minimum_expected_distance)
    """
    # 1. Read the CSV files
    nodes_df = pd.read_csv(nodes_file).set_index('ID')
    lines_df = pd.read_csv(lines_file)
    
    # 2. Build the graph and calculate physical edge weights
    G = nx.Graph()
    for _, row in lines_df.iterrows():
        u = int(row['receive'])
        v = int(row['send'])
        
        # Ensure both nodes exist in the coordinates dataframe
        if u in nodes_df.index and v in nodes_df.index:
            x1, y1 = nodes_df.loc[u, 'x_coordinate'], nodes_df.loc[u, 'y_coordinate']
            x2, y2 = nodes_df.loc[v, 'x_coordinate'], nodes_df.loc[v, 'y_coordinate']
            
            # Calculate Euclidean distance for the edge weight
            dist = math.hypot(x1 - x2, y1 - y2)
            G.add_edge(u, v, weight=dist)

    # 3. Compute shortest paths from the cluster targets to all other nodes
    dist_to_targets = {}
    for target in cluster:
        if target not in G:
            raise ValueError(f"Target node {target} is not in the connected graph.")
        # nx.single_source_dijkstra_path_length returns a dict of distances to all reachable nodes
        dist_to_targets[target] = nx.single_source_dijkstra_path_length(G, target, weight='weight')
        
    # 4. Search all nodes to find the one with the minimum expected cost
    best_node = None
    min_expected_cost = float('inf')
    
    for candidate in G.nodes():
        expected_cost = 0.0
        
        # Calculate the probability-weighted sum of distances to the cluster
        for i, target in enumerate(cluster):
            prob = probabilities[i]
            # Look up the pre-calculated distance
            path_length = dist_to_targets[target][candidate]
            expected_cost += prob * path_length
            
        # Update the optimal node if this candidate is better
        if expected_cost < min_expected_cost:
            min_expected_cost = expected_cost
            best_node = candidate
            
    return best_node, min_expected_cost