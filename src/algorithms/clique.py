import networkx as nx
import math
import gurobipy as gp
from gurobipy import GRB
import itertools
import os

def cluster_by_spatial_network_clique(node_coords, edges, node_sets):
    """
    Clusters nodes from different scenarios to minimize clique cost.
    Distances are calculated strictly along the graph's edges, 
    but edge weights are derived from the node coordinates.
    
    Args:
        node_coords (dict): Node IDs to (x, y) coordinates. {1: (0, 0), 2: (1, 1)}
        edges (list of tuples): Allowed edges in the graph. [(1, 2), (2, 3)]
        node_sets (list of lists): The nodes returned by specific scenarios.
                                   
    Returns:
        list of lists: The optimally formed clusters.
        float: The optimal clique cost.
    """
    S = len(node_sets)          # Number of scenarios
    K = len(node_sets[0])       # Number of clusters to form
    
    # 1. Build the Graph and assign weights based on coordinates
    G = nx.Graph()
    for u, v in edges:
        if u in node_coords and v in node_coords:
            x1, y1 = node_coords[u]
            x2, y2 = node_coords[v]
            # Calculate Euclidean distance for this specific edge
            edge_length = math.hypot(x1 - x2, y1 - y2)
            G.add_edge(u, v, weight=edge_length)
        else:
            raise ValueError(f"Edge ({u}, {v}) refers to coordinates that do not exist.")

    # 2. Pre-compute ALL-PAIRS DIJKSTRA using the coordinate-based weights
    try:
        dist = dict(nx.all_pairs_dijkstra_path_length(G, weight='weight'))
    except nx.NetworkXError as e:
        print(f"Graph error: {e}. Ensure all scenario nodes are connected.")
        return None, None
    
    # Verify all scenario nodes are in the connected graph
    all_target_nodes = list(set([node for subset in node_sets for node in subset]))
    for node in all_target_nodes:
        if node not in dist:
            raise ValueError(f"Node {node} is not reachable in the defined edge network.")

    # 3. Initialize the Gurobi Model
    m = gp.Model("Spatial_Network_Clique_Clustering")
    m.setParam('OutputFlag', 0) 
    
    # 4. Decision Variables
    x = {}
    for s in range(S):
        for i in range(K):
            for c in range(K):
                x[s, i, c] = m.addVar(vtype=GRB.BINARY, name=f"x_{s}_{i}_{c}")
                
    y = {}
    for s1, s2 in itertools.combinations(range(S), 2):
        for i in range(K):
            for j in range(K):
                for c in range(K):
                    y[s1, i, s2, j, c] = m.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=1, 
                                                  name=f"y_{s1}_{i}_{s2}_{j}_{c}")

    # 5. Constraints
    for s in range(S):
        for i in range(K):
            m.addConstr(gp.quicksum(x[s, i, c] for c in range(K)) == 1, name=f"AssignNode_{s}_{i}")
            
    for s in range(S):
        for c in range(K):
            m.addConstr(gp.quicksum(x[s, i, c] for i in range(K)) == 1, name=f"ClusterFill_{s}_{c}")
            
    for s1, s2 in itertools.combinations(range(S), 2):
        for i in range(K):
            for j in range(K):
                for c in range(K):
                    m.addConstr(
                        y[s1, i, s2, j, c] >= x[s1, i, c] + x[s2, j, c] - 1,
                        name=f"Lin_{s1}_{i}_{s2}_{j}_{c}"
                    )

    # 6. Objective Function
    obj = gp.quicksum(
        dist[node_sets[s1][i]][node_sets[s2][j]] * y[s1, i, s2, j, c]
        for s1, s2 in itertools.combinations(range(S), 2)
        for i in range(K)
        for j in range(K)
        for c in range(K)
    )
    
    m.setObjective(obj, GRB.MINIMIZE)
    
    # 7. Optimize
    m.optimize()
    
    # 8. Extract Results
    clusters = [[] for _ in range(K)]
    if m.status == GRB.OPTIMAL:
        for c in range(K):
            for s in range(S):
                for i in range(K):
                    if x[s, i, c].X > 0.5:
                        clusters[c].append(node_sets[s][i])
        return clusters, m.ObjVal
    else:
        print("No optimal solution found.")
        return None, None