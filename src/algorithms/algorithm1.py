import gurobipy as gp
from gurobipy import GRB
import pandas as pd
import numpy as np
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.algorithms.stage3 import solve_stage3_reconfiguration
from src.algorithms.clique import cluster_by_spatial_network_clique
from src.algorithms.node_search import find_optimal_placement

def algorithm1(
    buses_file,
    lines_file,       
    mes_file,
    generator_info,
    load_p_dict,
    load_q_dict,
    voll_dict,
    scenarios_file,
    transpportline_file,
    transportnode_file
):
    """
    Executes the full multi-stage heuristic for Mobile Energy Storage (MES) placement:
    1. Solves the Stage 3 optimal dispatch for each failure scenario independently.
    2. Clusters the resulting optimal locations across all scenarios to minimize geographic spread (Clique Cost).
    3. Performs a 1-median search to find the final optimal transportation node for each MES unit.
    """
    
    # ==========================================
    # 1. Load System Data
    # ==========================================
    # Read CSV files into pandas DataFrames and set 'ID' as the index
    buses_df = pd.read_csv(buses_file).set_index('ID')
    lines_df = pd.read_csv(lines_file).set_index('ID')
    mes_df = pd.read_csv(mes_file).set_index('ID')
    scenarios_df = pd.read_csv(scenarios_file).set_index('ID')
    transportline_df = pd.read_csv(transpportline_file).set_index('ID')
    transportnode_df = pd.read_csv(transportnode_file).set_index('ID')

    # Extract lists of IDs to iterate over
    buses = buses_df.index.tolist()
    lines = lines_df.index.tolist()
    scenarios = scenarios_df.index.tolist()
    mes = mes_df.index.tolist()

    # This will hold the lists of optimal bus placements for every scenario
    # Format: [[Scenario 1 MES placements], [Scenario 2 MES placements], ...]
    dispatch_set = []

    # ==========================================
    # 2. Stage 3: Scenario Evaluation
    # ==========================================
    for i in scenarios:

        # Isolate the current scenario row
        row = scenarios_df.loc[i]
        # Identify failed lines (columns where the binary indicator is 0)
        failed_lines = row[row == 0].index.tolist()
        # Convert the column names (strings) to integers to match the line IDs
        failed_lines = [int(x) for x in failed_lines]

        # Assume all MES units are available for placement in this stage
        mes_avail = mes

        # Run the grid reconfiguration MILP to find the absolute best placements 
        # for this specific set of failed lines
        results = solve_stage3_reconfiguration(
            generator_info=generator_info,
            load_p_dict=load_p_dict,
            load_q_dict=load_q_dict,
            voll_dict=voll_dict,
            mes_avail=mes_avail,
            failed_lines=failed_lines,
            buses_file=buses_file,
            lines_file=lines_file,
            mes_file=mes_file
        )

        # Temporary list to hold the chosen buses for this specific scenario
        mes_dispatch = []

        # Extract the optimal bus location for each individual MES unit
        for j in mes:
            mes_dispatch.append(results['mes_dispatch'][j]['bus'])

        # Store this scenario's results in the master set
        dispatch_set.append(mes_dispatch)

    # ==========================================
    # 3. Transportation Graph Preparation
    # ==========================================
    # Convert node coordinates from the dataframe into a dictionary: {ID: (x, y)}
    node_coords = transportnode_df[['x_coordinate', 'y_coordinate']].apply(tuple, axis=1).to_dict()

    # Zip the receive and send columns to create a list of edge tuples: [(u, v), ...]
    edges = list(zip(transportline_df['receive'], transportline_df['send']))

    # ==========================================
    # 4. Spatial Clustering (Clique Cost)
    # ==========================================
    # Group the scenario-specific placements into strictly sized geographical clusters 
    # based on the physical shortest path distances along the transportation network.
    final_clusters, total_cost = cluster_by_spatial_network_clique(node_coords=node_coords, edges=edges, node_sets=dispatch_set)

    # Extract the probabilities for each scenario into a simple list
    prob_list = scenarios_df['prob'].tolist()

    # Dictionary to store the final optimal node and expected cost for each MES unit
    optimal_nodes = {}

    # ==========================================
    # 5. Final Placement (1-Median Node Search)
    # ==========================================
    # Iterate through each MES unit and its corresponding localized cluster
    for i in mes:
        # Note: mes IDs start at 1, but python lists are 0-indexed, so we use i-1
        cluster = final_clusters[i-1]

        # Find the single transportation node that minimizes 
        # the probability-weighted distance to all nodes in this specific cluster
        best_node, min_expected_cost = find_optimal_placement(cluster=cluster, probabilities=prob_list, nodes_file=transportnode_file, lines_file=transpportline_file)
        
        # Save the results for this MES unit
        optimal_nodes[i] = {'node':best_node, 'expected_cost':min_expected_cost}

    return optimal_nodes