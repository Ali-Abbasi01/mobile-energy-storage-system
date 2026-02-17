import gurobipy as gp
from gurobipy import GRB
import pandas as pd
import numpy as np
import os

def solve_stage3_reconfiguration(
    generator_info,
    load_p_dict,
    load_q_dict,
    voll_dict,
    mes_avail,
    failed_lines,
    data_dir='../../data/raw'
):
    """
    Solves Stage 3: Reconfiguration in Response to Updates.
    
    Args:
        generator_info (dict): {bus_id: {'P_max': float, 'Q_max': float}}
        load_p_dict (dict): {bus_id: active_load_MW}
        load_q_dict (dict): {bus_id: reactive_load_MVar}
        voll_dict (dict): {bus_id: value_of_lost_load_per_MW}
        mes_avail (list): List of MES IDs available to be placed.
        failed_lines (list): List of Line IDs that are destroyed/faulted.
        data_dir (str): Path to raw CSV files.
        
    Returns:
        dict: Results including objective value, MES locations, line statuses, and load shedding statuses.
    """
    
    # ==========================================
    # 1. Load System Data
    # ==========================================
    if not os.path.exists(data_dir):
        data_dir = os.path.join(os.getcwd(), 'data', 'raw')
        
    buses_df = pd.read_csv(os.path.join(data_dir, 'ieee33_bus.csv')).set_index('ID')
    lines_df = pd.read_csv(os.path.join(data_dir, 'ieee33_line.csv')).set_index('ID')
    mes_df = pd.read_csv(os.path.join(data_dir, 'MES.csv')).set_index('ID')

    buses = buses_df.index.tolist()
    lines = lines_df.index.tolist()
    
    # Big-M value for voltage constraint relaxations
    M = 10.0 
    
    # ==========================================
    # 2. Initialize Model
    # ==========================================
    m = gp.Model("Stage3_Reconfiguration")
    m.setParam('OutputFlag', 1)
    
    # ==========================================
    # 3. Define Variables
    # ==========================================
    
    # --- Grid Variables ---
    v_sq = m.addVars(buses, lb=0, name="v_sq")
    f_p = m.addVars(lines, lb=-GRB.INFINITY, name="f_p")
    f_q = m.addVars(lines, lb=-GRB.INFINITY, name="f_q")
    l_sq = m.addVars(lines, lb=0, name="l_sq")
    
    p_gen = m.addVars(buses, lb=0, name="p_gen")
    q_gen = m.addVars(buses, lb=-GRB.INFINITY, name="q_gen")
    
    # --- Decision Variables ---
    # Line Status: 1 if closed, 0 if open
    sigma_l = m.addVars(lines, vtype=GRB.BINARY, name="sigma_l")
    
    # Load Shedding Status: 1 if served, 0 if shed
    sigma_d = m.addVars(buses, vtype=GRB.BINARY, name="sigma_d")
    
    # --- MES Variables ---
    # MES Placement (Binary)
    u_kb = m.addVars(mes_avail, buses, vtype=GRB.BINARY, name="u_kb")
    
    # MES Discharge Power
    p_dis = m.addVars(mes_avail, buses, lb=0, name="p_dis")
    q_dis = m.addVars(mes_avail, buses, lb=-GRB.INFINITY, name="q_dis")

    # ==========================================
    # 4. Constraints
    # ==========================================
    
    # --- A. Generator & Voltage Limits (Eq 6e - 6g) ---
    for b in buses:
        # Voltage bounds (Eq 6g)
        m.addConstr(v_sq[b] >= buses_df.loc[b, 'V_min']**2)
        m.addConstr(v_sq[b] <= buses_df.loc[b, 'V_max']**2)
        
        # Generator bounds (Eq 6e, 6f)
        if b in generator_info:
            m.addConstr(p_gen[b] <= generator_info[b]['P_max'])
            m.addConstr(q_gen[b] <= generator_info[b]['Q_max'])
            m.addConstr(q_gen[b] >= -generator_info[b]['Q_max'])
        else:
            m.addConstr(p_gen[b] == 0)
            m.addConstr(q_gen[b] == 0)

    # --- B. Grid Reconfiguration Constraints ---
    # Force failed lines to be OPEN
    for l in failed_lines:
        if l in lines:
            m.addConstr(sigma_l[l] == 0, name=f"FailedLine_{l}")

    for l in lines:
        i = lines_df.loc[l, 'Sending_Bus']
        j = lines_df.loc[l, 'Receiving_Bus']
        r = lines_df.loc[l, 'Resistance']
        x = lines_df.loc[l, 'Reactance']
        s_max = lines_df.loc[l, 'Flow_Limit']
        
        # (6a) Big-M Voltage Drop Formulation for switchable lines
        v_diff = v_sq[j] - v_sq[i] + 2*(r*f_p[l] + x*f_q[l]) - (r**2 + x**2)*l_sq[l]
        m.addConstr(v_diff <= M * (1 - sigma_l[l]))
        m.addConstr(v_diff >= -M * (1 - sigma_l[l]))
        
        # (6b) Current definition (SOCP relaxation)
        m.addQConstr(f_p[l]**2 + f_q[l]**2 <= v_sq[i] * l_sq[l])
        
        # (6h) Sending end apparent power limit, tied to line status
        m.addQConstr(f_p[l]**2 + f_q[l]**2 <= (s_max**2) * sigma_l[l])
        
        # (6i) Receiving end apparent power limit, tied to line status
        lhs_p = f_p[l] - r * l_sq[l]
        lhs_q = f_q[l] - x * l_sq[l]
        m.addQConstr(lhs_p**2 + lhs_q**2 <= (s_max**2) * sigma_l[l])

    # --- C. Nodal Balance (Eq 6j - 6k) ---
    incoming_line = {b: [] for b in buses}
    outgoing_lines = {b: [] for b in buses}
    for l in lines:
        i, j = lines_df.loc[l, 'Sending_Bus'], lines_df.loc[l, 'Receiving_Bus']
        outgoing_lines[i].append(l)
        incoming_line[j].append(l)
        
    for b in buses:
        p_from = gp.quicksum((f_p[l] - lines_df.loc[l, 'Resistance'] * l_sq[l]) for l in incoming_line[b])
        q_from = gp.quicksum((f_q[l] - lines_df.loc[l, 'Reactance'] * l_sq[l]) for l in incoming_line[b])
        p_to = gp.quicksum(f_p[l] for l in outgoing_lines[b])
        q_to = gp.quicksum(f_q[l] for l in outgoing_lines[b])
        
        p_mes_inj = gp.quicksum(p_dis[k, b] for k in mes_avail)
        q_mes_inj = gp.quicksum(q_dis[k, b] for k in mes_avail)
        
        shunt_p = buses_df.loc[b, 'Conductance'] * v_sq[b]
        shunt_q = buses_df.loc[b, 'Susceptance'] * v_sq[b]

        p_d = load_p_dict.get(b, 0.0)
        q_d = load_q_dict.get(b, 0.0)

        # Active Power Balance (6j)
        m.addConstr(p_from - p_to + p_gen[b] + p_mes_inj == sigma_d[b] * p_d + shunt_p)
        
        # Reactive Power Balance (6k)
        m.addConstr(q_from - q_to + q_gen[b] + q_mes_inj == sigma_d[b] * q_d - shunt_q)

    # --- D. MES Constraints (Eq 7a - 7c) ---
    for k in mes_avail:
        P_max = mes_df.loc[k, 'Power_Rating_MW']
        K_factor = np.tan(np.arccos(mes_df.loc[k, 'Power_Factor']))
        
        # Each MES unit can be placed at most once in the network
        m.addConstr(gp.quicksum(u_kb[k, b] for b in buses) <= 1)
        
        for b in buses:
            # (7a) Discharge limit tied to location variable u_kb
            m.addConstr(p_dis[k, b] <= P_max * u_kb[k, b])
            
            # (7c) Reactive capability limits
            m.addConstr(q_dis[k, b] <= K_factor * p_dis[k, b])
            m.addConstr(q_dis[k, b] >= -K_factor * p_dis[k, b])
            
    # (7b) Max MES units per bus (Assuming limit of 1 per bus for simplicity)
    for b in buses:
        m.addConstr(gp.quicksum(u_kb[k, b] for k in mes_avail) <= 1)

    # ==========================================
    # 5. Objective Function (Eq 5)
    # ==========================================
    # Minimize Cost of Lost Load
    obj = gp.quicksum(
        voll_dict.get(b, 0.0) * load_p_dict.get(b, 0.0) * (1 - sigma_d[b]) 
        for b in buses
    )
    
    m.setObjective(obj, GRB.MINIMIZE)
    
    # ==========================================
    # 6. Solve & Extract Results
    # ==========================================
    m.optimize()
    
    if m.status == GRB.OPTIMAL:
        # 1. Line Statuses (Topology)
        line_statuses = {l: int(round(sigma_l[l].X)) for l in lines}
        
        # 2. Load Shedding Status (Fraction of load served)
        load_served = {b: round(sigma_d[b].X, 4) for b in buses}
        
        # 3. MES Locations & Dispatch
        mes_results = {}
        for k in mes_avail:
            for b in buses:
                if u_kb[k, b].X > 0.5:
                    mes_results[k] = {
                        'bus': b,
                        'p_dis': p_dis[k, b].X,
                        'q_dis': q_dis[k, b].X
                    }
                    break

        return {
            'status': 'Optimal',
            'objective_value_VoLL': m.objVal,
            'line_status': line_statuses,
            'load_served_fraction': load_served,
            'mes_dispatch': mes_results
        }
    else:
        print("Optimization failed or model is infeasible.")
        m.computeIIS()
        m.write("stage3_infeasible.ilp")
        return {'status': 'Infeasible'}