import gurobipy as gp
from gurobipy import GRB
import pandas as pd
import numpy as np
import os

def solve_stage1_placement(
    buses_file,
    lines_file,
    mes_file,
    generator_info, 
    load_p_profile, 
    load_q_profile
):
    """
    Solves Stage 1: Optimal MES Placement & schedule.
    
    Args:
        buses_file (str): Path to the buses CSV file (e.g., 'ieee33_bus.csv').
        lines_file (str): Path to the lines CSV file (e.g., 'ieee33_line.csv').
        mes_file (str): Path to the MES CSV file (e.g., 'MES0.csv').
        generator_info (dict): {bus_id: {'P_max': float, 'Q_max': float, 'cost': [float] * T}}
        load_p_profile (pd.DataFrame): Index=Time, Columns=BusID. Active Load (MW/p.u.).
        load_q_profile (pd.DataFrame): Index=Time, Columns=BusID. Reactive Load (MVar/p.u.).
        
    Returns:
        dict: {
            'mes_locations': {mes_id: bus_id},
            'schedules': {mes_id: {'p_ch': [], 'p_dis': [], 'q_ch': [], 'q_dis': []}},
            'objective_value': float
        }
    """
    
    # ==========================================
    # 1. Load Data
    # ==========================================
    buses_df = pd.read_csv(buses_file).set_index('ID')
    lines_df = pd.read_csv(lines_file).set_index('ID')
    mes_df = pd.read_csv(mes_file).set_index('ID')

    # Constants & Sets
    T = len(load_p_profile)
    time_steps = range(T)
    buses = buses_df.index.tolist()
    lines = lines_df.index.tolist()
    mes_units = mes_df.index.tolist()
    
    # ==========================================
    # 2. Initialize Model
    # ==========================================
    m = gp.Model("Stage1_MES_Placement")
    m.setParam('OutputFlag', 1)
    
    # --- NEW: Set the MIP Gap to 0.5% ---
    m.setParam('MIPGap', 0.005)
    
    # ==========================================
    # 3. Define Variables
    # ==========================================
    # --- Grid Variables (per time t) ---
    # Voltage Squared (v_sq)
    v_sq = m.addVars(buses, time_steps, lb=0, name="v_sq")
    
    # Line Flows (Active f_p, Reactive f_q) and Current Squared (l_sq)
    f_p = m.addVars(lines, time_steps, lb=-GRB.INFINITY, name="f_p")
    f_q = m.addVars(lines, time_steps, lb=-GRB.INFINITY, name="f_q")
    l_sq = m.addVars(lines, time_steps, lb=0, name="l_sq")
    
    # Generator Output (P_gen, Q_gen)
    # We create vars for ALL buses, but fix to 0 if no generator exists there
    p_gen = m.addVars(buses, time_steps, lb=0, name="p_gen")
    q_gen = m.addVars(buses, time_steps, lb=-GRB.INFINITY, name="q_gen")
    
    # --- MES Variables ---
    # Placement Binary: z[k, b] = 1 if MES k is at Bus b
    z = m.addVars(mes_units, buses, vtype=GRB.BINARY, name="z")

    # Charge/Discharge Binray: u[k, b, t] = 1 if the unit is charging
    u_mode = m.addVars(mes_units, buses, time_steps, vtype=GRB.BINARY, name="u_mode") 
       
    # Operation (p_ch, p_dis, q_mes, energy e)
    p_ch = m.addVars(mes_units, buses, time_steps, lb=0, name="p_ch")
    p_dis = m.addVars(mes_units, buses, time_steps, lb=0, name="p_dis")
    q_ch = m.addVars(mes_units, buses, time_steps, lb=-GRB.INFINITY, name="q_ch")
    q_dis = m.addVars(mes_units, buses, time_steps, lb=-GRB.INFINITY, name="q_dis")
    
    # Energy State (per unit k, per time t) - Location independent storage
    e = m.addVars(mes_units, time_steps, lb=0, name="e")

    # ==========================================
    # 4. Constraints
    # ==========================================
    # --- A. Generator Limits ---
    for b in buses:
        if b in generator_info:
            gen = generator_info[b]
            for t in time_steps:
                m.addConstr(p_gen[b, t] <= gen['P_max'], name=f"GenPMax_{b}_{t}")
                m.addConstr(q_gen[b, t] <= gen['Q_max'], name=f"GenQMax_{b}_{t}")
                m.addConstr(q_gen[b, t] >= -gen['Q_max'], name=f"GenQMin_{b}_{t}")
        else:
            # No generator at this bus
            for t in time_steps:
                m.addConstr(p_gen[b, t] == 0)
                m.addConstr(q_gen[b, t] == 0)

    # --- B. Grid Constraints (Eq 2a - 2k) ---
    # Voltage Limits (Eq 2k)
    for b in buses:
        v_min_sq = buses_df.loc[b, 'V_min'] ** 2
        v_max_sq = buses_df.loc[b, 'V_max'] ** 2
        for t in time_steps:
            m.addConstr(v_sq[b, t] >= v_min_sq, name=f"Vmin_{b}_{t}")
            m.addConstr(v_sq[b, t] <= v_max_sq, name=f"Vmax_{b}_{t}")
            
    # Slack Bus Voltage Fixed (Bus 1)
    # Assuming Bus 1 is the slack/root
    slack_bus = 1
    for t in time_steps:
        m.addConstr(v_sq[slack_bus, t] == 1.0**2, name=f"SlackV_{t}")

    for l in lines:
        i = lines_df.loc[l, 'Sending_Bus']
        j = lines_df.loc[l, 'Receiving_Bus']
        r = lines_df.loc[l, 'Resistance']
        x = lines_df.loc[l, 'Reactance']
        s_max = lines_df.loc[l, 'Flow_Limit']
        
        for t in time_steps:
            # (2a) Flow Limit
            m.addQConstr(f_p[l, t]**2 + f_q[l, t]**2 <= s_max**2, name=f"FlowLimit_{l}_{t}")
            
            # (2b) Receiver Flow Limit
            # (f_p - l_sq*r)^2 + ... <= S_max^2.
            lhs_p = f_p[l, t] - r * l_sq[l, t]
            lhs_q = f_q[l, t] - x * l_sq[l, t]
            m.addQConstr(lhs_p**2 + lhs_q**2 <= s_max**2, name=f"FlowLim_Recv_{l}_{t}")
            
            # (2c) Voltage Drop: v_j = v_i - 2(r*fp + x*fq) + (r^2+x^2)*l_sq
            m.addConstr(
                v_sq[j, t] == v_sq[i, t] - 2*(r*f_p[l, t] + x*f_q[l, t]) + (r**2 + x**2)*l_sq[l, t],
                name=f"VDrop_{l}_{t}"
            )
            
            # (2d) Current Definition (SOCP Relaxation): f_p^2 + f_q^2 <= v_sq_i * l_sq
            m.addQConstr(f_p[l, t]**2 + f_q[l, t]**2 <= v_sq[i, t] * l_sq[l, t], name=f"SOCP_{l}_{t}")

    # Nodal Balance (2g / 2h)
    incoming_line = {b: [] for b in buses}
    outgoing_lines = {b: [] for b in buses}
    for l in lines:
        i, j = lines_df.loc[l, 'Sending_Bus'], lines_df.loc[l, 'Receiving_Bus']
        outgoing_lines[i].append(l)
        incoming_line[j].append(l)
        
    for b in buses:
        for t in time_steps:
            p_from = gp.quicksum((f_p[l, t] - lines_df.loc[l, 'Resistance'] * l_sq[l, t]) for l in incoming_line[b])
            q_from = gp.quicksum((f_q[l, t] - lines_df.loc[l, 'Reactance'] * l_sq[l, t]) for l in incoming_line[b])
            p_to = gp.quicksum(f_p[l, t] for l in outgoing_lines[b])
            q_to = gp.quicksum(f_q[l, t] for l in outgoing_lines[b])
            
            p_mes = gp.quicksum(p_dis[k, b, t] - p_ch[k, b, t] for k in mes_units)
            q_mes = gp.quicksum(q_dis[k, b, t] - q_ch[k, b, t] for k in mes_units)
            
            # Shunt Terms (G*v^2, B*v^2)
            shunt_p = buses_df.loc[b, 'Conductance'] * v_sq[b, t]
            shunt_q = buses_df.loc[b, 'Susceptance'] * v_sq[b, t]

            # Use str(b) for robust lookup
            pd_val = load_p_profile.loc[t, b] if b in load_p_profile.columns else load_p_profile.loc[t, str(b)]
            qd_val = load_q_profile.loc[t, b] if b in load_q_profile.columns else load_q_profile.loc[t, str(b)]

            m.addConstr(p_from - p_to + p_gen[b, t] + p_mes - shunt_p == pd_val)
            m.addConstr(q_from - q_to + q_gen[b, t] + q_mes + shunt_q == qd_val)

    # --- C. MES Constraints (Eq 3a - 3g) ---
    for k in mes_units:
        # Params
        E_max = mes_df.loc[k, 'Energy_Rating_MWh']
        P_max = mes_df.loc[k, 'Power_Rating_MW']
        K_factor = mes_df.loc[k, 'Power_Factor']
        
        # (3c) Boundary Conditions
        m.addConstr(e[k, 0] == 0.5 * E_max, name=f"E_Start_{k}")

        # (3c) End Condition
        m.addConstr(e[k, T-1] == 0.5 * E_max, name=f"E_End_{k}")
        
        # Location Constraint: Unit k must be at exactly one bus
        m.addConstr(gp.quicksum(z[k, b] for b in buses) == 1, name=f"LocConstraint_{k}")

        for t in time_steps:
            # (3b) Energy Limits
            m.addConstr(e[k, t] <= E_max, name=f"EMax_{k}_{t}")
            
            # (3a) Energy Dynamics
            # e_t = e_{t-1} + (p_ch - p_dis)
            total_ch = gp.quicksum(p_ch[k, b, t] for b in buses)
            total_dis = gp.quicksum(p_dis[k, b, t] for b in buses)
            
            if t == 0:
                m.addConstr(
                    e[k, t] == 0.5 * E_max + (total_ch - total_dis),
                    name=f"EDyn_{k}_{t}"
                )
            else:
                m.addConstr(
                    e[k, t] == e[k, t-1] + (total_ch - total_dis),
                    name=f"EDyn_{k}_{t}"
                )
            
            for b in buses:
                # (3d & 3e) Power Limits linked to Location
                # If z[k,b] = 0, then p_ch/dis must be 0
                m.addConstr(p_ch[k, b, t] <= P_max * z[k, b], name=f"PChMax_{k}_{b}_{t}")
                m.addConstr(p_dis[k, b, t] <= P_max * z[k, b], name=f"PDisMax_{k}_{b}_{t}")

                # p_ch allowed only if u_mode = 1
                m.addConstr(p_ch[k, b, t] <= P_max * u_mode[k, b, t])

                # p_dis allowed only if u_mode = 0 (i.e., 1 - u_mode = 1)
                m.addConstr(p_dis[k, b, t] <= P_max * (1 - u_mode[k, b, t]))
                
                # (3f & 3g) Reactive Capability
                # |q| <= K * p
                m.addConstr(q_ch[k, b, t] <= K_factor * p_ch[k, b, t])
                m.addConstr(q_ch[k, b, t] >= -K_factor * p_ch[k, b, t])
                m.addConstr(q_dis[k, b, t] <= K_factor * p_dis[k, b, t])
                m.addConstr(q_dis[k, b, t] >= -K_factor * p_dis[k, b, t])

        # (3c) End Condition
        m.addConstr(e[k, T-1] == 0.5 * E_max, name=f"E_End_{k}")

    # ==========================================
    # 5. Objective Function
    # ==========================================
    # Min Sum( Cost_gen(b, t) * P_gen(b, t) )
    obj = 0
    for b in buses:
        if b in generator_info:
            costs = generator_info[b]['cost'] # List of length T
            for t in time_steps:
                obj += costs[t] * p_gen[b, t]
    
    m.setObjective(obj, GRB.MINIMIZE)
    
    # ==========================================
    # 6. Solve & Extract
    # ==========================================
    m.optimize()
    
    if m.status == GRB.OPTIMAL:
        # Extract Locations
        mes_locs = {}
        for k in mes_units:
            for b in buses:
                if z[k, b].X > 0.5:
                    mes_locs[k] = b
                    break
        
        # Extract Schedules
        schedules = {}
        for k in mes_units:
            p_ch_sched = [sum(p_ch[k, b, t].X for b in buses) for t in time_steps]
            p_dis_sched = [sum(p_dis[k, b, t].X for b in buses) for t in time_steps]
            e_sched = [e[k, t].X for t in time_steps]
            
            schedules[k] = {
                'p_ch': p_ch_sched,
                'p_dis': p_dis_sched,
                'energy': e_sched
            }
            
        p_gen_vals = {k: v.X for k, v in p_gen.items()}
        
        return {
            'mes_locations': mes_locs,
            'schedules': schedules,
            'objective_value': m.objVal,
            'p_gen_bt': p_gen_vals
        }
    else:
        print("Optimization failed or infeasible.")
        return None