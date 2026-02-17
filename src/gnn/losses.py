import torch
import torch.nn.functional as F

class PhysicsLoss(torch.nn.Module):
    def __init__(self, 
                 gen_capacity_mw=10.0, 
                 mes_capacity_mw=2.0, 
                 num_mes_target=1, 
                 lambda_voll=1.0, 
                 lambda_constraints=10.0):
        super(PhysicsLoss, self).__init__()
        self.P_gen_max = gen_capacity_mw
        self.P_mes_max = mes_capacity_mw
        self.N_mes = float(num_mes_target)
        self.w_obj = lambda_voll
        self.w_con = lambda_constraints

    def forward(self, preds, data):
        """
        Calculates the unsupervised physics loss.
        """
        # Unpack Features
        # x: [P_load, Q_load, VoLL, Is_Gen]
        p_load = data.x[:, 0]       
        voll = data.x[:, 2]         
        
        # Edge Attr: [R, X, Cap, Is_Failed]
        # We need to be careful with edge indices matching pred_line
        is_failed = data.edge_attr[:, 3] 
        
        # Unpack Predictions
        pred_shed = preds['shed']   # Fraction SERVED [0, 1]
        pred_line = preds['line']   # Probability Closed [0, 1]
        
        # --- FIX: MES Normalization ---
        # Raw logits -> Softmax to ensure sum is 1.0 (approx probability distribution)
        # If we expect N units, we scale the softmax output by N.
        # This prevents the "phantom capacity" bug.
        raw_mes_logits = preds['mes']
        pred_mes_prob = F.softmax(raw_mes_logits, dim=0) * self.N_mes
        
        # ==========================================
        # 1. Main Objective: Minimize Cost of Lost Load (VoLL)
        # ==========================================
        # Loss = sum( VoLL * P_load * (1 - Fraction_Served) )
        load_lost = p_load * (1.0 - pred_shed)
        cost_of_lost_load = torch.sum(voll * load_lost)
        
        # ==========================================
        # 2. Constraint Penalties
        # ==========================================
        
        # A. Global Power Balance (Capacity Constraint)
        # Total Load Served <= Total Generation + (Expected MES Capacity)
        total_load_served = torch.sum(p_load * pred_shed)
        
        # Expected MES Injection = sum(prob_at_node * Capacity)
        # Since sum(prob) = N_mes, this correctly models N units.
        total_mes_injection = torch.sum(pred_mes_prob) * self.P_mes_max
        total_supply = self.P_gen_max + total_mes_injection
        
        # Penalty if Load > Supply
        capacity_violation = F.relu(total_load_served - total_supply)
        
        # B. Failed Line Constraint
        # Penalize if model tries to close a failed line.
        # We assume pred_line aligns with data.edge_attr indices.
        line_violation = torch.sum(pred_line * is_failed)
        
        # ==========================================
        # 3. Total Loss
        # ==========================================
        
        # We add a small epsilon to denominator if needed, but not here.
        # Scale penalties to be on same order of magnitude as VoLL (usually thousands)
        penalty_term = self.w_con * (capacity_violation + line_violation)
        
        return (self.w_obj * cost_of_lost_load) + penalty_term