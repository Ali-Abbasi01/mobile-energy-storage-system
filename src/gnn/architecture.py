import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool

class ResilienceGNN(nn.Module):
    def __init__(self, num_node_features, num_edge_features, hidden_dim=64, heads=4):
        """
        GNN Architecture for Power Grid Resilience.
        
        Args:
            num_node_features (int): Input features per node (P, Q, VoLL, IsGen).
            num_edge_features (int): Input features per edge (R, X, Cap, Failed).
            hidden_dim (int): Hidden dimension size.
            heads (int): Number of attention heads for GAT layers.
        """
        super(ResilienceGNN, self).__init__()
        
        # ---------------------------
        # 1. Shared Encoder (Feature Extraction)
        # ---------------------------
        # We use Graph Attention Networks (GAT) to capture grid topology
        self.conv1 = GATConv(num_node_features, hidden_dim, heads=heads, edge_dim=num_edge_features)
        self.conv2 = GATConv(hidden_dim * heads, hidden_dim, heads=heads, edge_dim=num_edge_features)
        self.conv3 = GATConv(hidden_dim * heads, hidden_dim, heads=1, edge_dim=num_edge_features)
        
        self.bn1 = nn.BatchNorm1d(hidden_dim * heads)
        self.bn2 = nn.BatchNorm1d(hidden_dim * heads)
        
        # ---------------------------
        # 2. Task-Specific Decoders (Heads)
        # ---------------------------
        
        # A. MES Location Head (Node Classification)
        # Predicts "score" for each node. We will apply Softmax over nodes later.
        self.mes_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1) # Single score per node
        )
        
        # B. Load Shedding Head (Node Regression)
        # Predicts fraction of load served (0.0 to 1.0)
        self.shed_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid() # Constrain output to [0, 1]
        )
        
        # C. Line Switching Head (Edge Classification)
        # Takes embeddings of two nodes (u, v) + edge attr -> Predicts Open/Closed
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + num_edge_features, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid() # Probability of line being CLOSED (Active)
        )

    def forward(self, x, edge_index, edge_attr, batch=None):
        """
        Forward pass of the model.
        """
        # --- Encoder ---
        x = self.conv1(x, edge_index, edge_attr)
        x = F.elu(self.bn1(x))
        
        x = self.conv2(x, edge_index, edge_attr)
        x = F.elu(self.bn2(x))
        
        x = self.conv3(x, edge_index, edge_attr)
        # x shape: [Num_Nodes, hidden_dim]
        
        # --- Decoders ---
        
        # 1. MES Prediction (Score per node)
        mes_scores = self.mes_head(x).squeeze()
        
        # 2. Shedding Prediction (Fraction per node)
        shed_fractions = self.shed_head(x).squeeze()
        
        # 3. Line Status Prediction (Score per edge)
        # We need to construct edge features by combining source node, target node, and raw edge attr
        src, dst = edge_index
        
        # Embeddings for source and destination nodes
        x_src = x[src]
        x_dst = x[dst]
        
        # Concatenate: [Node_u, Node_v, Edge_Features]
        edge_input = torch.cat([x_src, x_dst, edge_attr], dim=1)
        
        # Predict status
        line_status = self.edge_mlp(edge_input).squeeze()
        
        return mes_scores, shed_fractions, line_status

    # ==========================================
    # Training Methods
    # ==========================================

    def train_supervised(self, loader, optimizer, device='cpu'):
        """
        Phase 1: Supervised Training using MSE/BCE Loss against Gurobi labels.
        """
        self.train()
        total_loss = 0
        
        # Define Loss Functions
        criterion_mes = nn.CrossEntropyLoss() # For classification (Where is the MES?)
        criterion_shed = nn.MSELoss()         # For regression (How much load?)
        criterion_line = nn.BCELoss()         # For binary class (Open/Closed?)
        
        for data in loader:
            data = data.to(device)
            optimizer.zero_grad()
            
            # Forward Pass
            out_mes, out_shed, out_line = self(data.x, data.edge_index, data.edge_attr, data.batch)
            
            # --- Calculate Losses ---
            
            # 1. MES Loss
            # We treat MES placement as a classification problem over nodes in a graph.
            # We need to reshape outputs to [Batch_Size, Num_Nodes_Per_Graph] if possible,
            # or simply use BCEWithLogits if treating as "probability per node".
            # For simplicity here: BCE with the target binary mask.
            loss_mes = F.binary_cross_entropy_with_logits(out_mes, data.y_mes)
            
            # 2. Shedding Loss
            loss_shed = criterion_shed(out_shed, data.y_shed)
            
            # 3. Line Loss
            loss_line = criterion_line(out_line, data.y_line)
            
            # Total Loss (Weighted sum)
            loss = loss_mes + loss_shed + loss_line
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        return total_loss / len(loader)

    def train_unsupervised(self, loader, optimizer, physics_loss_fn, device='cpu'):
        """
        Phase 2: Unsupervised / Physics-Informed Tuning.
        
        Args:
            physics_loss_fn: A custom function that takes (preds, data) and calculates 
                             Cost of Lost Load + Constraint Violations.
        """
        self.train()
        total_loss = 0
        
        for data in loader:
            data = data.to(device)
            optimizer.zero_grad()
            
            # Forward Pass
            out_mes, out_shed, out_line = self(data.x, data.edge_index, data.edge_attr, data.batch)
            
            # Pack predictions into a dict for the physics loss function
            preds = {
                'mes': out_mes,   # Raw scores
                'shed': out_shed, # Fractions [0,1]
                'line': out_line  # Probabilities [0,1]
            }
            
            # Calculate Physics Loss (No Ground Truth Labels used here!)
            # This function calculates: Objective(Preds) + Penalty(Constraints(Preds))
            loss = physics_loss_fn(preds, data)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        return total_loss / len(loader)

    def test(self, loader, device='cpu'):
        """
        Evaluates the model on a test set.
        """
        self.eval()
        total_mse_shed = 0
        correct_lines = 0
        total_lines = 0
        
        with torch.no_grad():
            for data in loader:
                data = data.to(device)
                out_mes, out_shed, out_line = self(data.x, data.edge_index, data.edge_attr, data.batch)
                
                # Metrics
                total_mse_shed += F.mse_loss(out_shed, data.y_shed, reduction='sum').item()
                
                pred_lines = (out_line > 0.5).float()
                correct_lines += (pred_lines == data.y_line).sum().item()
                total_lines += data.y_line.numel()
                
        return {
            'mse_shed': total_mse_shed / len(loader.dataset),
            'acc_line': correct_lines / total_lines
        }