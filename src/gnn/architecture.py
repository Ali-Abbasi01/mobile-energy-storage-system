import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter

class EdgeUpdatingLayer(nn.Module):
    def __init__(self, hidden_dim):
        """
        A single layer of the Message Passing Neural Network where BOTH 
        edges and nodes are updated sequentially.
        """
        super(EdgeUpdatingLayer, self).__init__()
        
        # Edge Update MLP: Takes [Node_Src, Node_Dst, Edge_Attr] -> New Edge_Attr
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Node Update MLP: Takes [Node_Attr, Aggregated_Edge_Messages] -> New Node_Attr
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index
        
        # -----------------------------------------
        # 1. Update Edges
        # -----------------------------------------
        # Concatenate source bus, destination bus, and current line state
        edge_inputs = torch.cat([x[src], x[dst], edge_attr], dim=-1)
        
        # Calculate new edge embedding (with a residual connection)
        updated_edge_attr = edge_attr + self.edge_mlp(edge_inputs)
        
        # -----------------------------------------
        # 2. Aggregate Messages
        # -----------------------------------------
        # Buses sum up the newly updated embeddings of all connected lines
        # 'scatter' routes the edge features to the destination nodes
        messages = scatter(updated_edge_attr, dst, dim=0, dim_size=x.size(0), reduce='sum')
        
        # -----------------------------------------
        # 3. Update Nodes
        # -----------------------------------------
        # Concatenate current bus state with aggregated messages
        node_inputs = torch.cat([x, messages], dim=-1)
        
        # Calculate new node embedding (with a residual connection)
        updated_x = x + self.node_mlp(node_inputs)
        
        return updated_x, updated_edge_attr


class MESResilienceMPNN(nn.Module):
    def __init__(self, num_node_features=4, num_edge_features=1, hidden_dim=64, num_layers=3):
        """
        Full Encoder-Processor-Decoder Architecture for Stage 3 Reconfiguration.
        
        Args:
            num_node_features: 4 (P, Q, VoLL, Is_Gen)
            num_edge_features: e.g., 1 (Damaged Status) or more if including R/X
            hidden_dim: Size of the hidden embeddings
            num_layers: Number of message passing iterations
        """
        super(MESResilienceMPNN, self).__init__()
        
        # --- PHASE A: Encoders ---
        # Scale physical inputs into mathematical embeddings
        self.node_encoder = nn.Sequential(
            nn.Linear(num_node_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.edge_encoder = nn.Sequential(
            nn.Linear(num_edge_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # --- PHASE B: Processor (MPNN Layers) ---
        # Co-evolve buses and lines over multiple hops
        self.mpnn_layers = nn.ModuleList([
            EdgeUpdatingLayer(hidden_dim) for _ in range(num_layers)
        ])
        
        # --- PHASE C: Decoders (Multi-Task Heads) ---
        
        # 1. MES Placement (Node Classification)
        self.mes_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1) # Raw logits (use BCEWithLogitsLoss during training)
        )
        
        # 2. Load Shedding (Node Regression)
        self.shed_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid() # Constrains output to [0, 1] fraction of load served
        )
        
        # 3. Line Status (Edge Classification)
        self.line_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1) # Raw logits for Open/Closed (use BCEWithLogitsLoss)
        )

    def forward(self, data):
        """
        Expects a PyTorch Geometric Data object with:
        x, edge_index, edge_attr
        """
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        
        # 1. Encode
        x = self.node_encoder(x)
        edge_attr = self.edge_encoder(edge_attr)
        
        # 2. Process (Message Passing)
        for layer in self.mpnn_layers:
            x, edge_attr = layer(x, edge_index, edge_attr)
            
        # 3. Decode
        # Squeeze removes the trailing dimension (e.g., turns [33, 1] into [33])
        out_mes = self.mes_head(x).squeeze(-1)
        out_shed = self.shed_head(x).squeeze(-1)
        
        # Notice we use the FINAL edge_attr for line classification, not just nodes!
        out_line = self.line_head(edge_attr).squeeze(-1)
        
        return out_mes, out_shed, out_line