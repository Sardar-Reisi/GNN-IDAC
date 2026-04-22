import torch
import torch.nn as nn
import torch.nn.functional as F

import torch_geometric.nn as gnn
from torch_geometric.nn import (
    global_add_pool, global_mean_pool, global_max_pool,
    Set2Set, GATConv, AttentionalAggregation, GlobalAttention
)

from src.mol2graph import n_atom_features, n_bond_features

def _get_activation(name: str) -> nn.Module:
    name = (name or "relu").lower()
    if name == "relu":
        return nn.ReLU()
    if name == "leakyrelu":
        return nn.LeakyReLU()
    if name == "elu":
        return nn.ELU()
    if name == "gelu":
        return nn.GELU()
    if name == "tanh":
        return nn.Tanh()
    if name == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"Unknown activation '{name}'. Use e.g. relu/gelu/elu/leakyrelu/tanh/sigmoid.")

def build_mlp(
    in_dim: int,
    hidden_dims: list[int],
    out_dim: int,
    activation: str = "relu",
    dropout: float = 0.0,
    use_batchnorm: bool = True,
) -> nn.Sequential:
    """
    MLP: (Linear -> (BN) -> Act -> (Dropout))* -> Linear(out)
    """
    act = _get_activation(activation)
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(h))
        layers.append(act.__class__())  # new instance
        if dropout and dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)

class GNN_mol(nn.Module):
    def __init__(self, num_layer, drop_ratio, conv_dim, gnn_type, JK, neurons_message=None):
        super(GNN_mol, self).__init__()

        # Initialization
        self.num_layer  = num_layer
        self.drop_ratio = drop_ratio
        self.conv_dim   = conv_dim
        self.gnn_type   = gnn_type
        self.JK         = JK
        self.neurons_message = neurons_message

        self.node_dim   =  n_atom_features()      # Num features nodes
        self.edge_dim   =  n_bond_features()      # Num features edges

        # List of GNNs
        self.convs       = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        # First embedding atom_dim to conv_dim
        self.linatoms = nn.Linear(self.node_dim , conv_dim)
        
        # Attention module for JK attention mode
        if JK == "attention":
            self.attention_weights = nn.Linear(conv_dim, 1)
        
        # GRU
        #self.gru = nn.GRU(conv_dim, conv_dim)

        # GNN layers
        for layer in range(num_layer):
            if gnn_type == 'NNConv':
              neurons_message = self.neurons_message
              mes_nn = nn.Sequential(nn.Linear(self.edge_dim, neurons_message), nn.ReLU(), nn.Linear(neurons_message, conv_dim**2))
              self.convs.append(gnn.NNConv(conv_dim, conv_dim, mes_nn, aggr='mean'))
            elif gnn_type == 'GATConv':
              # GATConv with num_heads attention heads
              heads = 8
              self.convs.append(GATConv(conv_dim, conv_dim // heads, heads=heads, dropout=drop_ratio))
            else:
                raise ValueError(f'Undefined GNN type called {gnn_type}')
            self.batch_norms.append(nn.BatchNorm1d(conv_dim))

    def forward(self, batched_data):
        x, edge_index, edge_attr = batched_data.x, batched_data.edge_index, batched_data.edge_attr

        # Original node dimension to first conv dimension
        x = F.leaky_relu(self.linatoms(x))
        #h = x.unsqueeze(0)

        # GNN layers
        x_list = [x]
        for layer in range(self.num_layer):
            if self.gnn_type == 'NNConv':
                x = self.convs[layer](x_list[layer], edge_index, edge_attr)
            elif self.gnn_type == 'GATConv':
                x = self.convs[layer](x_list[layer], edge_index)
            
            x = self.batch_norms[layer](x)
            
            # Remove activation function from last layer
            if layer == self.num_layer - 1 and False:
                x = F.dropout(x, self.drop_ratio, training=self.training)
            else:
                x = F.dropout(F.leaky_relu(x), self.drop_ratio, training=self.training)
            #out, h = self.gru(x.unsqueeze(0), h)
            #out = out.squeeze(0)
            x_list.append(x)

        ### Jumping knowledge https://arxiv.org/pdf/1806.03536.pdf
        if self.JK == "last":
            x = x_list[-1]
        elif self.JK == "sum":
            x = 0
            for layer in range(self.num_layer):
                x += x_list[layer]
        elif self.JK == "mean":
            x = 0
            for layer in range(self.num_layer):
                x += x_list[layer]
            x = x/self.num_layer
        elif self.JK == "attention":
            # Compute attention weights for each layer output
            attention_logits = []
            for layer_out in x_list:
                weights = self.attention_weights(layer_out)  # [num_nodes, 1]
                attention_logits.append(weights)
            attention_logits = torch.cat(attention_logits, dim=1)  # [num_nodes, num_layers+1]
            attention_weights = torch.softmax(attention_logits, dim=1)  # [num_nodes, num_layers+1]
            
            # Weighted sum of all layer outputs
            x = torch.zeros_like(x_list[0])
            for layer_idx, layer_out in enumerate(x_list):
                x = x + attention_weights[:, layer_idx:layer_idx+1] * layer_out
        elif self.JK == None:
            x = torch.cat(x_list, dim=1)
        else:
            raise ValueError("Invalid JK mode.")
        return x
    

class GNNMultiHeadRegressor(nn.Module):
    """
    Single-molecule encoder + regression heads.

    Keeps constructor args consistent with repo's GNN class,
    and adds:
      - activation (str): activation type used in regression heads
    """
    def __init__(
        self,
        num_layer=3,
        drop_ratio=0.5,
        conv_dim=100,
        gnn_type='NNConv',
        JK='last',
        graph_pooling='mean',
        neurons_message=None,
        mlp_heads=4,
        mlp_layers=None,
        mlp_dims=None,
        activation="relu",      # <-- NEW
    ):
        super().__init__()

        self.num_layer = num_layer
        self.drop_ratio = drop_ratio
        self.conv_dim = conv_dim
        self.gnn_type = gnn_type
        self.JK = JK
        self.graph_pooling = graph_pooling
        self.neurons_message = neurons_message
        self.mlp_heads = mlp_heads                           
        self.mlp_layers = mlp_layers
        self.mlp_dims = mlp_dims
        self.activation = activation

        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        # Encoder (same style as repo)
        self.gnn = GNN_mol(num_layer, drop_ratio, conv_dim, gnn_type, JK, neurons_message)

        # Pooling (same options as repo)
        if graph_pooling == "sum":
            self.pool = global_add_pool
            emb_dim = conv_dim
        elif graph_pooling == "mean":
            self.pool = global_mean_pool
            emb_dim = conv_dim
        elif graph_pooling == "max":
            self.pool = global_max_pool
            emb_dim = conv_dim
        elif graph_pooling == "attention":
            self.pool = AttentionalAggregation(
                gate_nn=nn.Sequential(
                    nn.Linear(conv_dim, 2 * conv_dim),
                    nn.BatchNorm1d(2 * conv_dim),
                    nn.ReLU(),
                    nn.Linear(2 * conv_dim, 1),
                )
            )
            emb_dim = conv_dim
        elif graph_pooling == "set2set":
            self.pool = Set2Set(conv_dim, processing_steps=3)
            emb_dim = 2 * conv_dim
        else:
            raise ValueError("Invalid graph pooling type.")

        # Regression-head architecture (multi-layer) derived from repo args:
        # - If mlp_dims is provided: use it as hidden layer dims
        # - Else fallback to a reasonable default
        if self.mlp_dims is None:
            hidden_dims = [2 * emb_dim, emb_dim]  # simple default
        else:
            # accept list/tuple; if user passes int, interpret as single layer
            if isinstance(self.mlp_dims, (list, tuple)):
                hidden_dims = list(self.mlp_dims)
            else:
                hidden_dims = [int(self.mlp_dims)]

        # If mlp_layers is provided and conflicts, we trust mlp_dims.
        # (You can enforce consistency if you want.)

        # 5 independent regression heads (each outputs 1 value)
        self.heads = nn.ModuleList([
            build_mlp(
                in_dim=emb_dim,
                hidden_dims=hidden_dims,
                out_dim=1,
                activation=self.activation,
                dropout=self.drop_ratio,
                use_batchnorm=True,
            )
            for _ in range(self.mlp_heads)
        ])

    def forward(self, data):
        """
        data: torch_geometric.data.Data or Batch with x, edge_index, edge_attr, batch
        returns: [batch_size, 5]
        """
        node_emb = self.gnn(data)                       # [num_nodes_total, conv_dim]
        graph_emb = self.pool(node_emb, data.batch)     # [batch_size, emb_dim]
        graph_emb = F.dropout(graph_emb, self.drop_ratio, training=self.training)

        outs = [head(graph_emb) for head in self.heads]  # list of [batch_size, 1]
        y_hat = torch.cat(outs, dim=1)                   # [batch_size, 5]
        return y_hat


class GNN_IDAC(nn.Module):
    def __init__(self, num_layer=3, drop_ratio=0.5, conv_dim=100, gnn_type='NNConv', JK='last', graph_pooling='mean', neurons_message=None,
                 mlp_layers=None, mlp_dims=None):
        super(GNN_IDAC, self).__init__()
        
        # Initialization
        self.num_layer     = num_layer
        self.drop_ratio    = drop_ratio
        self.conv_dim      = conv_dim
        self.gnn_type      = gnn_type
        self.JK            = JK
        self.graph_pooling = graph_pooling
        self.neurons_message = neurons_message
        self.mlp_layers    = mlp_layers
        
        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        # GNNs
        self.gnn_solvent = GNN_mol(num_layer, drop_ratio, conv_dim, gnn_type, JK, neurons_message)
        self.gnn_solute  = GNN_mol(num_layer, drop_ratio, conv_dim, gnn_type, JK, neurons_message)

        # Whole-graph pooling
        if graph_pooling == "sum":
            self.pool = global_add_pool
        elif graph_pooling == "mean":
            self.pool = global_mean_pool
        elif graph_pooling == "max":
            self.pool = global_max_pool
        elif graph_pooling == "attention":
            self.pool = GlobalAttention(gate_nn=nn.Sequential(nn.Linear(conv_dim, 2*conv_dim), 
                                                                    nn.BatchNorm1d(2*conv_dim), 
                                                                    nn.ReLU(), 
                                                                    nn.Linear(2*conv_dim, 1)))
        elif graph_pooling == "set2set":
            self.pool = Set2Set(conv_dim, processing_steps=3)
        else:
            raise ValueError("Invalid graph pooling type.")

        # Multi-layer perceptron
        self.mlp             = nn.ModuleList()
        self.batch_norms_mlp = nn.ModuleList()
        if graph_pooling == "set2set":
            mlp_layer_1 = 4*self.conv_dim
        else:
            mlp_layer_1 = 2*self.conv_dim
            
        mlp_layer_1 += 1 # Add 1 for temperature feature from solute targets
        mlp_dims_complete = [mlp_layer_1] + mlp_dims
        for layer in range(mlp_layers):
            self.mlp.append(nn.Linear(mlp_dims_complete[layer], mlp_dims_complete[layer+1]))
            self.batch_norms_mlp.append(nn.BatchNorm1d(mlp_dims_complete[layer+1]))
            
    def forward(self, solvent, solute):
        T = solute.y[:, 1].unsqueeze(1)  # Extract temperature from solute targets, shape [batch_size, 1]
        x_solvent = self.gnn_solvent(solvent)   
        x_solvent = self.pool(x_solvent, solvent.batch)
        
        x_solute  = self.gnn_solute(solute)
        x_solute  = self.pool(x_solute, solute.batch)
        
        # x = torch.cat((x_solvent, x_solute), dim=1) # Concatenate solvent and solute embeddings / shape [batch_size, 2*conv_dim]
        x = torch.cat((x_solvent, x_solute, T), dim=1) # Concatenate solvent and solute embeddings and temperature / shape [batch_size, 2*conv_dim + 1]
        embeddings = x.detach().clone().to('cpu').numpy()      # Detach embedding for analysis

        # MLP
        for layer in range(self.mlp_layers):
            x = self.mlp[layer](x)
            # Remove activation function from last layer
            if layer == self.mlp_layers - 1:
                x = x
            else:
                x = self.batch_norms_mlp[layer](x)
                x = F.dropout(F.leaky_relu(x), self.drop_ratio, training=self.training) 
        return x, embeddings