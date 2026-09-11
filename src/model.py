# File: src/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F  # ---> QUAN TRỌNG: Thêm import này
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax

class TypeSpecificProjection(nn.Module):
    def __init__(self, num_types, in_dim, hidden_dim):
        super().__init__()
        self.projections = nn.ModuleList([
            nn.Linear(in_dim, hidden_dim) for _ in range(num_types)
        ])

    def forward(self, x, type_ids):
        out = torch.zeros(x.size(0), self.projections[0].out_features, device=x.device)
        if type_ids.dim() > 1: type_ids = type_ids.squeeze(-1)
        for t in range(len(self.projections)):
            mask = (type_ids == t)
            if mask.any(): out[mask] = self.projections[t](x[mask])
        return out

# ---> BẢN VÁ 1: COMPOSITIONAL ATTENTION (Khớp 100% với file LaTeX) <---
class RelationalHeteroGATLayer(MessagePassing):
    def __init__(self, hidden_dim, num_node_types, num_edge_types=2, num_heads=8):
        super().__init__(aggr='add', node_dim=0)
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.W_s = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_edge_types)])
        self.W_d = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_edge_types)])

        # Tách thành 3 Embeddings để chia sẻ tham số (chống Overfitting)
        self.attn_src = nn.Parameter(torch.randn(num_node_types, num_heads, 2 * self.head_dim))
        self.attn_dst = nn.Parameter(torch.randn(num_node_types, num_heads, 2 * self.head_dim))
        self.attn_rel = nn.Parameter(torch.randn(num_edge_types, num_heads, 2 * self.head_dim))

        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        nn.init.xavier_uniform_(self.attn_rel)

        self.num_node_types = num_node_types
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x, edge_index, edge_type, type_ids):
        if type_ids.dim() == 1: type_ids = type_ids.view(-1, 1)
        return self.propagate(edge_index, x=x, type_ids=type_ids, edge_type=edge_type)

    def message(self, x_i, x_j, type_ids_i, type_ids_j, edge_type, index):
        x_j_transformed = torch.zeros_like(x_j)
        x_i_transformed = torch.zeros_like(x_i)

        for e_t in range(len(self.W_s)):
            mask = (edge_type == e_t)
            if mask.any():
                x_j_transformed[mask] = self.W_s[e_t](x_j[mask])
                x_i_transformed[mask] = self.W_d[e_t](x_i[mask])

        # Split each 256-D endpoint into M head-specific chunks first, then
        # concatenate the matching destination/source chunks.  Concatenating
        # endpoints before reshape interleaves endpoints across heads.
        x_i_heads = x_i_transformed.view(-1, self.num_heads, self.head_dim)
        x_j_heads = x_j_transformed.view(-1, self.num_heads, self.head_dim)
        x_cat = torch.cat([x_i_heads, x_j_heads], dim=-1)

        t_dst = type_ids_i.squeeze(-1)
        t_src = type_ids_j.squeeze(-1)

        # Tính toán Composite Attention (Cộng Vector)
        a_src = self.attn_src[t_src]
        a_dst = self.attn_dst[t_dst]
        a_rel = self.attn_rel[edge_type]
        a_vec = a_src + a_dst + a_rel

        alpha = (x_cat * a_vec).sum(dim=-1)
        alpha = self.leaky_relu(alpha)
        alpha = softmax(alpha, index)

        return (x_j_heads * alpha.unsqueeze(-1)).view(-1, self.num_heads * self.head_dim)

class HierarchicalReadout(nn.Module):
    def __init__(self, hidden_dim, num_types):
        super().__init__()
        self.num_types = num_types
        self.query_vectors = nn.Parameter(torch.randn(num_types, hidden_dim))
        self.importance = nn.Linear(hidden_dim, 1)

    def forward(self, x, type_ids, batch):
        if type_ids.dim() > 1: type_ids = type_ids.squeeze(-1)
        batch_size = int(batch.max().item()) + 1
        node_queries = self.query_vectors[type_ids]
        scores = (x * node_queries).sum(dim=-1)
        group_idx = batch * self.num_types + type_ids
        attn = softmax(scores, group_idx)
        weighted_x = x * attn.unsqueeze(-1)
        type_reps_flat = torch.zeros(batch_size * self.num_types, x.size(-1), device=x.device)
        type_reps_flat.scatter_add_(0, group_idx.unsqueeze(-1).expand(-1, x.size(-1)), weighted_x)
        type_reps = type_reps_flat.view(batch_size, self.num_types, -1)
        type_scores = self.importance(type_reps).squeeze(-1)
        type_weights = torch.softmax(type_scores, dim=1)
        return (type_reps * type_weights.unsqueeze(-1)).sum(dim=1)

# ---> BẢN VÁ 2: KIẾN TRÚC TỔNG CÓ RESIDUAL, NORM, ACTIVATION <---
class SemByteModel(nn.Module):
    def __init__(self, in_dim=89, hidden_dim=256, num_types=9,
                 num_heads=8, num_layers=3, num_classes=4, dropout=0.3):
        super().__init__()
        self.dropout = dropout
        self.projection = TypeSpecificProjection(num_types, in_dim, hidden_dim)

        self.gat_layers = nn.ModuleList([
            RelationalHeteroGATLayer(hidden_dim, num_types, num_edge_types=2, num_heads=num_heads)
            for _ in range(num_layers)
        ])

        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])

        self.readout = HierarchicalReadout(hidden_dim, num_types)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x, edge_index, edge_type, type_ids, batch):
        x = self.projection(x, type_ids)
        
        for i, layer in enumerate(self.gat_layers):
            x_residual = x
            
            # Message Passing
            x = layer(x, edge_index, edge_type, type_ids)
            # Phi tuyến tính (Phá vỡ Linear Collapse)
            x = F.elu(x)
            # Chuẩn hóa (Chống nổ Gradient)
            x = self.norms[i](x)
            # Dropout (Chống Overfitting)
            x = F.dropout(x, p=self.dropout, training=self.training)
            # Skip Connection (Chống Oversmoothing)
            x = x + x_residual

        graph_rep = self.readout(x, type_ids, batch)
        return self.classifier(graph_rep)
