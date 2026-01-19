import torch
import torch.nn as nn
from torch_geometric.nn import HGTConv, Linear, global_mean_pool

class HeteroGNN(torch.nn.Module):
    def __init__(self, metadata, hidden_dim=64, out_dim=2, num_heads=2):
        super().__init__()

        # metadata = (node_types, edge_types)

        self.conv1 = HGTConv(
            in_channels=-1,
            out_channels=hidden_dim,
            metadata=metadata,
            heads=num_heads
        )

        self.conv2 = HGTConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            metadata=metadata,
            heads=num_heads
        )

        self.conv3 = HGTConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            metadata=metadata,
            heads=num_heads
        )

        self.classifier = Linear(hidden_dim, out_dim)

    def forward(self, x_dict, edge_index_dict, batch_dict):

        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = self.conv2(x_dict, edge_index_dict)
        x_dict = self.conv3(x_dict, edge_index_dict)

        graph_embeddings = []
        for node_type, x in x_dict.items():
            batch = batch_dict[node_type]
            pooled = global_mean_pool(x, batch)
            graph_embeddings.append(pooled)

        graph_embedding = torch.stack(graph_embeddings, dim=0).mean(dim=0)

        out = self.classifier(graph_embedding)
        return out

class HeteroGNN_v2(nn.Module):
    """
    Improvements over the original:
    1) Add LayerNorm + GELU + Dropout after each HGTConv
    2) Add residual connections (for layers where dims match)
    3) Robust graph-level pooling with explicit batch_size alignment
    4) Learnable type-attention to aggregate pooled embeddings across node types
    5) Slightly stronger classifier head
    """
    def __init__(
        self,
        metadata,
        hidden_dim: int = 64,
        out_dim: int = 2,
        num_heads: int = 2,
        dropout: float = 0.2,
        use_type_attention: bool = True,
    ):
        super().__init__()
        self.node_types, self.edge_types = metadata
        self.hidden_dim = hidden_dim
        self.use_type_attention = use_type_attention

        # HGT layers
        self.conv1 = HGTConv(
            in_channels=-1,
            out_channels=hidden_dim,
            metadata=metadata,
            heads=num_heads
        )
        self.conv2 = HGTConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            metadata=metadata,
            heads=num_heads
        )
        self.conv3 = HGTConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            metadata=metadata,
            heads=num_heads
        )

        # Per-type normalization (hetero graphs typically benefit from per-type norms)
        self.norm1 = nn.ModuleDict({t: nn.LayerNorm(hidden_dim) for t in self.node_types})
        self.norm2 = nn.ModuleDict({t: nn.LayerNorm(hidden_dim) for t in self.node_types})
        self.norm3 = nn.ModuleDict({t: nn.LayerNorm(hidden_dim) for t in self.node_types})

        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

        # Type-attention: learn weights across node types per graph
        if self.use_type_attention:
            self.type_score = nn.ModuleDict({
                t: nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1)
                )
                for t in self.node_types
            })

        # Stronger classifier head (still lightweight)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim)
        )

    def _post(self, x_dict, norm_layer: nn.ModuleDict):
        """Apply norm + activation + dropout per node type."""
        out = {}
        for t, x in x_dict.items():
            out[t] = self.drop(self.act(norm_layer[t](x)))
        return out

    def _infer_batch_size(self, batch_dict):
        """Robustly infer B from all node types present."""
        B = 0
        for t, b in batch_dict.items():
            if b.numel() > 0:
                B = max(B, int(b.max().item()) + 1)
        return max(B, 1)

    def forward(self, x_dict, edge_index_dict, batch_dict):
        # Infer batch size for alignment in pooling
        B = self._infer_batch_size(batch_dict)

        # ---- Layer 1 (no residual because input dims may differ per type) ----
        x1 = self.conv1(x_dict, edge_index_dict)    # -> each type: [N_t, hidden_dim]
        x1 = self._post(x1, self.norm1)

        # ---- Layer 2 (residual) ----
        x2_in = x1
        x2 = self.conv2(x2_in, edge_index_dict)
        # residual add + post
        x2 = {t: x2[t] + x2_in[t] for t in x2.keys()}
        x2 = self._post(x2, self.norm2)

        # ---- Layer 3 (residual) ----
        x3_in = x2
        x3 = self.conv3(x3_in, edge_index_dict)
        x3 = {t: x3[t] + x3_in[t] for t in x3.keys()}
        x3 = self._post(x3, self.norm3)

        # ---- Graph-level pooling per node type (aligned to B) ----
        pooled_list = []
        score_list = []

        for t in self.node_types:
            if t not in x3:
                # If a node type is absent entirely, treat as zeros
                pooled = x3_in[next(iter(x3_in))].new_zeros((B, self.hidden_dim))
            else:
                x = x3[t]
                b = batch_dict[t]
                if x.numel() == 0:
                    pooled = x.new_zeros((B, self.hidden_dim))
                else:
                    pooled = global_mean_pool(x, b, size=B)  # force shape [B, hidden_dim]

            pooled_list.append(pooled)

            if self.use_type_attention:
                # score shape: [B, 1]
                score_list.append(self.type_score[t](pooled))

        # ---- Aggregate across node types ----
        if self.use_type_attention:
            # scores: [T, B, 1] -> softmax over T
            scores = torch.stack(score_list, dim=0)                # [T, B, 1]
            alpha = torch.softmax(scores, dim=0)                   # [T, B, 1]
            pooled_stack = torch.stack(pooled_list, dim=0)         # [T, B, H]
            graph_embedding = (alpha * pooled_stack).sum(dim=0)    # [B, H]
        else:
            pooled_stack = torch.stack(pooled_list, dim=0)         # [T, B, H]
            graph_embedding = pooled_stack.mean(dim=0)             # [B, H]

        out = self.classifier(graph_embedding)                     # [B, out_dim]
        return out

class EdgeFreeGNN(nn.Module):

    def __init__(self, in_dim: int = 256, out_dim: int = 3):
        super().__init__()
        self.classifier = nn.Linear(in_dim, out_dim)

    def forward(self, x_dict, edge_index_dict, batch_dict):
        # Ignore edges
        xs, bs = [], []
        for node_type in x_dict.keys():
            x = x_dict[node_type]
            b = batch_dict[node_type]
            if x is None or x.numel() == 0:
                continue
            xs.append(x)
            bs.append(b)

        if len(xs) == 0:
            raise ValueError("No nodes found in x_dict for this batch.")

        x_all = torch.cat(xs, dim=0)          # [N_total, D]
        batch_all = torch.cat(bs, dim=0)      # [N_total]

        graph_emb = global_mean_pool(x_all, batch_all)  # [B, D]
        out = self.classifier(graph_emb)                # [B, 2]
        return out

