import numpy as np
import pandas as pd
import geopandas as gpd

# 先用knn快速模拟edge
def build_edges_v0(num_nodes):

    if len(coords) == 1:
        return torch.zeros((2, 0), dtype=torch.long)  # 单节点无边

    edges = []

    for i in range(num_nodes):
        candidates = list(range(num_nodes))
        candidates.remove(i)
        j = random.choice(candidates)
        edges.append([i, j])
        edges.append([j, i])

    edges = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return edges

# 先用随机数快速模拟embedding
def build_embeddings_v0(n,size):

    # 1. 生成 geom_index (1 到 N 的序列)
    geom_index = np.arange(1, n + 1)

    # 2. 生成随机 embedding 矩阵 (N 行 x 32 列)
    # 这里的随机数是介于 0 到 1 之间的浮点数
    embedding_matrix = np.random.rand(n, size)

    # 3. 创建 DataFrame
    # 我们将 embedding_matrix 的每一行作为一个列表存储在 'embedding' 列中
    df = pd.DataFrame({
        'geom_index': geom_index,
        'embedding': list(embedding_matrix)
    })

    return df
