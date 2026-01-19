import torch
import random
import numpy as np
import pandas as pd
import geopandas as gpd
from torch_geometric.data import Data, HeteroData
from torch_geometric.loader import DataLoader

from load_graph_info import *
from model import *
from relation import *

'''
    建图
      (1) region:       用于划分graph
      (2) entity:       用于构建graph中的node和edge
      (3) label:        graph的标签
      (4) embedding:    node的属性(通过已有方法获得)
'''

'''
    注意事项
      (1) geom_index从1开始
      (2) Geo2Vec代码里会多生成一行embedding, 需要删掉
'''

def data_creater(path_target,layer_target,path_source,layer_source,embeddings_data = -1):

    gdf_target = gpd.read_file(path_target, layer=layer_target)
    gdf_source = gpd.read_file(path_source, layer=layer_source)
    embedding_index = gdf_target['geom_index']
    embeddings = pd.Series(np.load(embeddings_data)[:-1].tolist(), index=embedding_index)
    labels = gdf_source[['geom_index','label']].copy()

    match_info = match_target_source(gdf_target, gdf_source)
    gdf_target = gdf_target.set_index("geom_index", drop=False)
    labels = labels.set_index("geom_index", drop=False)
    heterodata_list = build_graph_dataset(gdf_target,match_info,embeddings,labels)

    return heterodata_list

def match_target_source(gdf_target,gdf_source,relation='intersects'):

    if relation == "intersects":
        match_info = gpd.sjoin(gdf_target[["geom_index", "geometry"]],
                           gdf_source[["geom_index", "geometry"]],
                           predicate="intersects")
    else:
        match_info = gpd.sjoin(gdf_target[["geom_index", "geometry"]],
                           gdf_source[["geom_index", "geometry"]],
                           predicate="within")

    return match_info[['geom_index_left','geom_index_right']]

def build_region_groups(match_info):
    # joined.columns ["geom_index_left", "geom_index_right"]

    region_groups = (
        match_info.groupby("geom_index_right")["geom_index_left"]
        .apply(list)
        .to_dict()
    )

    return region_groups

def build_graph_for_region(node_list, gdf_target, embeddings, label):

    # 获取所有区域内要素的geom和embedding，并根据geom_type分组
    point_embeddings = []
    point_geoms = []
    polyline_embeddings = []
    polyline_geoms = []
    polygon_embeddings = []
    polygon_geoms = []
    for idx in node_list:
        geom = gdf_target.loc[idx].geometry
        embedding = embeddings.loc[idx]
        if geom.geom_type == 'Point' or geom.geom_type == 'MultiPoint':
            point_embeddings.append(embedding)
            point_geoms.append(geom)
        elif geom.geom_type == 'LineString' or geom.geom_type == 'MultiLineString' or geom.geom_type == 'LinearRing':
            polyline_embeddings.append(embedding)
            polyline_geoms.append(geom)
        else:
            polygon_embeddings.append(embedding)
            polygon_geoms.append(geom)

    # 构建图
    data = HeteroData()

    ## nodes
    if len(point_embeddings) > 0:
        data["point"].x = torch.tensor(np.array(point_embeddings), dtype=torch.float)
    if len(polyline_embeddings) > 0:
        data["polyline"].x = torch.tensor(np.array(polyline_embeddings), dtype=torch.float)
    if len(polygon_embeddings) > 0:
        data["polygon"].x = torch.tensor(np.array(polygon_embeddings), dtype=torch.float)

    ## edges
    edge_types = [
        ('polyline', 'near', 'polyline'),
    ]

    for relation in edge_types:

        if relation[0] == 'point':
            geoms_1 = point_geoms
        elif relation[0] == 'polyline':
            geoms_1 = polyline_geoms
        elif relation[0] == 'polygon':
            geoms_1 = polygon_geoms

        if relation[2] == 'point':
            geoms_2 = point_geoms
        elif relation[2] == 'polyline':
            geoms_2 = polyline_geoms
        elif relation[2] == 'polygon':
            geoms_2 = polygon_geoms

        check_repeat = True if relation[0] == relation[2] else False

        relation_func = relation_func_dict[relation[1]]

        edges = []
        for i in range(len(geoms_1)):
            for j in range(len(geoms_2)):
                if check_repeat and i == j:
                    continue
                if relation_func(geoms_1[i],geoms_2[j]):
                    edges.append([i,j])

        data[relation].edge_index = torch.tensor(
            np.array(edges),
            dtype=torch.long
        ).T.contiguous()


    ## label
    data.y = torch.tensor([label],dtype=torch.long)

    return data

def build_graph_dataset(gdf_target, match_info, embeddings, labels):

    region_groups = build_region_groups(match_info)
    data_list = []

    for geom_index_source, node_list in region_groups.items():

        # no node in the current region
        if len(node_list) <= 1:
            continue

        label = labels.loc[geom_index_source].label
        graph = build_graph_for_region(node_list, gdf_target, embeddings, label)
        data_list.append(graph)

    return data_list

def main():

    path_entities = r'./data/entities_hydro.gpkg'
    layer_entities = 'entities_hydro'
    path_regions = r'./data/regions_hydro.gpkg'
    layer_regions = 'regions_hydro'
    embedding_path = r'./data/entities_hydro_shp.npy'

    data_list = data_creater(
        path_entities,
        layer_entities,
        path_regions,
        layer_regions,
        embedding_path
    )

    example_data = data_list[0]
    metadata = example_data.metadata()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print()
    print('running on:',device)
    print()
    train_loader = DataLoader(data_list, batch_size=4, shuffle=True)
    # model = HeteroGNN(metadata, out_dim=3).to(device)
    model = EdgeFreeGNN(out_dim=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    losses = []
    for epoch in range(500):
        model.train()
        total_loss = 0

        for batch in train_loader:
            batch = batch.to(device)

            # HeteroData 的输入格式
            out = model(batch.x_dict, batch.edge_index_dict, batch.batch_dict)
            loss = criterion(out, batch.y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        
        losses.append(total_loss)
        
        if epoch%5 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss:.4f}")
        
    np.save('v0.npy',np.array(losses))


if __name__ == '__main__':
    main()


