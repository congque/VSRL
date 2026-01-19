import shapely

def near_func(geom1,geom2,thres=50):

    if geom1.distance(geom2) <= thres:
        return True

    return False


def intersect_func(geom1, geom2):

    if geom1.intersects(geom2):
        return True

    return False

def relate_func(geom1, geom2):

    return False

node_type = [
    'point',
    'polyline',
    'polygon'
]

edge_type_dict = [

    ['point','near','point'],
    ['polyline','near','polyline'],
    ['polygon','near','polygon'],

    ['point', 'near', 'polygon'], ['polygon', 'near', 'point'],
    ['point', 'near', 'polyline'], ['polyline', 'near', 'point'],
    ['polyline', 'near', 'polygon'], ['polygon', 'near', 'polyline'],

    ['polyline', 'intersect', 'polyline'],
    ['polygon', 'intersect', 'polygon'],

    ['point', 'intersect', 'polygon'], ['polygon', 'intersect', 'point'],
    ['point', 'intersect', 'polyline'], ['polyline', 'intersect', 'point'],
    ['polyline', 'intersect', 'polygon'], ['polygon', 'intersect', 'polyline'],

    ['point','relate','point'],
    ['polyline','relate','polyline'],
    ['polygon','relate','polygon'],

    ['point', 'relate', 'polygon'], ['polygon', 'relate', 'point'],
    ['point', 'relate', 'polyline'], ['polyline', 'relate', 'point'],
    ['polyline', 'relate', 'polygon'], ['polygon', 'relate', 'polyline'],

]

relation_func_dict = {
    'near':near_func,
    'intersect':intersect_func,
    'relate':relate_func
}