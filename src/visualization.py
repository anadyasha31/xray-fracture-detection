import cv2

def render_nodes(image, nodes):
    img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    for x,y in nodes:
        cv2.circle(img, (x,y), 2, (0,255,0), -1)
    return img


def render_mst(image, nodes, mst):
    img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    for u,v,_ in mst:
        x1,y1 = nodes[u]
        x2,y2 = nodes[v]
        cv2.line(img,(x1,y1),(x2,y2),(255,0,0),1)
    return img


def visualize_result(image, nodes, mst, target_edge, is_fracture):

    img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    for x,y in nodes:
        cv2.circle(img,(x,y),2,(0,255,0),-1)

    # 🔥 FIX: only draw if fracture
    if not is_fracture or target_edge is None:
        return img

    u,v,w = target_edge

    x1,y1 = nodes[u]
    x2,y2 = nodes[v]

    mx,my = (x1+x2)//2,(y1+y2)//2

    cv2.circle(img,(mx,my),30,(0,0,255),2)

    return img