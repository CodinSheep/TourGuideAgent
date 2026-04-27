
import json
from pathlib import Path

from pprint import pprint as pp
from neomodel.config import get_config
config = get_config()
config.database_url = 'bolt://neo4j:clearlove.7@localhost:7687'
from neomodel.sync_.database import db
from neomodel.sync_.node import StructuredNode
from neomodel.sync_.relationship import StructuredRel
from neomodel.properties import StringProperty, IntegerProperty
from neomodel.sync_.relationship_manager import RelationshipTo, RelationshipFrom, Relationship

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / 'mem' / 'data'

class DirectedPath(StructuredRel):
    """
    描述两个地点之间的移动路径
    """
    # 方向: North, South, East, West, Up, Down ...
    direction = StringProperty(default="")
    # 动作描述: Walk straight, Turn left, Climb stairs
    action = StringProperty(default="")
    
class Location(StructuredNode):
    """
    空间位置节点
    """
    name = StringProperty(unique_index=True, required=True)
    floor = IntegerProperty(default=1)
    description = StringProperty()

    # --- 1. 层级结构 (Hierarchy) ---
    # 向下：包含子区域 (例如：右庑 -> 财神殿)
    contains = RelationshipTo('Location', 'CONTAINS')
    # 向上：属于哪个区域 (反向查询，自动映射 CONTAINS 的来源)
    belongs_to = RelationshipFrom('Location', 'CONTAINS')

    # --- 2. 物理导航 (Navigation) ---
    # 使用 'CONNECTED_TO' 表示物理上相通，可互相走动
    # Neomodel 的 Relationship 允许定义无方向语义，但在图数据库底层依然是有向的
    # 为了寻路算法方便，我们通常在逻辑上建立双向边，或者在查询时忽略方向
    connected_to = Relationship('Location', 'CONNECTED_TO', model=DirectedPath)

    # --- 3. 垂直关系 (Vertical) ---
    above = RelationshipTo('Location', 'ABOVE')
    below = RelationshipFrom('Location', 'ABOVE')

    # --- 4. 语义关系 (Semantic) ---
    # 地点供奉神祇（例如：财神殿 -> 财神）
    worships = RelationshipTo('Deity', 'WORSHIPS')

class Deity(StructuredNode):
    """
    神祇节点
    """
    name = StringProperty(unique_index=True, required=True)
    tag = StringProperty(default="")
    description = StringProperty(default="")

    worshiped_by = RelationshipFrom('Location', 'WORSHIPS')

def create_location(name, floor=1, desc=""):
    # 先查询再创建，避免重复并兼容当前类型检查
    node = Location.nodes.get_or_none(name=name)
    if node is not None:
        return node
    return Location(name=name, floor=floor, description=desc).save()

def create_deity(name, tag="", description=""):
    node = Deity.nodes.get_or_none(name=name)
    if node is not None:
        # 同名神祇已存在时，补齐缺失字段，避免全量清库才能更新文案。
        changed = False
        if tag and not node.tag:
            node.tag = tag
            changed = True
        if description and not node.description:
            node.description = description
            changed = True
        if changed:
            node.save()
        return node
    return Deity(name=name, tag=tag, description=description).save()

def connect_worship(location, deity):
    if not location.worships.is_connected(deity):
        location.worships.connect(deity)

def connect_two_way(loc1, loc2, direct_1to2="", direct_2to1="", act_1to2="walk", act_2to1="walk"):
    """
    建立双向物理连接，表示两地之间可以自由往返
    """
    loc1.connected_to.connect(loc2, {"direction": direct_1to2, "action": act_1to2})
    loc2.connected_to.connect(loc1, {"direction": direct_2to1, "action": act_2to1})

def load_deity():
    data_path = DATA_DIR / "deity.json"
    with data_path.open(encoding="utf-8") as handle:
        return json.load(handle)

def format_tags(tags):
    if not tags:
        return ""
    return "、".join(tags)
    
def build_graph():
    # 1. 清理旧数据
    db.cypher_query("MATCH (n) DETACH DELETE n")
    print("Database cleared.")
    print("Building Topology...")

    # ==========================================
    # 1. 中轴线节点
    # ==========================================
    major_line = create_location("中轴线区域")

    # 定义中轴线位置列表
    axis_locations = [
        {"name": "入口", "desc": "南门入口", "floor": 1},
        {"name": "门楼", "floor": 1},
        {"name": "前院", "desc": "敬香处，门楼与东岳殿之间", "floor": 1},
        {"name": "东岳殿", "floor": 1},
        {"name": "中庭", "desc": "东岳殿与三清殿之间", "floor": 1},
        {"name": "三清殿", "floor": 1},
        {"name": "后院", "desc": "三清殿与玉皇殿之间", "floor": 1},
        {"name": "玉皇殿", "floor": 1},
        {"name": "图书馆", "floor": 2},
        {"name": "藏经阁", "floor": 3},
        {"name": "老君堂", "floor": 4},
    ]

    # 创建位置并添加到中轴线区域
    axis_nodes = []
    for loc in axis_locations:
        node = create_location(loc["name"], floor=loc.get("floor", 1), desc=loc.get("desc", ""))
        major_line.contains.connect(node)
        axis_nodes.append(node)

    # 解包节点
    entrance, zhong_gu, gate_courtyard, dongyue_main, midyard, sanqing_main, backyard, rear_1f, rear_2f, rear_3f, rear_4f = axis_nodes

    # --- 构建中轴线连接 (双向物理路径) ---
    # 水平连接：从入口到玉皇殿，方向均为 north-south
    for i in range(len(axis_nodes) - 4):  # 排除最后三个垂直节点
        connect_two_way(axis_nodes[i], axis_nodes[i+1], "north", "south")

    # 垂直连接
    connect_two_way(rear_1f, rear_2f, "above", "below", "upstairs", "downstairs")
    connect_two_way(rear_2f, rear_3f, "above", "below", "upstairs", "downstairs")
    connect_two_way(rear_3f, rear_4f, "above", "below", "upstairs", "downstairs")
    rear_1f.above.connect(rear_2f)
    rear_2f.above.connect(rear_3f)
    rear_3f.above.connect(rear_4f)

    # ==========================================
    # 2. 左右庑区域
    # ==========================================
    def build_wing(hall_names, level):
        previous_hall = None
        loc_list = []
        for name in hall_names:
            hall = create_location(name, floor=level)
            loc_list.append(hall)
            if previous_hall:
                connect_two_way(previous_hall, hall, "south", "north")
            previous_hall = hall
        return loc_list
    
    right_stairs = create_location("西侧楼梯")
    beilang = create_location("碑廊")
    right_halls_1f = ["吕祖殿", "真武殿", "关帝殿", "救苦殿", "龙王殿", "车神殿", "财神殿", "地司殿（西）", "十王殿（西）"]
    right_halls_1f = build_wing(right_halls_1f, level=1)
    connect_two_way(right_stairs, right_halls_1f[-1], "north", "south")
    connect_two_way(beilang, right_halls_1f[0], "south", "north")
    
    left_stairs = create_location("东侧楼梯")
    wc = create_location("卫生间")
    left_halls_1f  = ["文昌殿", "城隍殿", "月老殿", "天妃殿", "祖师殿", "鲁班殿", "慈航殿", "地司殿（东）", "十王殿（东）"]
    left_halls_1f = build_wing(left_halls_1f, level=1)
    connect_two_way(left_stairs, left_halls_1f[-1], "north", "south")
    connect_two_way(wc, left_halls_1f[0], "south", "north")
    
    # 连接中轴和两侧
    connect_two_way(gate_courtyard, right_stairs, "west", "east")
    connect_two_way(gate_courtyard, right_halls_1f[-1], "west", "east")
    connect_two_way(gate_courtyard, left_stairs, "east", "west")
    connect_two_way(gate_courtyard, left_halls_1f[-1], "east", "west")
    
    for i in range(3, 6):
        connect_two_way(midyard, right_halls_1f[-i], "west", "east")
        connect_two_way(midyard, left_halls_1f[-i], "east", "west")
    
    for i in range(2):
        connect_two_way(backyard, right_halls_1f[i], "west", "east")
        connect_two_way(backyard, left_halls_1f[i], "east", "west")
    
    # 二楼殿堂
    right_halls_2f = ["药王殿", "延生堂", "三官殿"]
    right_halls_2f = build_wing(right_halls_2f, level=2)
    connect_two_way(right_stairs, right_halls_2f[-1], "above", "below", "upstairs", "downstairs")
    
    left_halls_2f  = ["元辰殿", "相公殿"]
    left_halls_2f = build_wing(left_halls_2f, level=2)
    connect_two_way(left_stairs, left_halls_2f[-1], "above", "below", "upstairs", "downstairs")

    # 区域包含关系
    right_wing_1f = create_location("右庑一楼", desc="中轴线西侧一楼区域")
    for loc in right_halls_1f:
        right_wing_1f.contains.connect(loc)
    right_wing_2f = create_location("右庑二楼", desc="中轴线西侧二楼区域", floor=2)
    for loc in right_halls_2f:
        right_wing_2f.contains.connect(loc)
    right_wing_1f.above.connect(right_wing_2f)
    
    left_wing_1f = create_location("左庑一楼", desc="中轴线东侧一楼区域")
    for loc in left_halls_1f:
        left_wing_1f.contains.connect(loc)
    left_wing_2f = create_location("左庑二楼", desc="中轴线东侧二楼区域", floor=2)
    for loc in left_halls_2f:
        left_wing_2f.contains.connect(loc)
    left_wing_1f.above.connect(left_wing_2f)

    # ==========================================
    # 3. 殿堂与神祇关系（供奉）
    # ==========================================
    for deity_entry in load_deity():
        hall = Location.nodes.get_or_none(name=deity_entry.get("location", ""))
        if hall is None:
            continue
        deity = create_deity(
            name=deity_entry["name"],
            tag=format_tags(deity_entry.get("tag", [])),
            description=deity_entry.get("description", "")
        )
        connect_worship(hall, deity)
    
    print("Topology modeling complete.")
    
def main():
    build_graph()
    print("Graph database initialized with temple topology and deities.")
    
if __name__ == "__main__":
    main()