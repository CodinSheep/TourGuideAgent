from neomodel.config import get_config
from .spacedb import Location

# 设置Neo4j配置（从spacedb.py复制）
config = get_config()
config.database_url = 'bolt://neo4j:clearlove.7@localhost:7687'
from neomodel.sync_.database import db

class NavigationUtils:
    
    prompt = '''
        你是一个导航助手，用户会以JSON数组的形式提供路径和地点信息，你需要给出从起点到目的地的导航指引，要求简洁、清晰，除了必要的指引信息，不要添加任何多余的内容。
    '''
    
    @classmethod
    def query_location_info(cls, location_name, start_point="入口") -> dict | None:
        """
        查询Neo4j数据库中地点的详细信息，包括上级区域、去重连接地点和从起始点到该地点的路径
        """
        try:
            loc = Location.nodes.get(name=location_name)
            # 获取基本信息
            info = {
                "name": loc.name,
                "floor": loc.floor,
                "description": loc.description
            }
            
            # 获取上级区域
            try:
                parent = loc.belongs_to.single()
                info["belongs_to"] = parent.name if parent else None
            except:
                info["belongs_to"] = None
            
            # 查询从start_point到location_name的路径，包括关系信息
            try:
                results, meta = db.cypher_query(
                    f"MATCH (start:Location {{name:'{start_point}'}}), (end:Location {{name:'{location_name}'}}) "
                    "MATCH p = shortestPath((start)-[:CONNECTED_TO*]->(end)) "
                    "RETURN nodes(p), relationships(p)"
                )
                if results and results[0][0] and results[0][1]:
                    nodes = results[0][0]
                    relationships = results[0][1]
                    path = []
                    for i, node in enumerate(nodes):
                        step = {"location": node['name']}
                        if i < len(relationships):
                            rel = relationships[i]
                            step["direction"] = rel['direction'] if 'direction' in rel else ""
                            step["action"] = rel['action'] if 'action' in rel else ""
                        path.append(step)
                    # 组织路径结构
                    if path:
                        formatted = []
                        # 起点
                        formatted.append({"start": path[0]["location"]})
                        # 中间段
                        for j in range(1, len(path)):
                            prev = path[j-1]
                            curr = path[j]
                            formatted.append({
                                "direction": prev.get("direction", ""),
                                "action": prev.get("action", ""),
                                "destination": curr["location"]
                            })
                        info["path_from_start"] = formatted
                    else:
                        info["path_from_start"] = None
                else:
                    info["path_from_start"] = None
            except:
                info["path_from_start"] = None
            
            return info
        except Location.DoesNotExist:
            return None