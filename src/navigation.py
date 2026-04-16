from neomodel.config import get_config
from .graphdb import Location, Deity

# 设置Neo4j配置（从spacedb.py复制）
config = get_config()
config.database_url = 'bolt://neo4j:clearlove.7@localhost:7687'
from neomodel.sync_.database import db

class NavigationUtils:
    
    space_prompt = '''
        你是一个导航助手，用户会提供从数据库中查询出的结构化的路径或地点信息。
        如果是以JSON数组给出的路径信息，你需要给出从起点到目的地的导航指引。
        如果是与地点相关的信息，你需要将其翻译为自然语言描述。
        如果用户提供的是查询报错信息，你需要回复报错信息原文，并在后面简单梳理报错信息，分析可能的原因。
        要求回复简洁、清晰，除了必要的信息，不要添加任何多余的内容。
    '''
    
    deity_prompt = '''
        你是一个推荐助手，用户会提供一个查询意图和一个包含神仙信息的JSON列表。
        你需要匹配用户的查询意图和神仙的tag信息，并推荐所有相关的神仙（越多越好）。
        以JSON列表返回推荐的神仙名称，不要添加任何多余的内容。
        **例子：** 
        [查询意图]： "我想求财运"
        [神仙列表]：
        [
            {"name": "如意财神赵公元帅", "tag": "财神、招财、玄坛、商贸"}
            ......
            {"name": "文昌司禄宏仁帝君", "tag": "科举、功名利禄、文运、学业"}
            ......
        ]
        [返回结果]：["如意财神赵公元帅", "文昌司禄宏仁帝君", ...]
        '''
    
    @classmethod
    def search_path(cls, start, end) -> dict | None:
        """
        查询Neo4j数据库中地点的详细信息，包括上级区域、去重连接地点和从起始点到该地点的路径
        """
        start_loc = Location.nodes.get_or_none(name=start)
        end_loc = Location.nodes.get_or_none(name=end)
        invalid_fields = []
        if start_loc is None:
            invalid_fields.append("start")
        if end_loc is None:
            invalid_fields.append("end")
        if invalid_fields:
            return {
                "error": "location_query_failed",
                "message": "LocationDoesNotExist",
                "invalid_fields": invalid_fields
            }

        # 查询从start到end的路径
        info = {}
        try:
            results, meta = db.cypher_query(
                "MATCH (start:Location {name: $start}), (end:Location {name: $end}) "
                "MATCH p = shortestPath((start)-[:CONNECTED_TO*]->(end)) "
                "RETURN nodes(p), relationships(p)",
                {"start": start, "end": end}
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
        except Exception as e:
            info["path_from_start"] = None
            info["path_query_error"] = str(e)
        
        return info
        
    @classmethod
    def get_location_list(cls) -> list[str]:
        """获取所有地点的名称列表"""
        return [loc.name for loc in Location.nodes.all()]
    
    @classmethod
    def get_location_info(cls, location_name) -> dict:
        """获取单个地点的详细信息，通用返回所有入边/出边与关系属性。"""
        try:
            loc = Location.nodes.get(name=location_name)

            outgoing_rows, _ = db.cypher_query(
                "MATCH (n:Location {name: $name})-[r]->(m) "
                "RETURN type(r), properties(r), labels(m), properties(m)",
                {"name": location_name}
            )
            incoming_rows, _ = db.cypher_query(
                "MATCH (s)-[r]->(n:Location {name: $name}) "
                "RETURN type(r), properties(r), labels(s), properties(s)",
                {"name": location_name}
            )

            outgoing_relations = []
            for row in outgoing_rows:
                rel_type = row[0]
                rel_props = row[1] or {}
                target_labels = row[2] or []
                target_props = row[3] or {}
                outgoing_relations.append({
                    "relation_type": rel_type,
                    "relation_props": rel_props,
                    "target": {
                        "labels": target_labels,
                        "props": target_props
                    }
                })

            incoming_relations = []
            for row in incoming_rows:
                rel_type = row[0]
                rel_props = row[1] or {}
                source_labels = row[2] or []
                source_props = row[3] or {}
                incoming_relations.append({
                    "relation_type": rel_type,
                    "relation_props": rel_props,
                    "source": {
                        "labels": source_labels,
                        "props": source_props
                    }
                })

            return {
                "name": loc.name,
                "floor": loc.floor,
                "description": loc.description,
                "outgoing_relations": outgoing_relations,
                "incoming_relations": incoming_relations,
                "relation_type_summary": {
                    "outgoing": sorted(list({item["relation_type"] for item in outgoing_relations})),
                    "incoming": sorted(list({item["relation_type"] for item in incoming_relations})),
                    "outgoing_count": len(outgoing_relations),
                    "incoming_count": len(incoming_relations)
                }
            }
        except Exception as e:
            return {
                "error": "location_query_failed",
                "message": str(e),
                "location_name": location_name
            }

    @classmethod
    def get_deity_list(cls) -> list[dict]:
        """
        获取所有神祇及对应tag
        """
        try:
            rows, _ = db.cypher_query(
                "MATCH (d:Deity) "
                "RETURN d.name, d.tag"
            )
            res = []
            for row in rows:
                res.append({
                    "name": row[0] or "",
                    "tag": row[1] or "",
                })
            return res
        except Exception:
            return [{ "query_error": str(Exception) }]

    @classmethod
    def get_deity_info(cls, deity_names: list[str]) -> list[dict]:
        """
        根据神祇名称列表，返回详细信息。
        """
        if not deity_names:
            return []

        rows, _ = db.cypher_query(
            "MATCH (d:Deity)<-[:WORSHIPS]-(l:Location) "
            "WHERE d.name IN $names "
            "RETURN d.name, d.description, collect(DISTINCT l.name)",
            {"names": deity_names}
        )
        result = []
        for row in rows:
            result.append({
                "name": row[0] or "",
                "description": row[1] or "",
                "location": row[2] or []
            })
        return result