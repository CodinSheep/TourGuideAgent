from neomodel.config import get_config
from .graphdb import Location, db

class NavigationUtils:
    
    space_prompt = '''
        用户会提供从数据库中查询出的结构化的路径或地点信息。
        
        规则：
        - 如果是以JSON数组给出的路径信息，你需要给出从起点到目的地的导航指引。
        - 如果是与地点相关的信息，你需要简要地描述这个地点。
        - 如果用户提供的是查询报错信息，你需要回复报错信息原文，并在后面简单梳理报错信息，分析可能的原因。
        
        按照上述要求直接回复，必须简洁、清晰，不要添加任何多余的内容。
    '''
    
    deity_prompt = '''
        你需要匹配用户的需求和神仙的职能，并推荐相关的神仙。
        如果用户的输入与神仙职能无关，直接返回一个JSON空列表 []。
        以JSON列表返回推荐的神仙名称，不要添加任何多余的内容，比如["name_1", "name_2", ...]。
        如果没有任何神仙相关，返回一个空列表 []。
        '''

    alignment_prompt = '''
        你是需要把用户输入的实体名称对齐到候选列表中的标准名称。
        
        输入会包含：
        1) entity_type: 实体类型（location 或 deity）
        2) query: 用户输入的原始名称
        3) candidates: 标准名称候选列表

        规则：
        - 优先语义等价和常见别称（例如“文昌帝君”“文曲星”可能对应“文昌司禄宏仁帝君”）。
        - 若 query 与某候选只是简繁、标点、空格差异，也应视为同一实体。
        - 若无法确定，返回空字符串，不要猜测。

        仅返回 JSON 对象，不要附加任何解释文本。格式严格如下：
        {
            "aligned_name": "候选中的标准名称，若无法确定则为空字符串",
            "reason": "简短理由"
        }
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

    @classmethod
    def format_retrieved_deities(cls, deity_infos: list[dict]) -> str:
        """Render retrieved deity info as markdown blocks."""
        if not deity_infos:
            return ''

        parts: list[str] = []
        for item in deity_infos:
            name = str(item.get('name', '')).strip()
            description = str(item.get('description', '')).strip()
            locations = item.get('location', []) or []
            parts.append(f'## {name}')
            parts.append('')
            if locations:
                if isinstance(locations, list):
                    location_text = '、'.join(str(loc) for loc in locations if str(loc).strip())
                else:
                    location_text = str(locations)
                parts.append(f'- 位置：{location_text}')
            if description:
                parts.append(f'- 简介：{description}')
            parts.append('')
        return '\n'.join(parts).rstrip()