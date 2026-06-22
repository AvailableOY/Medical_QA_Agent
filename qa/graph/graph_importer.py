import os
from typing import Dict, List, Any
import json
from qa.graph.neo4j_service import Neo4jService


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GRAPH_DOCS_DIR = os.path.join(BASE_DIR, "data", "graph_docs")


class GraphImporter:
    def __init__(self):
        self.neo4j_service = Neo4jService()

    def close(self):
        self.neo4j_service.close()

    def import_all_graph_docs(self):
        if not os.path.exists(GRAPH_DOCS_DIR):
            raise FileNotFoundError(f"图谱文档目录不存在：{GRAPH_DOCS_DIR}")

        files = [
            filename for filename in os.listdir(GRAPH_DOCS_DIR)
            if filename.endswith(".txt") or filename.endswith(".json")
        ]

        if not files:
            print("没有发现可导入的图谱文档。")
            return

        self._create_constraints()

        total_files = 0

        for filename in files:
            file_path = os.path.join(GRAPH_DOCS_DIR, filename)
            print(f"\n开始导入：{filename}")
            self.import_graph_file(file_path)
            total_files += 1

        print(f"\n全部图谱文档导入完成，共导入 {total_files} 个文件。")

    def _create_constraints(self):
        """
        给常用节点建立唯一约束，避免重复导入时产生重复节点。
        """
        constraints = [
            "CREATE CONSTRAINT herb_node_id IF NOT EXISTS FOR (n:Herb) REQUIRE n.node_id IS UNIQUE",
            "CREATE CONSTRAINT plant_node_id IF NOT EXISTS FOR (n:Plant) REQUIRE n.node_id IS UNIQUE",
            "CREATE CONSTRAINT family_node_id IF NOT EXISTS FOR (n:PlantFamily) REQUIRE n.node_id IS UNIQUE",
            "CREATE CONSTRAINT text_chunk_doc_id IF NOT EXISTS FOR (n:TextChunk) REQUIRE n.doc_id IS UNIQUE",

            "CREATE CONSTRAINT effect_name IF NOT EXISTS FOR (n:Effect) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT indication_item_name IF NOT EXISTS FOR (n:IndicationItem) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT component_name IF NOT EXISTS FOR (n:Component) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT pharmacology_name IF NOT EXISTS FOR (n:PharmacologyItem) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT precaution_item_name IF NOT EXISTS FOR (n:PrecautionItem) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT population_item_name IF NOT EXISTS FOR (n:PopulationItem) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT diet_therapy_name IF NOT EXISTS FOR (n:DietTherapyItem) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT compatibility_name IF NOT EXISTS FOR (n:CompatibilityItem) REQUIRE n.name IS UNIQUE",
        ]

        for cypher in constraints:
            try:
                self.neo4j_service.execute_write(cypher)
            except Exception as e:
                print(f"约束创建跳过或失败：{e}")

    def import_graph_file(self, file_path: str):
        graph_data = self._load_graph_data(file_path)

        nodes = graph_data.get("nodes", [])
        relationships = graph_data.get("relationships", [])
        text_chunk = graph_data.get("text_chunk", {})

        # 1. 导入原始节点
        for node in nodes:
            self._merge_raw_node(node)

        # 2. 导入原始关系
        for relationship in relationships:
            self._merge_raw_relationship(relationship)

        # 3. 导入 TextChunk 原文摘要节点
        if text_chunk:
            self._merge_text_chunk(text_chunk)

        # 4. 自动拆分细粒度节点
        self._import_fine_grained_nodes(nodes)

        print("导入完成。")
    def _load_graph_data(self, file_path: str):
        with open(file_path, "r", encoding="utf-8-sig") as f:
            content = f.read()

        try:
            return json.loads(content)
        except json.JSONDecodeError as original_error:
            json_start_candidates = [
                index for index in (content.find("{"), content.find("["))
                if index != -1
            ]

            if not json_start_candidates:
                raise ValueError(
                    f"图谱文件不是有效 JSON，且未找到 JSON 起始符：{file_path}"
                ) from original_error

            json_start = min(json_start_candidates)

            try:
                return json.loads(content[json_start:])
            except json.JSONDecodeError as cleaned_error:
                raise ValueError(
                    "图谱文件 JSON 解析失败："
                    f"{file_path}，第 {cleaned_error.lineno} 行，"
                    f"第 {cleaned_error.colno} 列：{cleaned_error.msg}"
                ) from cleaned_error

    def _sanitize_properties(self, properties: dict):
        """
        Neo4j 节点属性只能是基础类型或基础类型数组。
        如果遇到 dict / list[dict] 这种复杂结构，就转成 JSON 字符串保存。
        """

        clean_properties = {}

        for key, value in properties.items():
            if value is None:
                continue

            # 基础类型，Neo4j 可以直接存
            if isinstance(value, (str, int, float, bool)):
                clean_properties[key] = value

            # list 类型需要判断里面是不是基础类型
            elif isinstance(value, list):
                if all(isinstance(item, (str, int, float, bool)) for item in value):
                    clean_properties[key] = value
                else:
                    clean_properties[f"{key}_json"] = json.dumps(
                        value,
                        ensure_ascii=False
                    )

            # dict 类型不能直接存，转 JSON 字符串
            elif isinstance(value, dict):
                clean_properties[f"{key}_json"] = json.dumps(
                    value,
                    ensure_ascii=False
                )

            # 其他类型全部转字符串
            else:
                clean_properties[key] = str(value)

        return clean_properties
    def _merge_raw_node(self, node: Dict[str, Any]):
        node_id = node.get("id")
        label = node.get("label")
        properties = node.get("properties", {})

        if not node_id or not label:
            return

        # 关键：清洗复杂属性，避免 Neo4j 不支持 list[dict] / dict
        properties = self._sanitize_properties(properties)

        properties["node_id"] = node_id

        cypher = f"""
        MERGE (n:{label} {{node_id: $node_id}})
        SET n += $properties
        """

        self.neo4j_service.execute_write(
            cypher,
            {
                "node_id": node_id,
                "properties": properties
            }
        )
    def _merge_raw_relationship(self, relationship: Dict[str, Any]):
        start_id = relationship.get("start_id")
        end_id = relationship.get("end_id")
        rel_type = relationship.get("type")
        properties = relationship.get("properties", {})

        if not start_id or not end_id or not rel_type:
            return
        
        properties = self._sanitize_properties(properties)
        
        cypher = f"""
        MATCH (start {{node_id: $start_id}})
        MATCH (end {{node_id: $end_id}})
        MERGE (start)-[r:{rel_type}]->(end)
        SET r += $properties
        """

        self.neo4j_service.execute_write(
            cypher,
            {
                "start_id": start_id,
                "end_id": end_id,
                "properties": properties
            }
        )

    def _merge_text_chunk(self, text_chunk: Dict[str, Any]):
        doc_id = text_chunk.get("doc_id")
        entity_name = text_chunk.get("entity_name")
        chunk_type = text_chunk.get("chunk_type")
        content = text_chunk.get("content")

        if not doc_id or not content:
            return

        cypher = """
        MERGE (c:TextChunk {doc_id: $doc_id})
        SET c.entity_name = $entity_name,
            c.chunk_type = $chunk_type,
            c.content = $content

        WITH c
        MATCH (h:Herb {name: $entity_name})
        MERGE (h)-[:HAS_TEXT_CHUNK]->(c)
        """

        self.neo4j_service.execute_write(
            cypher,
            {
                "doc_id": doc_id,
                "entity_name": entity_name,
                "chunk_type": chunk_type,
                "content": content
            }
        )

    def _import_fine_grained_nodes(self, nodes: List[Dict[str, Any]]):
        """
        根据原始节点里的 items / suitable_for 等字段，自动拆出细粒度节点。
        """

        herb_name = self._find_herb_name(nodes)

        if not herb_name:
            print("未找到 Herb 主实体，跳过细粒度拆分。")
            return

        for node in nodes:
            label = node.get("label")
            properties = node.get("properties", {})

            if label == "Function":
                self._merge_items_to_herb(
                    herb_name=herb_name,
                    items=properties.get("items", []),
                    target_label="Effect",
                    rel_type="HAS_FUNCTION"
                )

            elif label == "Indication":
                self._merge_items_to_herb(
                    herb_name=herb_name,
                    items=properties.get("items", []),
                    target_label="IndicationItem",
                    rel_type="TREATS"
                )

            elif label == "ChemicalComponent":
                self._merge_items_to_herb(
                    herb_name=herb_name,
                    items=properties.get("items", []),
                    target_label="Component",
                    rel_type="CONTAINS_COMPONENT"
                )

            elif label == "PharmacologicalEffect":
                self._merge_items_to_herb(
                    herb_name=herb_name,
                    items=properties.get("items", []),
                    target_label="PharmacologyItem",
                    rel_type="HAS_PHARMACOLOGICAL_EFFECT"
                )

            elif label == "Precaution":
                self._merge_items_to_herb(
                    herb_name=herb_name,
                    items=properties.get("items", []),
                    target_label="PrecautionItem",
                    rel_type="HAS_PRECAUTION"
                )

            elif label == "Population":
                self._merge_population_items(herb_name, properties)

            elif label == "DietTherapy":
                self._merge_diet_therapy_items(herb_name, properties)

            elif label == "Compatibility":
                self._merge_compatibility_items(herb_name, properties)

    def _find_herb_name(self, nodes: List[Dict[str, Any]]):
        for node in nodes:
            if node.get("label") == "Herb":
                return node.get("properties", {}).get("name")
        return None

    def _merge_items_to_herb(
        self,
        herb_name: str,
        items: List[str],
        target_label: str,
        rel_type: str
    ):
        if not items:
            return

        for item in items:
            if not item:
                continue

            item_name = str(item).strip()

            if not item_name:
                continue

            cypher = f"""
            MATCH (h:Herb {{name: $herb_name}})
            MERGE (n:{target_label} {{name: $item_name}})
            MERGE (h)-[r:{rel_type}]->(n)
            """

            self.neo4j_service.execute_write(
                cypher,
                {
                    "herb_name": herb_name,
                    "item_name": item_name
                }
            )

    def _merge_population_items(self, herb_name: str, properties: Dict[str, Any]):
        mapping = {
            "suitable_for": "SUITABLE_FOR",
            "not_suitable_for": "NOT_SUITABLE_FOR",
            "use_with_caution_for": "USE_WITH_CAUTION_FOR"
        }

        for field, rel_type in mapping.items():
            items = properties.get(field, [])

            for item in items:
                item_name = str(item).strip()

                if not item_name:
                    continue

                cypher = f"""
                MATCH (h:Herb {{name: $herb_name}})
                MERGE (p:PopulationItem {{name: $item_name}})
                MERGE (h)-[r:{rel_type}]->(p)
                """

                self.neo4j_service.execute_write(
                    cypher,
                    {
                        "herb_name": herb_name,
                        "item_name": item_name
                    }
                )

    def _merge_diet_therapy_items(self, herb_name: str, properties: Dict[str, Any]):
        items = properties.get("items", [])

        for item in items:
            if not isinstance(item, dict):
                continue

            name = item.get("name")

            if not name:
                continue

            cypher = """
            MATCH (h:Herb {name: $herb_name})
            MERGE (d:DietTherapyItem {name: $name})
            SET d += $properties
            MERGE (h)-[:HAS_DIET_THERAPY]->(d)
            """

            self.neo4j_service.execute_write(
                cypher,
                {
                    "herb_name": herb_name,
                    "name": name,
                    "properties": item
                }
            )

            for material in item.get("materials", []):
                self._merge_diet_material(name, material)

    def _merge_diet_material(self, diet_name: str, material: str):
        material_name = str(material).strip()

        if not material_name:
            return

        cypher = """
        MATCH (d:DietTherapyItem {name: $diet_name})
        MERGE (m:Material {name: $material_name})
        MERGE (d)-[:HAS_MATERIAL]->(m)
        """

        self.neo4j_service.execute_write(
            cypher,
            {
                "diet_name": diet_name,
                "material_name": material_name
            }
        )

    def _merge_compatibility_items(self, herb_name: str, properties: Dict[str, Any]):
        items = properties.get("items", [])

        for item in items:
            if not isinstance(item, dict):
                continue

            pair = item.get("pair")

            if not pair:
                continue

            compatibility_name = f"{herb_name}+{pair}"

            cypher = """
            MATCH (h:Herb {name: $herb_name})
            MERGE (c:CompatibilityItem {name: $compatibility_name})
            SET c.pair = $pair,
                c.effect = $effect,
                c.used_for = $used_for,
                c.source = $source
            MERGE (h)-[:COMPATIBLE_WITH]->(c)
            """

            self.neo4j_service.execute_write(
                cypher,
                {
                    "herb_name": herb_name,
                    "compatibility_name": compatibility_name,
                    "pair": pair,
                    "effect": item.get("effect", ""),
                    "used_for": item.get("used_for", ""),
                    "source": item.get("source", "")
                }
            )


if __name__ == "__main__":
    importer = GraphImporter()

    try:
        importer.import_all_graph_docs()
    finally:
        importer.close()
