from qa.graph.neo4j_service import Neo4jService


class GraphRetriever:
    def __init__(self):
        self.neo4j_service = Neo4jService()

    def close(self):
        self.neo4j_service.close()

    def search(self, query: str, limit: int = 5):
        query = query.strip()
        if not query:
            return []

        cypher = """
        MATCH (h:Herb)
        WHERE $query CONTAINS h.name OR h.name CONTAINS $query

        OPTIONAL MATCH (h)-[r]->(n)
        RETURN
            h.name AS herb_name,
            h.description AS description,
            collect({
                rel_type: type(r),
                labels: labels(n),
                props: properties(n)
            })[0..30] AS facts
        LIMIT $limit
        """

        return self.neo4j_service.execute_read(
            cypher,
            {
                "query": query,
                "limit": limit
            }
        )

    def search_by_indication(self, query: str, limit: int = 5):
        cypher = """
        MATCH (h:Herb)-[:TREATS]->(i:IndicationItem)
        WHERE $query CONTAINS i.name OR i.name CONTAINS $query
        RETURN
            h.name AS herb_name,
            collect(DISTINCT i.name)[0..10] AS matched_indications
        LIMIT $limit
        """

        return self.neo4j_service.execute_read(
            cypher,
            {
                "query": query,
                "limit": limit
            }
        )

    def build_context(self, graph_results: list):
        if not graph_results:
            return ""

        parts = []

        for index, item in enumerate(graph_results, start=1):
            facts_text = []

            for fact in item.get("facts", []):
                if not fact or not fact.get("props"):
                    continue

                rel_type = fact.get("rel_type", "")
                props = fact.get("props", {})
                name = props.get("name", "")

                if name:
                    facts_text.append(f"- {rel_type}: {name}")

            parts.append(f"""
【图谱资料 {index}】
药材：{item.get("herb_name", "")}
简介：{item.get("description", "")}

结构化关系：
{chr(10).join(facts_text)}
""".strip())

        return "\n\n".join(parts)