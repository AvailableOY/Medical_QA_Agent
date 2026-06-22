from qa.graph.neo4j_service import Neo4jService

neo4j_service = Neo4jService()

try:
    message = neo4j_service.test_connection()
    print(message)
finally:
    neo4j_service.close()