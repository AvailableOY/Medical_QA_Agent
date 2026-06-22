import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()


class Neo4jService:
    def __init__(self):
        self.uri = os.getenv("NEO4J_URI")
        self.username = os.getenv("NEO4J_USERNAME")
        self.password = os.getenv("NEO4J_PASSWORD")
        self.database = os.getenv("NEO4J_DATABASE")

        if not self.uri:
            raise ValueError("NEO4J_URI 未配置，请检查 .env 文件。")

        if not self.username:
            raise ValueError("NEO4J_USERNAME 未配置，请检查 .env 文件。")

        if not self.password:
            raise ValueError("NEO4J_PASSWORD 未配置，请检查 .env 文件。")

        self.driver = GraphDatabase.driver(
            self.uri,
            auth=(self.username, self.password)
        )

    def close(self):
        if self.driver:
            self.driver.close()

    def test_connection(self):
        if self.database:
            with self.driver.session(database=self.database) as session:
                result = session.run("RETURN 'Neo4j 连接成功' AS message")
                record = result.single()
                return record["message"]

        with self.driver.session() as session:
            result = session.run("RETURN 'Neo4j 连接成功' AS message")
            record = result.single()
            return record["message"]

    def execute_read(self, cypher: str, parameters: dict = None):
        parameters = parameters or {}

        if self.database:
            with self.driver.session(database=self.database) as session:
                return session.execute_read(
                    lambda tx: [record.data() for record in tx.run(cypher, parameters)]
                )

        with self.driver.session() as session:
            return session.execute_read(
                lambda tx: [record.data() for record in tx.run(cypher, parameters)]
            )
    def execute_write(self, cypher: str, parameters: dict = None):
        parameters = parameters or {}

        if self.database:
            with self.driver.session(database=self.database) as session:
                return session.execute_write(
                    lambda tx: [record.data() for record in tx.run(cypher, parameters)]
                )

        with self.driver.session() as session:
            return session.execute_write(
                lambda tx: [record.data() for record in tx.run(cypher, parameters)]
            )