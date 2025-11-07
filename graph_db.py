# graph_db.py

from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase
from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD


class GraphRAGRepository:
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self._init_db()

    def close(self) -> None:
        self.driver.close()

    def _init_db(self) -> None:
        """Create constraints and full-text index if they do not exist."""
        cypher_statements = [
            # Unique Document
            """
            CREATE CONSTRAINT doc_id_unique IF NOT EXISTS
            FOR (d:Document)
            REQUIRE d.doc_id IS UNIQUE
            """,
            # Unique Chunk
            """
            CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS
            FOR (c:Chunk)
            REQUIRE c.chunk_id IS UNIQUE
            """,
            # Fulltext index for Chunk.text (Neo4j 5+)
            """
            CREATE FULLTEXT INDEX chunkTextIndex IF NOT EXISTS
            FOR (c:Chunk)
            ON EACH [c.text]
            """
        ]
        with self.driver.session() as session:
            for stmt in cypher_statements:
                session.run(stmt)

    def upsert_document_with_chunks(
        self,
        tenant_id: str,
        doc_id: str,
        title: str,
        file_name: str,
        text_chunks: List[Dict[str, Any]],
    ) -> None:
        """
        Store one Document and its Chunks in the graph.
        text_chunks: list of {chunk_id, text, order, page_number}
        """
        with self.driver.session() as session:
            session.execute_write(
                self._upsert_document_with_chunks_tx,
                tenant_id,
                doc_id,
                title,
                file_name,
                text_chunks,
            )

    @staticmethod
    def _upsert_document_with_chunks_tx(
        tx,
        tenant_id: str,
        doc_id: str,
        title: str,
        file_name: str,
        text_chunks: List[Dict[str, Any]],
    ) -> None:
        # Create Tenant
        tx.run(
            """
            MERGE (t:Tenant {tenant_id: $tenant_id})
            ON CREATE SET t.created_at = datetime()
            """,
            tenant_id=tenant_id,
        )

        # Create / update Document
        tx.run(
            """
            MATCH (t:Tenant {tenant_id: $tenant_id})
            MERGE (d:Document {doc_id: $doc_id})
            ON CREATE SET d.title     = $title,
                          d.file_name = $file_name,
                          d.created_at = datetime()
            ON MATCH SET  d.title     = $title,
                          d.file_name = $file_name,
                          d.updated_at = datetime()
            MERGE (t)-[:OWNS]->(d)
            """,
            tenant_id=tenant_id,
            doc_id=doc_id,
            title=title,
            file_name=file_name,
        )

        # Create / update Chunks
        for chunk in text_chunks:
            tx.run(
                """
                MATCH (d:Document {doc_id: $doc_id})
                MERGE (c:Chunk {chunk_id: $chunk_id})
                ON CREATE SET c.text        = $text,
                              c.order       = $order,
                              c.page_number = $page_number,
                              c.created_at  = datetime()
                ON MATCH SET  c.text        = $text,
                              c.order       = $order,
                              c.page_number = $page_number,
                              c.updated_at  = datetime()
                MERGE (d)-[:HAS_CHUNK]->(c)
                """,
                doc_id=doc_id,
                chunk_id=chunk["chunk_id"],
                text=chunk["text"],
                order=chunk["order"],
                page_number=chunk["page_number"],
            )

    def list_documents(self, tenant_id: str) -> List[Dict[str, Any]]:
        """
        List all documents for a tenant.
        """
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (t:Tenant {tenant_id: $tenant_id})-[:OWNS]->(d:Document)
                RETURN d.doc_id AS doc_id,
                       d.title AS title,
                       d.file_name AS file_name,
                       d.created_at AS created_at
                ORDER BY d.created_at DESC
                """,
                tenant_id=tenant_id,
            )
            return list(result)

    def search_chunks(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 5,
        doc_id_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Similarity-like search using Neo4j fulltext index + tenant filter.
        Returns list of {doc_id, title, chunk_id, page_number, text, score}
        """
        with self.driver.session() as session:
            # Use 'search' instead of 'query' to avoid conflict with session.run()
            params: Dict[str, Any] = {
                "tenant_id": tenant_id,
                "search": query,
                "top_k": top_k,
            }

            if doc_id_filter:
                cypher = """
                CALL db.index.fulltext.queryNodes('chunkTextIndex', $search)
                YIELD node, score
                MATCH (node)<-[:HAS_CHUNK]-(d:Document)<-[:OWNS]-(t:Tenant {tenant_id: $tenant_id})
                WHERE d.doc_id = $doc_id
                RETURN d.doc_id AS doc_id, d.title AS title,
                       node.chunk_id AS chunk_id,
                       node.page_number AS page_number,
                       node.text AS text, score
                ORDER BY score DESC
                LIMIT $top_k
                """
                params["doc_id"] = doc_id_filter
            else:
                cypher = """
                CALL db.index.fulltext.queryNodes('chunkTextIndex', $search)
                YIELD node, score
                MATCH (node)<-[:HAS_CHUNK]-(d:Document)<-[:OWNS]-(t:Tenant {tenant_id: $tenant_id})
                RETURN d.doc_id AS doc_id, d.title AS title,
                       node.chunk_id AS chunk_id,
                       node.page_number AS page_number,
                       node.text AS text, score
                ORDER BY score DESC
                LIMIT $top_k
                """

            result = session.run(cypher, **params)
            return list(result)
