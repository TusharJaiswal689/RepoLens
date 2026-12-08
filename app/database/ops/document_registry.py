from contextlib import closing

from app.core.dependency import Dependencies


class DocumentRegistry:

    @staticmethod
    def get_hash(logical_doc_id: str) -> str | None:
        with closing(Dependencies.get_db_connection()) as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT file_hash
                    FROM document_registry
                    WHERE logical_doc_id = %s
                    """,
                    (logical_doc_id,)
                )

                result = cursor.fetchone()

                return result[0] if result else None

    @staticmethod
    def save_hash(logical_doc_id: str, file_hash: str):
        with closing(Dependencies.get_db_connection()) as conn:
            with conn:
                with conn.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO document_registry (
                            logical_doc_id,
                            file_hash
                        )
                        VALUES (%s, %s)
                        ON CONFLICT (logical_doc_id)
                        DO UPDATE SET
                            file_hash = EXCLUDED.file_hash,
                            updated_at = CURRENT_TIMESTAMP
                        """,
                        (logical_doc_id, file_hash)
                    )

    @staticmethod
    def delete(logical_doc_id: str):
        with closing(Dependencies.get_db_connection()) as conn:
            with conn:
                with conn.cursor() as cursor:
                    cursor.execute(
                        """
                        DELETE FROM document_registry
                        WHERE logical_doc_id = %s
                        """,
                        (logical_doc_id,)
                    )