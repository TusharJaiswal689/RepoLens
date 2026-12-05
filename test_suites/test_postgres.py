import psycopg2

with psycopg2.connect(
    host="localhost",
    database="repolens_db",
    user="postgres",
    password="TusharJ7@689"
) as conn:
    with conn.cursor() as cur:
        cur.execute("""
            SELECT current_database(), current_user, extversion
            FROM pg_extension
            WHERE extname = 'vector';
        """)

        print(cur.fetchone())