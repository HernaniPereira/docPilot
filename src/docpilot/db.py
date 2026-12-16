import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector


def connect():
    load_dotenv()

    conn = psycopg.connect(os.environ["DATABASE_URL"])

    register_vector(conn)
    return conn


def init_schema(conn):
    sql = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
    conn.execute(sql)
    conn.commit()
