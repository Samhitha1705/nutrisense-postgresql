import psycopg2

conn = psycopg2.connect(
    dbname="nutrisense",   # <-- use the actual DB name
    user="postgres",       # or your PG username
    password="root", 
    host="localhost",
    port="5432"
)

cursor = conn.cursor()