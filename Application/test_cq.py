"""Quick test that CQ queries run against covid_inferred.ttl"""
import sys
from rdflib import ConjunctiveGraph as Graph

g = Graph()
g.parse("ontology/covid_inferred.ttl", format="turtle")
print("Parsed OK, triples:", len(g))

# Load CQs from app
with open("app.py", encoding="utf-8") as f:
    app_src = f.read()

# Extract query 1 (between first """ and next """)
start = app_src.find('"1. Current Health State": """') + len('"1. Current Health State": """')
end = app_src.find('"""', start)
q1 = app_src[start:end].strip()

try:
    r1 = list(g.query(q1))
    print("Query 1 rows:", len(r1))
except Exception as e:
    print("Query 1 ERROR:", e)
    sys.exit(1)

# Query 2
start2 = app_src.find('"2. Full Health State History', start)
start2 = app_src.find('"""', start2) + 3
end2 = app_src.find('"""', start2)
q2 = app_src[start2:end2].strip()

try:
    r2 = list(g.query(q2))
    print("Query 2 rows:", len(r2))
except Exception as e:
    print("Query 2 ERROR:", e)
    sys.exit(1)

print("All CQ tests OK")
