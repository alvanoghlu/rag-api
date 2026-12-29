import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from search import search

questions = [
    "How can an employee find a document in the Northstar internal portal?",
    "Who should employees contact about payroll errors?",
    "When is salary normally paid if the scheduled payday falls on a public holiday?",
]

for question in questions:
    print("\n" + "=" * 90)
    print(f"QUESTION: {question}")
    print("=" * 90)

    results = search(question, limit=10, user_id=1)

    for index, (content, source, page, distance) in enumerate(results, start=1):
        print(f"\n[{index}] Source: {source} | Page: {page} | Distance: {distance:.4f}")
        print(content[:700])
