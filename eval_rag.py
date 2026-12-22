from search import search

QUESTIONS = [
    "How many hours is the standard working day?",
    "How many paid annual leave days do full-time employees receive?",
    "How many days per week can employees work remotely?",
    "When are salaries normally paid?",
    "How can an employee reset their company password?",
    "How do employees submit a support request?",
    "Which profile fields can only be changed by People Operations?",
    "What is the company's annual revenue?",
    "Who is the company's CEO?",
    "How many employees work at Northstar Company?",
]


def run_evaluation():
    for index, question in enumerate(QUESTIONS, start=1):
        print("\n" + "=" * 80)
        print(f"QUESTION {index}: {question}")
        print("=" * 80)

        results = search(question, limit=3)

        if not results:
            print("No chunks retrieved.")
            continue

        for rank, result in enumerate(results, start=1):
            content, source, page, distance = result

            print(f"\nResult {rank}")
            print(f"Source: {source}")
            print(f"Page: {page}")
            print(f"Distance: {distance:.4f}")
            print(f"Content: {content}")


if __name__ == "__main__":
    run_evaluation()
