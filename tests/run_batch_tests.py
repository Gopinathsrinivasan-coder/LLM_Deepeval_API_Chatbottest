import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from metrics.evaluation import run_evaluation
import json

with open("data/test_cases.json") as f:
    test_cases = json.load(f)

for case in test_cases:
    print("\n====================")
    print("Question:", case["question"])

    run_evaluation(case["question"], case["expected"])