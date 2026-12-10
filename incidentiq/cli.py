import argparse, json
from incidentiq.core import triage

def main():
    parser = argparse.ArgumentParser(description="Triage an infrastructure incident using synthetic examples.")
    parser.add_argument("--description", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(triage(args.description, args.top_k), indent=2))

if __name__ == "__main__":
    main()
