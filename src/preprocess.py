import argparse
from src.data.cornell_loader import load_conversations, build_examples, split_save_examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cornell_root", type=str, required=True, help="Path to Cornell corpus folder")
    parser.add_argument("--output_dir", type=str, default="data/processed", help="Output directory for JSONL files")
    parser.add_argument("--context_turns", type=int, default=4, help="Number of previous turns to include")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    convs = load_conversations(args.cornell_root)
    examples = build_examples(convs, context_turns=args.context_turns)
    split_save_examples(examples, args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
