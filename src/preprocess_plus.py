import argparse
from typing import List
from src.data.cornell_loader import load_conversations as load_cornell
from src.data.cornell_loader import build_examples, split_save_examples
from src.data.dailydialog_loader import load_dailydialog
from src.data.squad_loader import load_squad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cornell_root", type=str, default=None, help="Path to Cornell corpus (optional)")
    parser.add_argument("--use_cornell", action="store_true", help="Include Cornell data if cornell_root is set")
    parser.add_argument("--use_dailydialog", action="store_true")
    parser.add_argument("--use_squad", action="store_true")
    parser.add_argument("--output_dir", type=str, default="data/processed_big")
    parser.add_argument("--context_turns", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    conversations: List[List[str]] = []

    if args.use_cornell and args.cornell_root:
        conversations += load_cornell(args.cornell_root)
    if args.use_dailydialog:
        conversations += load_dailydialog()
    if args.use_squad:
        conversations += load_squad()

    if not conversations:
        raise SystemExit("No datasets selected. Use flags like --use_daily_dialog or provide --use_cornell --cornell_root.")

    examples = build_examples(conversations, context_turns=args.context_turns)
    split_save_examples(examples, args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
