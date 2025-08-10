#!/usr/bin/env python3
"""Main CLI entrypoint for the tuner package.

This provides a unified interface for all tuner operations with proper logging setup.
"""

import argparse
import logging
import sys

LOGGER = logging.getLogger(__name__)


def create_parser() -> argparse.ArgumentParser:
    """Create the main argument parser.

    Returns:
        argparse.ArgumentParser: Configured argument parser with all subcommands.
    """
    parser = argparse.ArgumentParser(
        description="Better CodeLlama Fine-tuning Toolkit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available commands:
  preprocess    Preprocess datasets for training
  train         Run LoRA training (with optional phase selection)
  evaluate      Run model evaluation
  baseline      Run baseline model evaluation
  se-eval       Run software engineering focused evaluation

Examples:
  python -m tuner preprocess
  python -m tuner train --config configs/codellama_lora.yaml
  python -m tuner train --phase 1
  python -m tuner evaluate --model checkpoints/phase1
  python -m tuner baseline
        """,
    )

    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Set logging level (default: INFO)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Preprocess command
    subparsers.add_parser("preprocess", help="Preprocess datasets for training")

    # Train command
    train_parser = subparsers.add_parser("train", help="Run LoRA training")
    train_parser.add_argument(
        "--config",
        default="configs/codellama_lora.yaml",
        help="Path to training configuration file",
    )
    train_parser.add_argument(
        "--phase",
        type=int,
        choices=[1, 2],
        help="Run specific training phase (1=general, 2=specialized)",
    )
    train_parser.add_argument(
        "--resume_from_checkpoint",
        help="Path to checkpoint to resume training from",
    )

    # Evaluate command
    evaluate_parser = subparsers.add_parser("evaluate", help="Run model evaluation")
    evaluate_parser.add_argument("--model", help="Path to model checkpoint to evaluate")

    # Baseline command
    subparsers.add_parser("baseline", help="Run baseline model evaluation")

    # Software engineering evaluation command
    subparsers.add_parser("se-eval", help="Run software engineering focused evaluation")

    return parser


def run_preprocess(_args: argparse.Namespace) -> int:
    """Run data preprocessing.

    Returns:
        int: Exit code (0 for success, 1 for failure).
    """
    LOGGER.info("Starting data preprocessing")

    try:
        import tuner.tasks.preprocess_data

        preprocess_main = tuner.tasks.preprocess_data.main

        result = preprocess_main()
        return result if result is not None else 0
    except (ImportError, RuntimeError) as e:
        LOGGER.error("Data preprocessing failed: %s", e)
        return 1


def run_train(args: argparse.Namespace) -> int:
    """Run training.

    Args:
        args: Command line arguments namespace containing config and phase options.

    Returns:
        int: Exit code (0 for success, 1 for failure).
    """
    LOGGER.info("Starting training")

    try:
        import tuner.tasks.train_lora

        train_main = tuner.tasks.train_lora.main

        # Pass arguments to training function
        sys.argv = ["train_lora"]
        if args.config:
            sys.argv.extend(["--config", args.config])
        if args.phase:
            sys.argv.extend(["--phase", str(args.phase)])
        if args.resume_from_checkpoint:
            sys.argv.extend(["--resume_from_checkpoint", args.resume_from_checkpoint])
        result = train_main()
        return result if result is not None else 0
    except (ImportError, RuntimeError) as e:
        LOGGER.error("Training failed: %s", e)
        return 1


def run_evaluate(args: argparse.Namespace) -> int:
    """Run evaluation.

    Args:
        args: Command line arguments namespace containing model path option.

    Returns:
        int: Exit code (0 for success, 1 for failure).
    """
    LOGGER.info("Starting evaluation")

    try:
        import tuner.tasks.run_evaluation

        eval_main = tuner.tasks.run_evaluation.main

        if args.model:
            sys.argv = ["run_evaluation", "--model", args.model]
        else:
            sys.argv = ["run_evaluation"]
        result = eval_main()
        return result if result is not None else 0
    except (ImportError, RuntimeError) as e:
        LOGGER.error("Evaluation failed: %s", e)
        return 1


def run_baseline(_args: argparse.Namespace) -> int:
    """Run baseline evaluation.

    Returns:
        int: Exit code (0 for success, 1 for failure).
    """
    LOGGER.info("Starting baseline evaluation")

    try:
        import tuner.tasks.baseline_eval

        baseline_main = tuner.tasks.baseline_eval.main

        result = baseline_main()
        return result if result is not None else 0
    except (ImportError, RuntimeError) as e:
        LOGGER.error("Baseline evaluation failed: %s", e)
        return 1


def run_se_eval(_args: argparse.Namespace) -> int:
    """Run software engineering evaluation.

    Returns:
        int: Exit code (0 for success, 1 for failure).
    """
    LOGGER.info("Starting software engineering evaluation")

    try:
        import tuner.tasks.eval_software_engineering

        se_main = tuner.tasks.eval_software_engineering.main

        result = se_main()
        return result if result is not None else 0
    except (ImportError, RuntimeError) as e:
        LOGGER.error("Software engineering evaluation failed: %s", e)
        return 1


def main(argv: list[str] | None = None) -> int:
    """Main entry point.

    Args:
        argv: Command line arguments list. If None, uses sys.argv.

    Returns:
        int: Exit code (0 for success, 1 for failure).
    """
    parser = create_parser()
    args = parser.parse_args(argv)

    LOGGER.info("Better CodeLlama Fine-tuning Toolkit started")
    LOGGER.info("Command: %s", args.command)

    # Set log level if specified
    if args.log_level:
        logging_level = getattr(__import__("logging"), args.log_level)
        LOGGER.setLevel(logging_level)

    # Route to appropriate command
    if args.command == "preprocess":
        return run_preprocess(args)
    if args.command == "train":
        return run_train(args)
    if args.command == "evaluate":
        return run_evaluate(args)
    if args.command == "baseline":
        return run_baseline(args)
    if args.command == "se-eval":
        return run_se_eval(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
