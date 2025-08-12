#!/usr/bin/env python3
"""Baseline evaluation script for CodeLlama 7B Python model.
Measures performance on HumanEval and MBPP benchmarks before fine-tuning.
"""

import datetime
import json
import logging
import pathlib
import subprocess
import sys

LOGGER = logging.getLogger(__name__)


def run_lm_eval(
    model_path: str, tasks: str, output_path: str, batch_size: int = 8
) -> dict | None:
    """Run lm-eval on the specified model and tasks.

    Args:
        model_path: Path to the model directory
        tasks: Comma-separated list of evaluation tasks
        output_path: Path where results will be saved
        batch_size: Batch size for evaluation (default 8)

    Returns:
        Dictionary containing evaluation results, or None if evaluation failed
    """
    cmd = [
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        f"pretrained={model_path},dtype=auto,device_map=auto",
        "--tasks",
        tasks,
        "--batch_size",
        str(batch_size),
        "--output_path",
        output_path,
        "--log_samples",
    ]

    LOGGER.info("Running command: %s", " ".join(cmd))

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=3600, check=False
        )

        if result.returncode != 0:
            LOGGER.error("Error running lm_eval: %s", result.stderr)
            return None

        LOGGER.info("lm_eval completed successfully")
        LOGGER.debug("Output: %s", result.stdout)

        # Load and return results
        with open(output_path, encoding="utf-8") as f:
            return json.load(f)

    except subprocess.TimeoutExpired:
        LOGGER.error("lm_eval timed out after 1 hour")
        return None
    except (OSError, json.JSONDecodeError) as e:
        LOGGER.error("Error running lm_eval: %s", e)
        return None


def run_baseline_evaluation(
    model_path: str = "./models/codellama-7b-python",
    results_dir: str = "./results/baseline",
) -> int:
    """Run baseline evaluation on CodeLlama 7B Python model.

    Args:
        model_path: Path to the model to evaluate
        results_dir: Directory to save results

    Returns:
        Exit code (0 for success)
    """
    # Configuration
    results_dir_path = pathlib.Path(results_dir)
    results_dir_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    LOGGER.info("=" * 60)
    LOGGER.info("CodeLlama 7B Python - Baseline Evaluation")
    LOGGER.info("=" * 60)
    LOGGER.info("Model: %s", model_path)
    LOGGER.info("Timestamp: %s", timestamp)

    # Check if model exists
    if not pathlib.Path(model_path).exists():
        LOGGER.error("Error: Model path %s does not exist", model_path)
        LOGGER.error("Make sure the model is downloaded correctly")
        sys.exit(1)

    # Evaluation tasks and their configurations
    eval_tasks = [
        {
            "name": "humaneval",
            "tasks": "humaneval",
            "description": "HumanEval - Python programming problems",
        },
        {
            "name": "mbpp",
            "tasks": "mbpp",
            "description": "MBPP - Mostly Basic Python Problems",
        },
    ]

    all_results = {}

    for task_config in eval_tasks:
        LOGGER.info("\n%s", "-" * 40)
        LOGGER.info("Running %s", task_config["description"])
        LOGGER.info("%s", "-" * 40)

        output_file = (
            results_dir_path / f"baseline_{task_config['name']}_{timestamp}.json"
        )

        results = run_lm_eval(
            model_path=model_path,
            tasks=task_config["tasks"],
            output_path=str(output_file),
            batch_size=4,  # Conservative batch size for RTX 4080 Super
        )

        if results:
            all_results[task_config["name"]] = results

            # Extract key metrics
            if task_config["name"] == "humaneval":
                pass_at_1 = (
                    results.get("results", {}).get("humaneval", {}).get("pass@1", "N/A")
                )
                LOGGER.info("HumanEval Pass@1: %s", pass_at_1)

            elif task_config["name"] == "mbpp":
                pass_at_1 = (
                    results.get("results", {}).get("mbpp", {}).get("pass@1", "N/A")
                )
                LOGGER.info("MBPP Pass@1: %s", pass_at_1)

        else:
            LOGGER.error("Failed to evaluate %s", task_config["name"])
            all_results[task_config["name"]] = {"error": "Evaluation failed"}

    # Save combined results
    summary_file = results_dir_path / f"baseline_summary_{timestamp}.json"

    summary = {
        "timestamp": timestamp,
        "model_path": model_path,
        "evaluation_date": datetime.datetime.now().isoformat(),
        "results": all_results,
        "system_info": {
            "python_version": sys.version,
            "working_directory": str(pathlib.Path.cwd()),
        },
    }

    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    LOGGER.info("\n%s", "=" * 60)
    LOGGER.info("BASELINE EVALUATION SUMMARY")
    LOGGER.info("%s", "=" * 60)

    for task_name, task_results in all_results.items():
        if "error" in task_results:
            LOGGER.error("%s: FAILED - %s", task_name.upper(), task_results["error"])
        else:
            task_data = task_results.get("results", {}).get(task_name, {})
            pass_at_1 = task_data.get("pass@1", "N/A")
            LOGGER.info("%s Pass@1: %s", task_name.upper(), pass_at_1)

    LOGGER.info("\nDetailed results saved to: %s", summary_file)
    LOGGER.info("\nTarget improvements for fine-tuning:")
    LOGGER.info("- HumanEval Pass@1: 35%+ (from ~29% baseline)")
    LOGGER.info("- MBPP Pass@1: 45%+ (from ~38% baseline)")

    return 0


def main() -> int:
    """CLI entrypoint for backward compatibility.

    Returns:
        Exit code from run_baseline_evaluation().
    """
    return run_baseline_evaluation()


if __name__ == "__main__":
    main()
