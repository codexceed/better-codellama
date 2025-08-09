#!/usr/bin/env python3
"""Baseline evaluation script for CodeLlama 7B Python model.
Measures performance on HumanEval and MBPP benchmarks before fine-tuning.
"""

import datetime
import json
import pathlib
import subprocess
import sys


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

    print(f"Running command: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=3600, check=False
        )

        if result.returncode != 0:
            print(f"Error running lm_eval: {result.stderr}")
            return None

        print("lm_eval completed successfully")
        print(f"Output: {result.stdout}")

        # Load and return results
        with open(output_path, encoding="utf-8") as f:
            return json.load(f)

    except subprocess.TimeoutExpired:
        print("lm_eval timed out after 1 hour")
        return None
    except (OSError, json.JSONDecodeError) as e:
        print(f"Error running lm_eval: {e}")
        return None


def main():
    """Run baseline evaluation on CodeLlama 7B Python model."""
    # Configuration
    model_path = "./models/codellama-7b-python"
    results_dir = pathlib.Path("./results/baseline")
    results_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 60)
    print("CodeLlama 7B Python - Baseline Evaluation")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Timestamp: {timestamp}")
    print()

    # Check if model exists
    if not pathlib.Path(model_path).exists():
        print(f"Error: Model path {model_path} does not exist")
        print("Make sure the model is downloaded correctly")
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
        print(f"\n{'-' * 40}")
        print(f"Running {task_config['description']}")
        print(f"{'-' * 40}")

        output_file = results_dir / f"baseline_{task_config['name']}_{timestamp}.json"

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
                print(f"HumanEval Pass@1: {pass_at_1}")

            elif task_config["name"] == "mbpp":
                pass_at_1 = (
                    results.get("results", {}).get("mbpp", {}).get("pass@1", "N/A")
                )
                print(f"MBPP Pass@1: {pass_at_1}")

        else:
            print(f"Failed to evaluate {task_config['name']}")
            all_results[task_config["name"]] = {"error": "Evaluation failed"}

    # Save combined results
    summary_file = results_dir / f"baseline_summary_{timestamp}.json"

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

    print(f"\n{'=' * 60}")
    print("BASELINE EVALUATION SUMMARY")
    print(f"{'=' * 60}")

    for task_name, task_results in all_results.items():
        if "error" in task_results:
            print(f"{task_name.upper()}: FAILED - {task_results['error']}")
        else:
            task_data = task_results.get("results", {}).get(task_name, {})
            pass_at_1 = task_data.get("pass@1", "N/A")
            print(f"{task_name.upper()} Pass@1: {pass_at_1}")

    print(f"\nDetailed results saved to: {summary_file}")
    print("\nTarget improvements for fine-tuning:")
    print("- HumanEval Pass@1: 35%+ (from ~29% baseline)")
    print("- MBPP Pass@1: 45%+ (from ~38% baseline)")


if __name__ == "__main__":
    main()
