#!/usr/bin/env python3
"""Comprehensive evaluation runner for Better CodeLlama project.

Runs both standard benchmarks (HumanEval, MBPP) and custom software engineering evaluations.
"""

import argparse
import pathlib
import subprocess
import sys
import time


def run_baseline_evaluation(model_path: str, output_dir: str) -> bool:
    """Run baseline HumanEval and MBPP evaluation.

    Args:
        model_path: Path to model for evaluation
        output_dir: Directory to save results

    Returns:
        True if successful, False otherwise
    """
    print("📊 Running baseline evaluation (HumanEval & MBPP)")
    print("-" * 50)

    script_path = pathlib.Path(__file__).parent / "baseline_eval.py"

    try:
        # Modify the script to accept model path argument
        subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--model_path",
                model_path,
                "--output_dir",
                output_dir,
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        print("✅ Baseline evaluation completed")
        return True

    except subprocess.CalledProcessError as e:
        print(f"❌ Baseline evaluation failed: {e}")
        print(f"   stdout: {e.stdout}")
        print(f"   stderr: {e.stderr}")
        return False

    except FileNotFoundError:
        print(f"❌ Baseline evaluation script not found: {script_path}")
        return False


def run_se_evaluation(model_path: str, output_dir: str, base_model: str) -> bool:
    """Run custom software engineering evaluation.

    Args:
        model_path: Path to fine-tuned model
        output_dir: Directory to save results
        base_model: Base model name

    Returns:
        True if successful, False otherwise
    """
    print("🎯 Running software engineering evaluation")
    print("-" * 50)

    script_path = pathlib.Path(__file__).parent / "eval_software_engineering.py"

    try:
        subprocess.run(
            [
                sys.executable,
                str(script_path),
                model_path,
                "--base_model",
                base_model,
                "--output_dir",
                output_dir,
            ],
            check=True,
        )

        print("✅ Software engineering evaluation completed")
        return True

    except subprocess.CalledProcessError as e:
        print(f"❌ SE evaluation failed: {e}")
        return False

    except FileNotFoundError:
        print(f"❌ SE evaluation script not found: {script_path}")
        return False


def compare_models(baseline_dir: str, finetuned_dir: str) -> None:
    """Compare baseline and fine-tuned model results.

    Args:
        baseline_dir: Directory with baseline results
        finetuned_dir: Directory with fine-tuned results
    """
    print("📈 Comparing baseline vs fine-tuned results")
    print("-" * 50)

    # This would implement comparison logic
    # For now, just print directories
    print(f"Baseline results: {baseline_dir}")
    print(f"Fine-tuned results: {finetuned_dir}")
    print("TODO: Implement detailed comparison")


def evaluate_model(
    model_path: str | None = None,
    base_model: str = "codellama/CodeLlama-7b-Python-hf",
    output_dir: str = "./results/evaluation",
    *,
    baseline_only: bool = False,
    se_only: bool = False,
    compare_with: str | None = None,
) -> int:
    """Run comprehensive model evaluation.

    Args:
        model_path: Path to model checkpoint to evaluate
        base_model: Base model name
        output_dir: Output directory for all results
        baseline_only: Run only HumanEval/MBPP baseline
        se_only: Run only software engineering evaluation
        compare_with: Directory with baseline results for comparison

    Returns:
        Exit code (0 for success, 1 for failure)

    Raises:
        ValueError: If model_path is None
    """
    if model_path is None:
        raise ValueError("model_path is required for evaluation")

    print("🚀 Better CodeLlama - Comprehensive Evaluation")
    print("=" * 55)
    print(f"Model: {model_path}")
    print(f"Base model: {base_model}")
    print(f"Output: {output_dir}")

    # Create output directory
    output_dir_path = pathlib.Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    session_dir = output_dir_path / f"eval_session_{timestamp}"
    session_dir.mkdir(exist_ok=True)

    print(f"Session directory: {session_dir}")

    start_time = time.time()
    results = []

    # Run evaluations based on arguments
    if not se_only:
        print(f"\n{1}. BASELINE EVALUATION")
        success = run_baseline_evaluation(model_path, str(session_dir / "baseline"))
        results.append(("Baseline", success))

    if not baseline_only:
        print(f"\n{2 if not se_only else 1}. SOFTWARE ENGINEERING EVALUATION")
        success = run_se_evaluation(
            model_path, str(session_dir / "se_evaluation"), base_model
        )
        results.append(("SE Evaluation", success))

    # Comparison if requested
    if compare_with:
        print(f"\n{len(results) + 1}. COMPARISON")
        compare_models(compare_with, str(session_dir))

    # Final summary
    total_time = time.time() - start_time
    print(f"\n{'=' * 55}")
    print("📋 EVALUATION SUMMARY")
    print(f"{'=' * 55}")
    print(f"⏱️  Total time: {total_time:.1f} seconds")
    print(f"📁 Results directory: {session_dir}")

    print("\n🎯 Evaluation Results:")
    for eval_name, success in results:
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"  {eval_name}: {status}")

    # Overall success
    all_passed = all(success for _, success in results)
    if all_passed:
        print("\n🎉 All evaluations completed successfully!")
        return 0

    print("\n⚠️  Some evaluations failed. Check logs above.")
    return 1


def main() -> int:
    """CLI entrypoint for backward compatibility.

    Returns:
        Exit code from evaluate_model().
    """
    parser = argparse.ArgumentParser(description="Run comprehensive model evaluation")
    parser.add_argument(
        "--model_path", required=True, help="Path to model checkpoint to evaluate"
    )
    parser.add_argument(
        "--base_model",
        default="codellama/CodeLlama-7b-Python-hf",
        help="Base model name",
    )
    parser.add_argument(
        "--output_dir",
        default="./results/evaluation",
        help="Output directory for all results",
    )
    parser.add_argument(
        "--baseline_only", action="store_true", help="Run only HumanEval/MBPP baseline"
    )
    parser.add_argument(
        "--se_only",
        action="store_true",
        help="Run only software engineering evaluation",
    )
    parser.add_argument(
        "--compare_with", help="Directory with baseline results for comparison"
    )

    args = parser.parse_args()

    return evaluate_model(
        model_path=args.model_path,
        base_model=args.base_model,
        output_dir=args.output_dir,
        baseline_only=args.baseline_only,
        se_only=args.se_only,
        compare_with=args.compare_with,
    )


if __name__ == "__main__":
    main()
