#!/usr/bin/env python3
"""Custom software engineering evaluation benchmarks for Better CodeLlama.

Tests the model's ability to:
- Implement design patterns
- Refactor code following SOLID principles
- Write comprehensive tests
- Debug and optimize code
- Follow best practices
"""

import argparse
import json
import pathlib
import time
from typing import Any

import torch
import transformers
from peft import peft_model


class SoftwareEngineeringEvaluator:
    """Evaluates model performance on software engineering tasks."""

    def __init__(
        self, model_path: str, base_model: str = "codellama/CodeLlama-7b-Python-hf"
    ):
        """Initialize evaluator with model.

        Args:
            model_path: Path to fine-tuned model or checkpoint
            base_model: Base model name for tokenizer
        """
        self.model_path = pathlib.Path(model_path)
        self.base_model = base_model
        self.tokenizer: transformers.PreTrainedTokenizer | None = None
        self.model: transformers.AutoModelForCausalLM | peft_model.PeftModel | None = (
            None
        )

    def load_model(self) -> None:
        """Load the fine-tuned model and tokenizer."""
        print(f"Loading model from: {self.model_path}")

        # Load tokenizer
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.base_model,
            trust_remote_code=True,
            padding_side="left",  # For generation
        )

        assert self.tokenizer is not None, "Tokenizer should be loaded at this point"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model
        base_model = transformers.AutoModelForCausalLM.from_pretrained(
            self.base_model,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )

        # Load LoRA weights if this is a PEFT model
        if (self.model_path / "adapter_config.json").exists():
            print("Loading LoRA adapter...")
            self.model = peft_model.PeftModel.from_pretrained(
                base_model, str(self.model_path)
            )  # type: ignore
        else:
            # Full model checkpoint
            self.model = transformers.AutoModelForCausalLM.from_pretrained(  # type: ignore
                str(self.model_path),
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
            )

        assert self.model is not None, "Model should be loaded at this point"
        self.model.eval()  # type: ignore
        print("✅ Model loaded successfully")

    def generate_response(self, prompt: str, max_new_tokens: int = 512) -> str:
        """Generate model response to a prompt.

        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate

        Returns:
            Generated response text

        Raises:
            RuntimeError: If model or tokenizer is not loaded
        """
        if self.tokenizer is None or self.model is None:
            raise RuntimeError(
                "Model and tokenizer must be loaded first. Call load_model()."
            )

        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)
        # Get device - handle both AutoModelForCausalLM and PeftModel
        device = getattr(
            self.model,
            "device",
            torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(  # type: ignore
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.2,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only the generated part
        generated = outputs[0][inputs["input_ids"].shape[1] :]
        response = self.tokenizer.decode(generated, skip_special_tokens=True)

        return response.strip()

    def load_evaluation_tasks(self) -> list[dict[str, Any]]:
        """Load software engineering evaluation tasks.

        Returns:
            Software engineering tasks.
        """

        tasks = [
            {
                "name": "Observer Pattern Implementation",
                "category": "design_patterns",
                "difficulty": "medium",
                "prompt": """### Instruction:
Implement the Observer design pattern in Python for a stock price monitoring system. The system should:
1. Allow multiple observers to subscribe to price changes
2. Notify all observers when a stock price changes
3. Include at least two different types of observers (PriceAlert and Portfolio)
4. Use proper Python typing and follow best practices

### Response:""",
                "expected_concepts": [
                    "observer pattern",
                    "subject",
                    "notify",
                    "subscribe",
                    "inheritance",
                    "typing",
                    "list of observers",
                ],
            },
            {
                "name": "SOLID Refactoring",
                "category": "refactoring",
                "difficulty": "hard",
                "prompt": """### Instruction:
Refactor this code to follow SOLID principles, especially Single Responsibility and Dependency Inversion:

### Input:
class UserManager:
    def __init__(self):
        self.users = []

    def add_user(self, user_data):
        # Validation
        if not user_data.get('email') or '@' not in user_data['email']:
            raise ValueError("Invalid email")
        if not user_data.get('name') or len(user_data['name']) < 2:
            raise ValueError("Invalid name")

        # Save to database
        import sqlite3
        conn = sqlite3.connect('users.db')
        cursor = conn.cursor()
        cursor.execute("INSERT INTO users (name, email) VALUES (?, ?)",
                      (user_data['name'], user_data['email']))
        conn.commit()
        conn.close()

        # Send welcome email
        import smtplib
        smtp = smtplib.SMTP('smtp.gmail.com', 587)
        smtp.starttls()
        smtp.login('admin@company.com', 'password')
        smtp.sendmail('admin@company.com', user_data['email'],
                     f"Welcome {user_data['name']}")
        smtp.quit()

### Response:""",
                "expected_concepts": [
                    "single responsibility",
                    "dependency injection",
                    "interfaces",
                    "separation of concerns",
                    "validation",
                    "repository pattern",
                ],
            },
            {
                "name": "Comprehensive Testing",
                "category": "testing",
                "difficulty": "medium",
                "prompt": """### Instruction:
Write comprehensive unit tests using pytest for this authentication function:

### Input:
def authenticate_user(username: str, password: str, user_repo, hasher):
    if not username or not password:
        raise ValueError("Username and password required")
    user = user_repo.find_by_username(username)
    if not user:
        raise AuthenticationError("Invalid credentials")

    if not hasher.verify(password, user.password_hash):
        raise AuthenticationError("Invalid credentials")

    if not user.is_active:
        raise AuthenticationError("Account deactivated")

    return {"user_id": user.id, "username": user.username}

Include tests for all edge cases, use proper mocking, and test error conditions.

### Response:""",
                "expected_concepts": [
                    "pytest",
                    "mock",
                    "fixtures",
                    "edge cases",
                    "exception testing",
                    "parametrize",
                    "assertions",
                ],
            },
            {
                "name": "Code Review & Optimization",
                "category": "optimization",
                "difficulty": "hard",
                "prompt": """### Instruction:
Review this code and provide optimizations for performance, readability, and maintainability:

### Input:
def process_large_dataset(data_file):
    results = []
    with open(data_file, 'r') as f:
        lines = f.readlines()

    for line in lines:
        if line.strip():
            parts = line.split(',')
            if len(parts) >= 3:
                try:
                    value = float(parts[2])
                    if value > 100:
                        processed = {
                            'id': parts[0],
                            'name': parts[1],
                            'value': value * 2,
                            'category': 'high' if value > 500 else 'medium'
                        }
                        results.append(processed)
                except ValueError:
                    continue

    # Sort by value descending
    for i in range(len(results)):
        for j in range(i+1, len(results)):
            if results[i]['value'] < results[j]['value']:
                results[i], results[j] = results[j], results[i]

    return results

Provide the optimized version with explanations.

### Response:""",
                "expected_concepts": [
                    "csv reader",
                    "generator",
                    "list comprehension",
                    "sorting",
                    "memory efficiency",
                    "error handling",
                ],
            },
            {
                "name": "Debugging Strategy",
                "category": "debugging",
                "difficulty": "medium",
                "prompt": """### Instruction:
A user reports that their web application is randomly crashing with "NoneType object has no attribute 'id'" errors. The error occurs in different parts of the codebase. Describe a systematic debugging approach and provide example debugging code.

### Response:""",
                "expected_concepts": [
                    "logging",
                    "debugging",
                    "none checks",
                    "defensive programming",
                    "error tracking",
                    "systematic approach",
                ],
            },
        ]

        return tasks

    def evaluate_task(self, task: dict[str, Any]) -> dict[str, Any]:
        """Evaluate a single task.

        Args:
            task: Task definition

        Returns:
            Evaluation results
        """
        print(f"Evaluating: {task['name']}")

        start_time = time.time()
        response = self.generate_response(task["prompt"], max_new_tokens=1024)
        generation_time = time.time() - start_time

        # Basic concept checking (simple keyword matching for now)
        concepts_found = []
        response_lower = response.lower()

        for concept in task.get("expected_concepts", []):
            if concept.lower() in response_lower:
                concepts_found.append(concept)

        concept_coverage = len(concepts_found) / len(task.get("expected_concepts", []))

        # Basic quality metrics
        metrics = {
            "response_length": len(response),
            "generation_time": generation_time,
            "concept_coverage": concept_coverage,
            "concepts_found": concepts_found,
        }

        return {
            "task": task["name"],
            "category": task["category"],
            "difficulty": task["difficulty"],
            "prompt": task["prompt"],
            "response": response,
            "metrics": metrics,
        }

    def run_evaluation(self) -> dict[str, Any]:
        """Run complete software engineering evaluation.

        Returns:
            Complete evaluation results
        """
        print("🎯 Starting Software Engineering Evaluation")
        print("=" * 50)

        if self.model is None:
            self.load_model()

        tasks = self.load_evaluation_tasks()
        results = []

        total_start = time.time()

        for i, task in enumerate(tasks, 1):
            print(f"\n[{i}/{len(tasks)}] {task['name']}")
            result = self.evaluate_task(task)
            results.append(result)

            # Print quick summary
            metrics = result["metrics"]
            print(
                f"  ✓ Generated {metrics['response_length']} chars in {metrics['generation_time']:.1f}s"
            )
            print(f"  ✓ Concept coverage: {metrics['concept_coverage']:.1%}")

        total_time = time.time() - total_start

        # Calculate overall statistics
        avg_concept_coverage = sum(
            r["metrics"]["concept_coverage"] for r in results
        ) / len(results)
        avg_response_length = sum(
            r["metrics"]["response_length"] for r in results
        ) / len(results)

        evaluation_summary = {
            "model_path": str(self.model_path),
            "base_model": self.base_model,
            "evaluation_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_tasks": len(tasks),
            "total_time": total_time,
            "avg_concept_coverage": avg_concept_coverage,
            "avg_response_length": avg_response_length,
            "tasks": results,
        }

        print(f"\n✅ Evaluation completed in {total_time:.1f}s")
        print(f"📊 Average concept coverage: {avg_concept_coverage:.1%}")
        print(f"📊 Average response length: {avg_response_length:.0f} characters")

        return evaluation_summary

    def save_results(self, results: dict[str, Any], output_path: pathlib.Path) -> None:
        """Save evaluation results to file.

        Args:
            results: Evaluation results
            output_path: Output file path
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"💾 Results saved to: {output_path}")


def evaluate_software_engineering(
    model_path: str,
    base_model: str = "codellama/CodeLlama-7b-Python-hf",
    output_dir: str = "./results/se_evaluation",
) -> None:
    """Run software engineering evaluation.

    Args:
        model_path: Path to fine-tuned model checkpoint
        base_model: Base model name
        output_dir: Output directory for results
    """
    # Initialize evaluator
    evaluator = SoftwareEngineeringEvaluator(model_path, base_model)

    # Run evaluation
    results = evaluator.run_evaluation()

    # Save results
    output_dir_path = pathlib.Path(output_dir)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    model_name = pathlib.Path(model_path).name
    output_file = output_dir_path / f"se_eval_{model_name}_{timestamp}.json"

    evaluator.save_results(results, output_file)

    print("\n🎉 Software engineering evaluation completed!")
    print(f"📁 Results: {output_file}")


def main() -> None:
    """CLI entrypoint for backward compatibility."""
    parser = argparse.ArgumentParser(
        description="Evaluate software engineering capabilities"
    )
    parser.add_argument("model_path", help="Path to fine-tuned model checkpoint")
    parser.add_argument(
        "--base_model",
        default="codellama/CodeLlama-7b-Python-hf",
        help="Base model name",
    )
    parser.add_argument(
        "--output_dir",
        default="./results/se_evaluation",
        help="Output directory for results",
    )

    args = parser.parse_args()

    evaluate_software_engineering(
        model_path=args.model_path,
        base_model=args.base_model,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
