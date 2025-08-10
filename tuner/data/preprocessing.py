"""Dataset preprocessing pipeline for CodeLlama fine-tuning experiment.

Handles the 4 primary datasets and formats them for instruction tuning.
"""

import json
import logging
import pathlib
from typing import Any

import datasets
import pandas as pd
import transformers

LOGGER = logging.getLogger(__name__)


def create_training_prompt(
    instruction: str, input_text: str = "", output: str = ""
) -> str:
    """Format data for instruction tuning following Alpaca format.

    Args:
        instruction: The main instruction/question text
        input_text: Optional input context for the instruction
        output: The expected response/output

    Returns:
        Formatted prompt string following Alpaca format
    """
    if input_text.strip():
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
    return prompt


class DatasetPreprocessor:
    """Handles preprocessing of all training datasets."""

    def __init__(
        self,
        data_dir: pathlib.Path,
        model_name: str = "codellama/CodeLlama-7b-Python-hf",
    ) -> None:
        """Initialize the dataset preprocessor.

        Args:
            data_dir: Path to directory containing the raw datasets
            model_name: HuggingFace model name for tokenizer initialization
        """
        self.data_dir = pathlib.Path(data_dir)
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_name, revision="d4178f5"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def load_evol_instruct_code(self) -> datasets.Dataset:
        """Load and preprocess Evol-Instruct-Code-80k dataset.

        Returns:
            Dataset with formatted instruction-tuning examples
        """
        file_path = (
            self.data_dir / "evol-instruct-code-80k" / "EvolInstruct-Code-80k.json"
        )

        with file_path.open(encoding="utf-8") as f:
            data = json.load(f)

        formatted_data = []
        for item in data:
            formatted_item = {
                "text": create_training_prompt(
                    instruction=item["instruction"], output=item["output"]
                ),
                "dataset_source": "evol_instruct_code",
                "length": len(item["instruction"]) + len(item["output"]),
            }

            formatted_data.append(formatted_item)
        return datasets.Dataset.from_list(formatted_data)

    def load_code_alpaca(self) -> datasets.Dataset:
        """Load and preprocess CodeAlpaca-20k dataset.

        Returns:
            Dataset with formatted instruction-tuning examples
        """
        file_path = self.data_dir / "code-alpaca-20k" / "code_alpaca_20k.json"

        with file_path.open(encoding="utf-8") as f:
            data = json.load(f)

        formatted_data = []
        for item in data:
            formatted_item = {
                "text": create_training_prompt(
                    instruction=item["instruction"],
                    input_text=item.get("input", ""),
                    output=item["output"],
                ),
                "dataset_source": "code_alpaca",
                "length": len(item["instruction"])
                + len(item.get("input", ""))
                + len(item["output"]),
            }
            formatted_data.append(formatted_item)

        return datasets.Dataset.from_list(formatted_data)

    def load_python_code_instructions(self) -> datasets.Dataset:
        """Load and preprocess Python Code Instructions 18k dataset.

        Returns:
            Dataset with formatted instruction-tuning examples
        """
        file_path = (
            self.data_dir
            / "python-code-instructions-18k"
            / "data"
            / "train-00000-of-00001-8b6e212f3e1ece96.parquet"
        )

        df = pd.read_parquet(file_path)

        formatted_data = []
        for _, row in df.iterrows():
            instruction_str = str(row["instruction"])
            input_val = row.get("input")
            input_str = (
                "" if input_val is None or pd.isna(input_val) else str(input_val)
            )
            output_str = str(row["output"])

            formatted_item = {
                "text": create_training_prompt(
                    instruction=instruction_str,
                    input_text=input_str,
                    output=output_str,
                ),
                "dataset_source": "python_code_instructions",
                "length": len(instruction_str) + len(input_str) + len(output_str),
            }
            formatted_data.append(formatted_item)

        return datasets.Dataset.from_list(formatted_data)

    def create_custom_se_dataset(self) -> datasets.Dataset:
        """Create custom software engineering focused examples.

        Returns:
            Dataset with custom software engineering examples
        """
        custom_file_path = self.data_dir / "custom_se_examples.json"

        with custom_file_path.open(encoding="utf-8") as f:
            custom_examples = json.load(f)

        formatted_data = []
        for item in custom_examples:
            formatted_item = {
                "text": create_training_prompt(
                    instruction=item["instruction"],
                    input_text=item.get("input", ""),
                    output=item["output"],
                ),
                "dataset_source": item["dataset_source"],
                "length": len(item["instruction"])
                + len(item.get("input", ""))
                + len(item["output"]),
            }
            formatted_data.append(formatted_item)

        return datasets.Dataset.from_list(formatted_data)

    def _load_all_datasets(
        self,
    ) -> tuple[datasets.Dataset, datasets.Dataset, datasets.Dataset, datasets.Dataset]:
        """Load all datasets and return as tuple."""
        print("Loading datasets...")
        evol_dataset = self.load_evol_instruct_code()
        alpaca_dataset = self.load_code_alpaca()
        python_dataset = self.load_python_code_instructions()
        custom_dataset = self.create_custom_se_dataset()

        print(
            f"Dataset sizes: Evol={len(evol_dataset)}, Alpaca={len(alpaca_dataset)}, Python={len(python_dataset)}, Custom={len(custom_dataset)}"
        )
        return evol_dataset, alpaca_dataset, python_dataset, custom_dataset

    def _sample_dataset(
        self, dataset: datasets.Dataset, target_samples: int
    ) -> datasets.Dataset:
        """Sample a dataset to target size.

        Args:
            dataset: Dataset to sample from.
            target_samples: Number of data points to sample.

        Returns:
            Subset sampled from the dataset.
        """
        actual_samples = min(target_samples, len(dataset))
        if actual_samples == len(dataset):
            return dataset
        return dataset.shuffle(seed=42).select(range(actual_samples))

    def combine_datasets(
        self,
        evol_weight: float = 0.5,
        alpaca_weight: float = 0.25,
        python_weight: float = 0.22,
        custom_weight: float = 0.03,
    ) -> datasets.DatasetDict:
        """Combine all datasets with specified weights.

        Args:
            evol_weight: Weight for Evol-Instruct-Code dataset (default 0.5)
            alpaca_weight: Weight for CodeAlpaca dataset (default 0.25)
            python_weight: Weight for Python Code Instructions dataset (default 0.22)
            custom_weight: Weight for custom SE examples (default 0.03)

        Returns:
            DatasetDict with train/validation splits
        """
        # Load all datasets
        evol_dataset, alpaca_dataset, python_dataset, custom_dataset = (
            self._load_all_datasets()
        )

        # Calculate sample sizes based on weights
        total_samples = 50000  # Target total for memory efficiency
        weights = [evol_weight, alpaca_weight, python_weight, custom_weight]
        datasets_list = [evol_dataset, alpaca_dataset, python_dataset, custom_dataset]

        # Sample all datasets
        sampled_datasets = [
            self._sample_dataset(dataset, int(total_samples * weight))
            for dataset, weight in zip(datasets_list, weights, strict=True)
        ]

        # Combine and shuffle
        combined = datasets.concatenate_datasets(sampled_datasets).shuffle(seed=42)

        # Split 90% train, 10% validation
        train_size = int(0.9 * len(combined))
        dataset_dict = datasets.DatasetDict(
            {
                "train": combined.select(range(train_size)),
                "validation": combined.select(range(train_size, len(combined))),
            }
        )

        print(
            f"Final dataset sizes: Train={len(dataset_dict['train'])}, Validation={len(dataset_dict['validation'])}"
        )
        return dataset_dict

    def tokenize_function(self, examples: dict) -> dict:
        """Tokenize examples for training.

        Args:
            examples: Batch of examples with 'text' field

        Returns:
            Tokenized examples with input_ids, attention_mask, etc.
        """
        return self.tokenizer(
            examples["text"],
            truncation=True,
            padding=False,
            max_length=2048,
            return_overflowing_tokens=False,
        )

    def filter_by_length(
        self, dataset: datasets.Dataset, min_length: int = 100, max_length: int = 2048
    ) -> datasets.Dataset:
        """Filter dataset by token length.

        Args:
            dataset: Input dataset to filter
            min_length: Minimum token length (default 100)
            max_length: Maximum token length (default 2048)

        Returns:
            Filtered dataset within specified token length bounds
        """

        def length_filter(example: dict[str, Any]) -> bool:
            """Filter examples based on token length.

            Args:
                example: Dataset example to check

            Returns:
                True if example is within length bounds, False otherwise
            """
            # Use character length as a proxy if we don't have tokenized yet
            if "text" in example:
                tokens = self.tokenizer(example["text"], return_length=True)
                return min_length <= tokens["length"][0] <= max_length
            # Already tokenized, use input_ids length
            return min_length <= len(example["input_ids"]) <= max_length

        return dataset.filter(length_filter)

    def create_phase2_dataset(self, dataset: datasets.Dataset) -> datasets.Dataset:
        """Create Phase 2 specialized dataset with complex examples.

        Args:
            dataset: Input dataset to filter for complex examples

        Returns:
            Filtered dataset containing only complex software engineering examples
        """

        def is_complex(example: dict[str, Any]) -> bool:
            """Check if an example is complex enough for phase 2 training.

            Args:
                example: Dataset example to check

            Returns:
                True if example meets complexity criteria, False otherwise
            """
            text = example["text"].lower()
            # Check for length and software engineering keywords
            return example["length"] > 1000 and any(
                keyword in text
                for keyword in (
                    "design pattern",
                    "refactor",
                    "architecture",
                    "test",
                    "debugging",
                    "optimization",
                    "solid",
                    "clean code",
                    "dependency injection",
                    "single responsibility",
                )
            )

        return dataset.filter(is_complex)

    def save_datasets(
        self, dataset_dict: datasets.DatasetDict, output_dir: pathlib.Path
    ) -> None:
        """Save preprocessed datasets to disk.

        Args:
            dataset_dict: Dictionary containing train/validation datasets
            output_dir: Directory path where datasets should be saved
        """
        output_dir = pathlib.Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        dataset_dict.save_to_disk(str(output_dir / "combined_dataset"))

        # Save basic statistics
        stats: dict[str, int] = {
            "train_size": len(dataset_dict["train"]),
            "validation_size": len(dataset_dict["validation"]),
            "total_size": len(dataset_dict["train"]) + len(dataset_dict["validation"]),
        }

        # Calculate average token length if input_ids are present
        for split in ("train", "validation"):
            if "input_ids" in dataset_dict[split][0]:
                lengths = [len(example["input_ids"]) for example in dataset_dict[split]]  # pyright: ignore[reportArgumentType, reportCallIssue]
                stats[f"{split}_avg_tokens"] = int(sum(lengths) / len(lengths))
                stats[f"{split}_max_tokens"] = max(lengths)
                stats[f"{split}_min_tokens"] = min(lengths)

        with open(output_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)


def main():
    """Main preprocessing function."""
    data_dir = pathlib.Path("./data")
    output_dir = pathlib.Path("./data/processed")

    processor = DatasetPreprocessor(data_dir)

    # Create combined dataset
    dataset_dict = processor.combine_datasets()

    # Filter by length BEFORE tokenization
    filtered_dict = datasets.DatasetDict(
        {
            "train": processor.filter_by_length(dataset_dict["train"]),
            "validation": processor.filter_by_length(dataset_dict["validation"]),
        }
    )

    # Apply tokenization after filtering
    tokenized_dict = filtered_dict.map(
        processor.tokenize_function,
        batched=True,
        remove_columns=["dataset_source", "length"],  # Keep 'text' for now
    )

    # Save processed datasets
    processor.save_datasets(tokenized_dict, output_dir)

    # Create Phase 2 dataset
    phase2_dataset = processor.create_phase2_dataset(dataset_dict["train"])
    phase2_filtered = processor.filter_by_length(phase2_dataset)
    phase2_tokenized = phase2_filtered.map(
        processor.tokenize_function,
        batched=True,
        remove_columns=["dataset_source", "length"],
    )

    # Save Phase 2 dataset
    phase2_tokenized.save_to_disk(str(output_dir / "phase2_dataset"))

    print("Dataset preprocessing completed successfully!")
    print(f"Output directory: {output_dir}")
    print(f"Phase 2 dataset size: {len(phase2_dataset)}")


if __name__ == "__main__":
    main()
