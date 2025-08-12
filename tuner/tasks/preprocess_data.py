#!/usr/bin/env python3
"""Data preprocessing script for Better CodeLlama project.

Preprocesses and combines all training datasets into the format needed for training.
"""

import json
import logging
import pathlib
import sys
import time
import traceback

import datasets

from tuner import exceptions
from tuner.data import preprocessing

LOGGER = logging.getLogger(__name__)


def preprocess_datasets() -> None:  # pylint: disable=too-many-locals,too-many-statements
    """Run dataset preprocessing pipeline."""
    LOGGER.info("🔄 Better CodeLlama - Dataset Preprocessing")
    LOGGER.info("=" * 50)

    # Set up paths
    project_root = pathlib.Path(__file__).parent.parent.parent
    data_dir = project_root / "data"
    output_dir = project_root / "data" / "processed"

    LOGGER.info("Data directory: %s", data_dir)
    LOGGER.info("Output directory: %s", output_dir)

    # Check if output already exists
    if (output_dir / "combined_dataset").exists():
        response = input("Processed datasets already exist. Reprocess? (y/N): ")
        if response.lower() not in ["y", "yes"]:
            LOGGER.info("Using existing processed datasets.")
            return

    start_time = time.time()

    try:
        # Initialize preprocessor
        LOGGER.info("\n📊 Initializing dataset preprocessor...")
        processor = preprocessing.DatasetPreprocessor(data_dir)

        # Load and combine datasets
        LOGGER.info("📥 Loading and combining datasets...")
        dataset_dict = processor.combine_datasets(
            evol_weight=0.5,  # 50% Evol-Instruct-Code
            alpaca_weight=0.25,  # 25% CodeAlpaca
            python_weight=0.22,  # 22% Python Code Instructions
            custom_weight=0.03,  # 3% Custom SE examples
        )

        # Apply tokenization BEFORE filtering
        LOGGER.info("🔤 Tokenizing datasets...")
        tokenized_dict = {}
        for split_name, split_data in dataset_dict.items():
            LOGGER.info("  Tokenizing %s split...", split_name)
            tokenized_dict[split_name] = split_data.map(
                processor.tokenize_function,
                batched=True,
                remove_columns=["dataset_source", "length"],
                desc=f"Tokenizing {split_name}",
            )

        # Filter by length AFTER tokenization
        LOGGER.info("🔍 Filtering datasets by token length...")
        filtered_dict = {
            "train": processor.filter_by_length(tokenized_dict["train"]),
            "validation": processor.filter_by_length(tokenized_dict["validation"]),
        }

        LOGGER.info(
            "After filtering - Train: %d, Val: %d",
            len(filtered_dict["train"]),
            len(filtered_dict["validation"]),
        )

        # Convert back to DatasetDict
        final_dataset_dict = datasets.DatasetDict(filtered_dict)

        # Save main processed datasets
        LOGGER.info("💾 Saving processed datasets...")
        processor.save_datasets(final_dataset_dict, output_dir)

        # Create Phase 2 specialized dataset
        LOGGER.info("🎯 Creating Phase 2 specialized dataset...")
        phase2_dataset = processor.create_phase2_dataset(dataset_dict["train"])
        LOGGER.info("Phase 2 candidates: %d", len(phase2_dataset))

        # Tokenize Phase 2 dataset first
        phase2_tokenized = phase2_dataset.map(
            processor.tokenize_function,
            batched=True,
            remove_columns=["dataset_source", "length"],
            desc="Tokenizing Phase 2",
        )

        # Then filter by token length
        phase2_filtered = processor.filter_by_length(phase2_tokenized)
        LOGGER.info("Phase 2 after filtering: %d", len(phase2_filtered))

        # Save Phase 2 dataset
        phase2_filtered.save_to_disk(str(output_dir / "phase2_dataset"))

        # Print final statistics
        elapsed_time = time.time() - start_time
        LOGGER.info("\n✅ Dataset preprocessing completed successfully!")
        LOGGER.info("⏱️  Processing time: %.1f seconds", elapsed_time)
        LOGGER.info("📁 Output directory: %s", output_dir)
        LOGGER.info("\n📊 Final Dataset Statistics:")
        LOGGER.info(
            "  Main Training Dataset: %d examples", len(final_dataset_dict["train"])
        )
        LOGGER.info(
            "  Main Validation Dataset: %d examples",
            len(final_dataset_dict["validation"]),
        )
        LOGGER.info("  Phase 2 Specialized Dataset: %d examples", len(phase2_filtered))

        # Load and display statistics file
        stats_file = output_dir / "dataset_stats.json"
        if stats_file.exists():
            with open(stats_file, encoding="utf-8") as f:
                stats = json.load(f)
            LOGGER.info("\n📈 Detailed Statistics:")
            for key, value in stats.items():
                LOGGER.info("  %s: %s", key, value)

    except exceptions.FineTuningError as e:
        LOGGER.error("❌ Error during preprocessing: %s", e)
        LOGGER.debug(traceback.format_exc())
        sys.exit(1)


def main() -> None:
    """CLI entrypoint for backward compatibility."""
    preprocess_datasets()


if __name__ == "__main__":
    main()
