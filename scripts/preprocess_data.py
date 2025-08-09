#!/usr/bin/env python3
"""Data preprocessing script for Better CodeLlama project.

Preprocesses and combines all training datasets into the format needed for training.
"""

import pathlib
import sys
import time

# Add src to path for imports
sys.path.append(str(pathlib.Path(__file__).parent.parent / "src"))
from data.preprocessing import DatasetPreprocessor


def main():
    """Run dataset preprocessing pipeline."""
    print("🔄 Better CodeLlama - Dataset Preprocessing")
    print("=" * 50)

    # Set up paths
    project_root = pathlib.Path(__file__).parent.parent
    data_dir = project_root / "data"
    output_dir = project_root / "data" / "processed"

    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_dir}")

    # Check if output already exists
    if (output_dir / "combined_dataset").exists():
        response = input("Processed datasets already exist. Reprocess? (y/N): ")
        if response.lower() not in ["y", "yes"]:
            print("Using existing processed datasets.")
            return

    start_time = time.time()

    try:
        # Initialize preprocessor
        print("\n📊 Initializing dataset preprocessor...")
        processor = DatasetPreprocessor(data_dir)

        # Load and combine datasets
        print("📥 Loading and combining datasets...")
        dataset_dict = processor.combine_datasets(
            evol_weight=0.5,  # 50% Evol-Instruct-Code
            alpaca_weight=0.25,  # 25% CodeAlpaca
            python_weight=0.22,  # 22% Python Code Instructions
            custom_weight=0.03,  # 3% Custom SE examples
        )

        # Filter by length BEFORE tokenization
        print("🔍 Filtering datasets by length...")
        filtered_dict = {
            "train": processor.filter_by_length(dataset_dict["train"]),
            "validation": processor.filter_by_length(dataset_dict["validation"]),
        }

        print(
            f"After filtering - Train: {len(filtered_dict['train'])}, Val: {len(filtered_dict['validation'])}"
        )

        # Apply tokenization
        print("🔤 Tokenizing datasets...")
        tokenized_dict = {}
        for split_name, split_data in filtered_dict.items():
            print(f"  Tokenizing {split_name} split...")
            tokenized_dict[split_name] = split_data.map(
                processor.tokenize_function,
                batched=True,
                remove_columns=["dataset_source", "length"],
                desc=f"Tokenizing {split_name}",
            )

        # Convert back to DatasetDict
        from datasets import DatasetDict

        final_dataset_dict = DatasetDict(tokenized_dict)

        # Save main processed datasets
        print("💾 Saving processed datasets...")
        processor.save_datasets(final_dataset_dict, output_dir)

        # Create Phase 2 specialized dataset
        print("🎯 Creating Phase 2 specialized dataset...")
        phase2_dataset = processor.create_phase2_dataset(dataset_dict["train"])
        print(f"Phase 2 candidates: {len(phase2_dataset)}")

        phase2_filtered = processor.filter_by_length(phase2_dataset)
        print(f"Phase 2 after filtering: {len(phase2_filtered)}")

        phase2_tokenized = phase2_filtered.map(
            processor.tokenize_function,
            batched=True,
            remove_columns=["dataset_source", "length"],
            desc="Tokenizing Phase 2",
        )

        # Save Phase 2 dataset
        phase2_tokenized.save_to_disk(str(output_dir / "phase2_dataset"))

        # Print final statistics
        elapsed_time = time.time() - start_time
        print("\n✅ Dataset preprocessing completed successfully!")
        print(f"⏱️  Processing time: {elapsed_time:.1f} seconds")
        print(f"📁 Output directory: {output_dir}")
        print("\n📊 Final Dataset Statistics:")
        print(f"  Main Training Dataset: {len(final_dataset_dict['train']):,} examples")
        print(
            f"  Main Validation Dataset: {len(final_dataset_dict['validation']):,} examples"
        )
        print(f"  Phase 2 Specialized Dataset: {len(phase2_tokenized):,} examples")

        # Load and display statistics file
        stats_file = output_dir / "dataset_stats.json"
        if stats_file.exists():
            import json

            with open(stats_file, encoding="utf-8") as f:
                stats = json.load(f)
            print("\n📈 Detailed Statistics:")
            for key, value in stats.items():
                print(f"  {key}: {value:,}")

    except Exception as e:
        print(f"❌ Error during preprocessing: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
