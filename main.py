#!/usr/bin/env python3
"""
Main script for running explanation evaluation.
"""
import argparse
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import DataLoader
from src.model_interface import ModelInterface
from src.evaluator import ExplanationEvaluator
from src.utils import setup_nltk, ensure_directory
from config import OPENAI_API_KEY, OUTPUT_PATH, SAMPLE_SIZE

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate explanation quality for math problems")
    
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        default='sample_dataset.csv',
        help='Dataset filename (CSV format)'
    )
    
    parser.add_argument(
        '--sample-size', '-s',
        type=int,
        default=SAMPLE_SIZE,
        help='Number of samples to evaluate (None for all)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Output filename (auto-generated if not provided)'
    )
    
    parser.add_argument(
        '--create-sample',
        action='store_true',
        help='Create sample dataset file'
    )
    
    parser.add_argument(
        '--api-key',
        type=str,
        default=OPENAI_API_KEY,
        help='OpenAI API key'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='gpt-3.5-turbo',
        help='OpenAI model to use'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Verbose output'
    )
    
    return parser.parse_args()

def main():
    """Main function."""
    args = parse_arguments()
    
    # Setup
    print("🚀 Starting Explanation Evaluation System")
    print("=" * 50)
    
    # Setup NLTK
    if args.verbose:
        print("📚 Setting up NLTK...")
    setup_nltk()
    
    # Ensure output directory exists
    ensure_directory(OUTPUT_PATH)
    
    # Check API key
    if not args.api_key:
        print("❌ Error: OpenAI API key not provided")
        print("Please set OPENAI_API_KEY environment variable or use --api-key")
        sys.exit(1)
    
    # Initialize components
    data_loader = DataLoader()
    model_interface = ModelInterface(api_key=args.api_key, model=args.model)
    evaluator = ExplanationEvaluator(model_interface)
    
    try:
        # Create sample dataset if requested
        if args.create_sample:
            print("📄 Creating sample dataset...")
            sample_file = data_loader.create_sample_file(args.dataset)
            print(f"✅ Sample dataset created: {sample_file}")
            return
        
        # Load dataset
        print(f"📊 Loading dataset: {args.dataset}")
        try:
            df = data_loader.load_dataset(args.dataset, args.sample_size)
        except FileNotFoundError:
            print(f"❌ Dataset file not found: {args.dataset}")
            print("💡 Use --create-sample to create a sample dataset")
            sys.exit(1)
        
        print(f"✅ Loaded {len(df)} samples")
        
        # Display dataset info
        if args.verbose:
            print("\n📋 Dataset Information:")
            print(f"  Columns: {list(df.columns)}")
            if 'complexity_level' in df.columns:
                print(f"  Complexity levels: {df['complexity_level'].value_counts().to_dict()}")
            if 'math_type' in df.columns:
                print(f"  Math types: {df['math_type'].value_counts().to_dict()}")
        
        # Run evaluation
        print(f"\n🔄 Starting evaluation with {args.model}...")
        results_df = evaluator.evaluate_dataset(df)
        
        # Save results
        print("\n💾 Saving results...")
        output_file = evaluator.save_results(results_df, args.output)
        
        # Print summary
        print("\n📈 Evaluation Summary:")
        evaluator.print_summary_report(results_df)
        
        print(f"\n✅ Evaluation complete! Results saved to: {output_file}")
        
    except KeyboardInterrupt:
        print("\n⏹️  Evaluation interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
