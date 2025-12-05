#!/usr/bin/env python3
"""
Convert trained model to CTranslate2 format for fast inference
"""
import argparse
from pathlib import Path
import ctranslate2
from transformers import AutoTokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--output_path", type=str, required=True, help="Output path for CT2 model")
    parser.add_argument("--quantization", type=str, default="int8", 
                       choices=["int8", "int16", "float16", "float32"],
                       help="Quantization type for optimization")
    args = parser.parse_args()
    
    model_path = Path(args.model_path)
    output_path = Path(args.output_path)
    
    print(f"Converting model from {model_path} to {output_path}")
    print(f"Quantization: {args.quantization}")
    
    # Convert to CTranslate2 format
    converter = ctranslate2.converters.TransformersConverter(str(model_path))
    converter.convert(
        output_dir=str(output_path),
        quantization=args.quantization,
        force=True
    )
    
    # Copy tokenizer files
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    tokenizer.save_pretrained(str(output_path))
    
    print(f"✓ Model converted successfully to {output_path}")
    
    # Print size comparison
    import os
    def get_dir_size(path):
        total = 0
        for entry in os.scandir(path):
            if entry.is_file():
                total += entry.stat().st_size
            elif entry.is_dir():
                total += get_dir_size(entry.path)
        return total
    
    original_size = get_dir_size(model_path) / (1024 ** 2)  # MB
    optimized_size = get_dir_size(output_path) / (1024 ** 2)  # MB
    
    print(f"\n=== Size Comparison ===")
    print(f"Original model: {original_size:.2f} MB")
    print(f"Optimized model: {optimized_size:.2f} MB")
    print(f"Size reduction: {((original_size - optimized_size) / original_size * 100):.1f}%")

if __name__ == "__main__":
    main()