#!/usr/bin/env python3
"""
Complete benchmarking script for multilingual transliteration models from HuggingFace
Measures: inference speed, model size, quality metrics
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from evaluate import load as load_metric
from rich.console import Console
from rich.table import Table
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import ctranslate2 # Import ctranslate2

console = Console()

def load_test_data(test_file: Path, max_samples: int = 500) -> List[Dict]:
    """Load test data from JSONL"""
    import json
    data = []
    with open(test_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= max_samples:
                break
            if line.strip():
                data.append(json.loads(line))
    return data

def benchmark_hf_model(
    hf_repo: str,
    subfolder: str,
    test_data: List[Dict],
    device: str = "cuda"
) -> Tuple[float, float, List[str]]:
    """Benchmark HuggingFace model loaded from repo with subfolder"""
    console.print(f"[cyan]Loading model from {hf_repo}/{subfolder}...[/cyan]")

    if "ct2" in subfolder.lower(): # Check if it's a CTranslate2 model
        # For CTranslate2 models, we need the local path where the model is stored
        # Assuming the model is downloaded to a local cache by Hugging Face Hub
        from huggingface_hub import snapshot_download
        # Download the entire repository and then specify the subfolder path
        local_repo_dir = snapshot_download(repo_id=hf_repo)
        model_path = Path(local_repo_dir) / subfolder

        model = ctranslate2.Translator(str(model_path), device=device)
        # For CTranslate2 models, the tokenizer is still from transformers
        # We assume the tokenizer config is still available at the same HF repo path
        tokenizer = AutoTokenizer.from_pretrained(hf_repo, subfolder=subfolder)
        is_ctranslate2 = True
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(hf_repo, subfolder=subfolder)
        tokenizer = AutoTokenizer.from_pretrained(hf_repo, subfolder=subfolder)
        model.to(device)
        model.eval()
        is_ctranslate2 = False

    predictions = []
    latencies = []

    console.print(f"[cyan]Running inference on {subfolder} model...[/cyan]")
    with torch.no_grad() if not is_ctranslate2 else ExitStack(): # No grad context for ctranslate2
        for item in test_data:
            lang_tag = f"<2{item['language']}>"
            input_text = f"{lang_tag} {item['input_text']}"

            if is_ctranslate2:
                # CTranslate2 expects pre-tokenized input (list of tokens)
                tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(input_text))
                # CTranslate2 models often have a different target prefix structure
                # For mT5, it expects a target prefix based on the language tag
                target_prefix = [lang_tag]

                start_time = time.time()
                # CTranslate2 translate method
                results = model.translate_batch(
                    source=[tokens],
                    target_prefix=[target_prefix],
                    max_decoding_length=64, # Changed from max_seq_len to max_decoding_length
                    beam_size=4,
                    num_hypotheses=1
                )
                latency = (time.time() - start_time) * 1000  # ms
                latencies.append(latency)

                # Decode the output from CTranslate2
                pred_tokens = results[0].hypotheses[0]
                # Remove any special tokens from CTranslate2 output that might be left
                pred = tokenizer.decode(tokenizer.convert_tokens_to_ids(pred_tokens), skip_special_tokens=True)

            else:
                inputs = tokenizer(input_text, return_tensors="pt", padding=True).to(device)

                start_time = time.time()
                outputs = model.generate(
                    **inputs,
                    max_length=64,
                    num_beams=4,
                    early_stopping=True
                )
                latency = (time.time() - start_time) * 1000  # ms
                latencies.append(latency)

                decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
                # Remove language tag if present
                if decoded.startswith("<2"):
                    decoded = " ".join(decoded.split()[1:])
                pred = decoded

            # Ensure language tag is removed from all predictions for consistent metric calculation
            if pred.startswith(lang_tag):
                pred = pred[len(lang_tag):].strip()
            predictions.append(pred)

    avg_latency = np.mean(latencies)
    throughput = 1000 / avg_latency  # samples per second

    return avg_latency, throughput, predictions

def calculate_metrics(predictions: List[str], references: List[str]) -> Dict:
    """Calculate CER and WER metrics"""
    cer_metric = load_metric("cer")
    wer_metric = load_metric("wer")

    cer = cer_metric.compute(predictions=predictions, references=references)
    wer = wer_metric.compute(predictions=predictions, references=references)

    # Character-level accuracy
    correct = 0
    total = 0
    for pred, ref in zip(predictions, references):
        min_len = min(len(pred), len(ref))
        for i in range(min_len):
            if pred[i] == ref[i]:
                correct += 1
        total += max(len(pred), len(ref))

    char_acc = (correct / total * 100) if total > 0 else 0

    return {
        "cer": cer * 100,  # Convert to percentage
        "wer": wer * 100,
        "char_accuracy": char_acc
    }

from contextlib import ExitStack # Added for ctranslate2 no_grad context

def main():
    parser = argparse.ArgumentParser(description="Benchmark multilingual transliteration models from HuggingFace")
    parser.add_argument("--hf_repo", type=str, default="kishankumar007/multilingual-transliteration-demo",
                       help="HuggingFace repository name")
    parser.add_argument("--model1_subfolder", type=str, default="mt5-multilingual-aksharantar",
                       help="Subfolder name for first model")
    parser.add_argument("--model2_subfolder", type=str, default="mt5-final-ct2",
                       help="Subfolder name for second model")
    parser.add_argument("--test_data", type=str, default="multilingual_test.jsonl",
                       help="Path to test JSONL file")
    parser.add_argument("--num_samples", type=int, default=500,
                       help="Number of test samples to use")
    parser.add_argument("--device", type=str, default="cuda",
                       choices=["cuda", "cpu"],
                       help="Device to run inference on")
    parser.add_argument("--output_json", type=str, default="benchmark_results.json",
                       help="Output JSON file for results")
    # Fix: Pass an empty list to parse_args() to ignore IPython-specific arguments
    args = parser.parse_args([])

    # Check device availability
    if args.device == "cuda" and not torch.cuda.is_available():
        console.print("[yellow]CUDA not available, switching to CPU[/yellow]")
        args.device = "cpu"

    # Load test data
    console.print(f"[cyan]Loading {args.num_samples} test samples...[/cyan]")
    test_data = load_test_data(Path(args.test_data), args.num_samples)
    references = [item["target_text"] for item in test_data]

    # Benchmark first model
    console.print(f"\n[bold cyan]═══ Benchmarking {args.model1_subfolder} Model ═══[/bold cyan]")
    model1_latency, model1_throughput, model1_predictions = benchmark_hf_model(
        args.hf_repo, args.model1_subfolder, test_data, args.device
    )
    model1_metrics = calculate_metrics(model1_predictions, references)

    # Benchmark second model
    console.print(f"\n[bold cyan]═══ Benchmarking {args.model2_subfolder} Model ═══[/bold cyan]")
    model2_latency, model2_throughput, model2_predictions = benchmark_hf_model(
        args.hf_repo, args.model2_subfolder, test_data, args.device
    )
    model2_metrics = calculate_metrics(model2_predictions, references)

    # Calculate improvements (model2 vs model1)
    speed_gain = ((model1_latency - model2_latency) / model1_latency) * 100 if model1_latency > 0 else 0
    throughput_gain = ((model2_throughput - model1_throughput) / model1_throughput) * 100 if model1_throughput > 0 else 0

    # Display results
    console.print("\n[bold green]══════════════════════════════════════════════════════[/bold green]")
    console.print("[bold green]                  BENCHMARK RESULTS                     [/bold green]")
    console.print("[bold green]══════════════════════════════════════════════════════[/bold green]\n")

    # Performance Table
    perf_table = Table(title="⚡ Performance Comparison", show_header=True)
    perf_table.add_column("Metric", style="cyan")
    perf_table.add_column(f"{args.model1_subfolder}", style="yellow")
    perf_table.add_column(f"{args.model2_subfolder}", style="green")
    perf_table.add_column("Difference", style="bold magenta")

    perf_table.add_row(
        "Avg Latency (ms)",
        f"{model1_latency:.2f}",
        f"{model2_latency:.2f}",
        f"{speed_gain:+.1f}% {'faster' if speed_gain > 0 else 'slower'} ⚡"
    )
    perf_table.add_row(
        "Throughput (samples/s)",
        f"{model1_throughput:.2f}",
        f"{model2_throughput:.2f}",
        f"{throughput_gain:+.1f}% ​🚀"
    )

    console.print(perf_table)

    # Quality Table
    quality_table = Table(title="📊 Quality Metrics", show_header=True)
    quality_table.add_column("Metric", style="cyan")
    quality_table.add_column(f"{args.model1_subfolder}", style="yellow")
    quality_table.add_column(f"{args.model2_subfolder}", style="green")
    quality_table.add_column("Difference", style="magenta")

    quality_table.add_row(
        "CER (%)",
        f"{model1_metrics['cer']:.2f}",
        f"{model2_metrics['cer']:.2f}",
        f"{model2_metrics['cer'] - model1_metrics['cer']:+.2f}"
    )
    quality_table.add_row(
        "WER (%)",
        f"{model1_metrics['wer']:.2f}",
        f"{model2_metrics['wer']:.2f}",
        f"{model2_metrics['wer'] - model1_metrics['wer']:+.2f}"
    )
    quality_table.add_row(
        "Char Accuracy (%)",
        f"{model1_metrics['char_accuracy']:.2f}",
        f"{model2_metrics['char_accuracy']:.2f}",
        f"{model2_metrics['char_accuracy'] - model1_metrics['char_accuracy']:+.2f}"
    )

    console.print(quality_table)

    # Save results to JSON
    results = {
        "benchmark_config": {
            "num_samples": args.num_samples,
            "device": args.device,
            "hf_repo": args.hf_repo,
            "model1_subfolder": args.model1_subfolder,
            "model2_subfolder": args.model2_subfolder,
        },
        "model1": {
            "subfolder": args.model1_subfolder,
            "latency_ms": float(model1_latency),
            "throughput_samples_per_sec": float(model1_throughput),
            "metrics": {
                "cer": float(model1_metrics['cer']),
                "wer": float(model1_metrics['wer']),
                "char_accuracy": float(model1_metrics['char_accuracy'])
            }
        },
        "model2": {
            "subfolder": args.model2_subfolder,
            "latency_ms": float(model2_latency),
            "throughput_samples_per_sec": float(model2_throughput),
            "metrics": {
                "cer": float(model2_metrics['cer']),
                "wer": float(model2_metrics['wer']),
                "char_accuracy": float(model2_metrics['char_accuracy'])
            }
        },
        "comparison": {
            "speed_gain_percent": float(speed_gain),
            "throughput_gain_percent": float(throughput_gain),
            "quality_diff_cer": float(model2_metrics['cer'] - model1_metrics['cer']),
            "quality_diff_wer": float(model2_metrics['wer'] - model1_metrics['wer']),
            "quality_diff_char_accuracy": float(model2_metrics['char_accuracy'] - model1_metrics['char_accuracy'])
        }
    }

    with open(args.output_json, 'w') as f:
        json.dump(results, f, indent=2)

    console.print(f"\n[green]✓ Results saved to {args.output_json}[/green]")
    console.print(f"\n[bold green]☛ Summary: Model comparison completed![/bold green]")

if __name__ == "__main__":
    main()
