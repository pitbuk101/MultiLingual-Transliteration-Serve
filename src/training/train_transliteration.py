import json
from pathlib import Path
from typing import List, Dict, Any
from collections import defaultdict

import torch
import typer
from datasets import Dataset
from rich.console import Console
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

console = Console()
app = typer.Typer(add_completion=False)

def load_jsonl_balanced(path: Path, max_examples: int = None) -> Dataset:
    """Load JSONL with balanced sampling across languages"""
    all_data = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_data.append(json.loads(line))
    
    if max_examples:
        # Group by language
        lang_data = defaultdict(list)
        for item in all_data:
            lang_data[item['language']].append(item)
        
        # Sample equally from each language
        per_lang = max_examples // len(lang_data)
        data = []
        for lang, items in lang_data.items():
            sampled = items[:per_lang] if len(items) >= per_lang else items
            data.extend(sampled)
            console.print(f"[green]  {lang}: {len(sampled)} examples[/green]")
        
        return Dataset.from_list(data)
    
    return Dataset.from_list(all_data)

def print_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        console.print(f"[yellow]GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved[/yellow]")

@app.command()
def main(
    languages: List[str] = typer.Option(..., "--languages", "-l"),
    data_dir: str = typer.Option("data/processed", "--data_dir"),
    model_name: str = typer.Option("google/mt5-small", "--model_name"),
    output_dir: str = typer.Option("models/mt5-final", "--output_dir"),
    max_train_examples: int = typer.Option(800000, "--max_train_examples"),
    batch_size: int = typer.Option(80, "--batch_size"),
    gradient_accumulation: int = typer.Option(2, "--gradient_accumulation"),
    learning_rate: float = typer.Option(3e-4, "--learning_rate"),
    num_epochs: int = typer.Option(1, "--num_epochs"),
) -> None:
    """Train transliteration model without any evaluation"""
    
    # Parse languages
    langs = []
    for item in languages:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                langs.append(part)
    
    console.print(f"[bold cyan]Training for languages: {', '.join(langs)}[/bold cyan]")
    console.print(f"[bold cyan]Max training examples: {max_train_examples:,}[/bold cyan]")
    
    # Load data
    train_path = Path(data_dir) / "multilingual_train.jsonl"
    console.print(f"[cyan]Loading training data from {train_path}...[/cyan]")
    train_ds = load_jsonl_balanced(train_path, max_train_examples)
    console.print(f"[green]Loaded {len(train_ds):,} training examples[/green]")
    
    # Initialize tokenizer
    console.print(f"[cyan]Loading tokenizer from {model_name}...[/cyan]")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Add language tokens
    new_tokens = [f"<2{lang}>" for lang in langs]
    tokenizer.add_tokens(new_tokens)
    console.print(f"[green]Added language tokens: {new_tokens}[/green]")
    
    # Tokenize dataset
    def preprocess_function(batch: Dict[str, List[str]]) -> Dict[str, Any]:
        inputs = [
            f"<2{lang}> {text}" 
            for text, lang in zip(batch["input_text"], batch["language"])
        ]
        
        model_inputs = tokenizer(
            inputs,
            max_length=64,
            truncation=True,
            padding=False,
        )
        
        labels = tokenizer(
            batch["target_text"],
            max_length=64,
            truncation=True,
            padding=False,
        )
        
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    
    console.print("[cyan]Tokenizing dataset...[/cyan]")
    train_tokenized = train_ds.map(
        preprocess_function,
        batched=True,
        num_proc=4,
        remove_columns=train_ds.column_names,
        desc="Tokenizing"
    )
    train_tokenized = train_tokenized.shuffle(seed=42)
    console.print(f"[green]Tokenization complete[/green]")
    
    # Load model
    console.print(f"[cyan]Loading model from {model_name}...[/cyan]")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.resize_token_embeddings(len(tokenizer))
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    console.print(f"[green]Model loaded on {device}[/green]")
    print_gpu_memory()
    
    # Calculate training steps
    effective_batch_size = batch_size * gradient_accumulation
    total_steps = (len(train_tokenized) // effective_batch_size) * num_epochs
    console.print(f"[cyan]Total training steps: {total_steps:,}[/cyan]")
    console.print(f"[cyan]Effective batch size: {effective_batch_size}[/cyan]")
    
    # Training arguments - NO EVALUATION
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation,
        learning_rate=learning_rate,
        warmup_ratio=0.05,
        weight_decay=0.01,
        
        # Logging only
        logging_dir=f"{output_dir}/logs",
        logging_steps=50,
        
        # Save checkpoints
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=3,
        
        # NO EVALUATION
        eval_strategy="no",
        do_eval=False,
        
        # Optimization
        bf16=torch.cuda.is_available(),
        dataloader_num_workers=8,
        dataloader_pin_memory=True,
        gradient_checkpointing=True,
        optim="adafactor",
        max_grad_norm=0.5,
        
        # Avoid crashes
        logging_nan_inf_filter=True,
        skip_memory_metrics=True,
        report_to="none",  # Don't report to tensorboard/wandb
    )
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        padding="longest",
    )
    
    # Create trainer WITHOUT eval dataset
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=None,  # NO EVAL DATASET
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=None,  # NO METRICS
    )
    
    # Train
    console.print("[bold green]Starting training...[/bold green]")
    print_gpu_memory()
    
    try:
        trainer.train()
        console.print("[bold green]✓ Training completed successfully![/bold green]")
    except Exception as e:
        console.print(f"[bold red]✗ Training failed: {e}[/bold red]")
        raise
    
    # Save model
    console.print(f"[cyan]Saving model to {output_dir}...[/cyan]")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Save training info
    info = {
        "model_name": model_name,
        "languages": langs,
        "train_examples": len(train_tokenized),
        "epochs": num_epochs,
        "batch_size": batch_size,
        "gradient_accumulation": gradient_accumulation,
        "effective_batch_size": effective_batch_size,
        "learning_rate": learning_rate,
        "total_steps": total_steps,
        "note": "Training completed without evaluation. Run separate evaluation with benchmark_model.py"
    }
    
    with open(f"{output_dir}/training_info.json", "w") as f:
        json.dump(info, f, indent=2)
    
    console.print(f"[bold green]✓ Model saved to {output_dir}[/bold green]")
    console.print("[bold yellow]⚠️  Evaluation was skipped to avoid crashes[/bold yellow]")
    console.print("[bold yellow]⚠️  Run evaluation separately using benchmark_model.py[/bold yellow]")
    print_gpu_memory()

if __name__ == "__main__":
    app()