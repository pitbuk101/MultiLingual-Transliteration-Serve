import json
import os
import tempfile
import zipfile
import io
import requests
from pathlib import Path
from typing import List

import datasets
import typer
from rich.console import Console
from rich.progress import track

console = Console()
app = typer.Typer(add_completion=False)

def clean_json_file(src_path: str, dest_path: str):
    """
    Clean the raw JSONL data by converting field names and saving to a new JSONL file.
    """
    cleaned = []
    with open(src_path, "r", encoding="utf-8") as f_in:
        for line in f_in:
            if line.strip():
                item = json.loads(line)
                # Map keys from original dataset to unified keys
                if "english word" in item and "native word" in item:
                    cleaned.append({
                        "input_text": item["english word"].strip(),
                        "target_text": item["native word"].strip(),
                    })

    with open(dest_path, "w", encoding="utf-8") as f_out:
        for obj in cleaned:
            f_out.write(json.dumps(obj, ensure_ascii=False) + "\n")


@app.command()
def main(
    languages: List[str] = typer.Option(
        ...,
        "--languages",
        "-l",
        help="List of Aksharantar language codes, e.g. hin ben tam",
    ),
    output_dir: str = typer.Option(
        "data/processed",
        "--output_dir",
        "-o",
        help="Directory to write processed JSONL files.",
    ),
    max_samples_per_lang: int = typer.Option(
        0,
        "--max_samples_per_lang",
        help="Optional cap on samples per language (0 = use all).",
    ),
) -> None:
    """
    Download and preprocess the Aksharantar transliteration dataset for a set of Indic languages.

    For each language, this script:
    - Downloads and unzips the full dataset from Hugging Face
    - Cleans and converts it to unified schema with fields: `input_text`, `target_text`
    - Splits into train/validation/test splits manually
    - Writes language‑specific and multilingual JSONL files
    """
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    combined_splits = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for lang in languages:
        console.print(f"[bold cyan]Processing language:[/bold cyan] {lang}")
        lang_dir = output_root / lang
        lang_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Download zip file directly from HF repo for the language
            url = f"https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/main/{lang}.zip"
            resp = requests.get(url)
            resp.raise_for_status()

            tmpdir = tempfile.mkdtemp()
            with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zip_ref:
                zip_ref.extractall(tmpdir)

            console.print(f"[green]Extracted dataset files for {lang} to temporary dir.[/green]")

            clean_dir = os.path.join(tmpdir, "cleaned")
            os.makedirs(clean_dir, exist_ok=True)

            # Clean raw json files (train/valid/test)
            clean_json_file(os.path.join(tmpdir, f"{lang}_train.json"), os.path.join(clean_dir, "train.json"))
            clean_json_file(os.path.join(tmpdir, f"{lang}_valid.json"), os.path.join(clean_dir, "valid.json"))
            clean_json_file(os.path.join(tmpdir, f"{lang}_test.json"), os.path.join(clean_dir, "test.json"))

            # Load cleaned dataset splits
            dataset = datasets.load_dataset(
                "json",
                data_files={
                    "train": os.path.join(clean_dir, "train.json"),
                    "validation": os.path.join(clean_dir, "valid.json"),
                    "test": os.path.join(clean_dir, "test.json"),
                },
            )

            for split_key in ["train", "validation", "test"]:
                split_ds = dataset[split_key]

                if max_samples_per_lang and max_samples_per_lang > 0:
                    split_ds = split_ds.select(range(min(max_samples_per_lang, len(split_ds))))

                records = []
                for ex in track(split_ds, description=f"{lang} - {split_key}"):
                    src = ex.get("input_text")
                    tgt = ex.get("target_text")

                    if src is None or tgt is None:
                        continue

                    record = {
                        "input_text": src.strip(),
                        "target_text": tgt.strip(),
                        "language": lang,
                    }
                    records.append(record)
                    combined_splits[split_key].append(record)

                out_path = lang_dir / f"{split_key}.jsonl"
                with out_path.open("w", encoding="utf-8") as f_out:
                    for r in records:
                        f_out.write(json.dumps(r, ensure_ascii=False) + "\n")

                console.print(f"[green]Saved {len(records)} examples for {lang} / {split_key} -> {out_path}[/green]")

        except Exception as e:
            console.print(f"[red]Failed to load dataset for {lang}: {e}[/red]")

    # Write combined multilingual files
    for split_key, records in combined_splits.items():
        out_path = output_root / f"multilingual_{split_key}.jsonl"
        with out_path.open("w", encoding="utf-8") as f_out:
            for r in records:
                f_out.write(json.dumps(r, ensure_ascii=False) + "\n")
        console.print(f"[bold green]Saved {len(records)} multilingual examples for {split_key} -> {out_path}[/bold green]")


if __name__ == "__main__":
    app()
