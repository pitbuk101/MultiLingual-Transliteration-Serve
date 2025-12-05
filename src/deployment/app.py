import gradio as gr
import ctranslate2
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import time
import torch
from pathlib import Path
from huggingface_hub import snapshot_download

HF_REPO = "kishankumar007/multilingual-transliteration-demo"

MODEL_OPTIONS = {
    "mt5-multilingual-aksharantar": "mt5-multilingual-aksharantar",
    "mt5-final-ct2": "mt5-final-ct2"
}

loaded_models = {}
current_model = None
current_tokenizer = None
current_model_name = None
is_ctranslate2 = False
device = "cpu"

def load_model(model_subfolder):
    global current_model, current_tokenizer, current_model_name, is_ctranslate2
    
    if model_subfolder in loaded_models:
        info = loaded_models[model_subfolder]
        current_model = info["model"]
        current_tokenizer = info["tokenizer"]
        is_ctranslate2 = info["is_ctranslate2"]
        current_model_name = model_subfolder
        return True
    
    try:
        if "ct2" in model_subfolder.lower():
            local_dir = snapshot_download(
                repo_id=HF_REPO,
                allow_patterns=[f"{model_subfolder}/*"]
            )
            model_path = Path(local_dir) / model_subfolder

            model = ctranslate2.Translator(str(model_path), device=device, compute_type="int8")
            tokenizer = AutoTokenizer.from_pretrained(HF_REPO, subfolder=model_subfolder)
            is_ctranslate2 = True
        else:
            model = AutoModelForSeq2SeqLM.from_pretrained(HF_REPO, subfolder=model_subfolder)
            tokenizer = AutoTokenizer.from_pretrained(HF_REPO, subfolder=model_subfolder)
            model.to(device)
            model.eval()
            is_ctranslate2 = False
        
        loaded_models[model_subfolder] = {
            "model": model,
            "tokenizer": tokenizer,
            "is_ctranslate2": is_ctranslate2
        }

        current_model = model
        current_tokenizer = tokenizer
        current_model_name = model_subfolder
        return True
    
    except Exception as e:
        print("Error:", e)
        return False

# Load default
load_model("mt5-final-ct2")

LANGUAGES = {
    "Hindi (हिन्दी)": "hin",
    "Bengali (বাংলা)": "ben",
    "Tamil (தமிழ்)": "tam"
}

def transliterate(text, source_lang, model_choice):
    global current_model, current_tokenizer, current_model_name

    if model_choice != current_model_name:
        load_model(model_choice)

    lang_tag = f"<2{LANGUAGES[source_lang]}>"
    input_text = f"{lang_tag} {text}"

    start = time.time()

    if is_ctranslate2:
        tokens = current_tokenizer.convert_ids_to_tokens(
            current_tokenizer.encode(input_text)
        )
        results = current_model.translate_batch([tokens], beam_size=4)
        output_tokens = results[0].hypotheses[0]
        text_out = current_tokenizer.decode(
            current_tokenizer.convert_tokens_to_ids(output_tokens),
            skip_special_tokens=True
        )
    else:
        inputs = current_tokenizer(input_text, return_tensors="pt").to(device)
        outputs = current_model.generate(**inputs, max_length=128)
        text_out = current_tokenizer.decode(outputs[0], skip_special_tokens=True)

    if text_out.startswith("<2"):
        text_out = " ".join(text_out.split()[1:])

    return text_out, f"{(time.time() - start)*1000:.2f} ms"

demo = gr.Interface(
    fn=transliterate,
    inputs=[
        gr.Textbox(label="Input"),
        gr.Dropdown(list(LANGUAGES.keys()), label="Language"),
        gr.Dropdown(list(MODEL_OPTIONS.keys()), label="Model")
    ],
    outputs=[
        gr.Textbox(label="Output"),
        gr.Textbox(label="Inference Time")
    ]
)

if __name__ == "__main__":
    demo.launch(ssr_mode=False)
