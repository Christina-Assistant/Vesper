# Vesper

Vesper is a Candle-based Rust inference runtime.

## Run

```powershell
cargo run
```

The current implementation provides CPU/GPU device selection and a Candle smoke test.
Model architecture and weight loading will be added when the target model format is selected.

## Training

Training uses PyTorch, while Rust/Candle remains the inference runtime.

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
py training\train.py --data data\train.csv --target target_column
```

The script trains a configurable MLP and exports weights to `models/vesper.safetensors`
plus architecture metadata to `models/vesper.json`.

## Rust and React/Flutter code generation

Generate a starter code dataset:

```powershell
py training\generate_code_data.py --copies 300
```

Fine-tune a code model with LoRA:

```powershell
pip install -r requirements.txt
py training\code_train.py --data data\code_train.csv --epochs 3
```

The base model cache is stored under `C:\Vesper-model\huggingface`; adapter weights
and checkpoints are stored under `C:\Vesper-model\vesper-code` by default. Override
`HF_HOME` before launching if you want to use another cache location.

The generated dataset and script cover Rust, React/TypeScript, and Flutter/Dart.
