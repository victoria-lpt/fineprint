# FinePrint

Read the fine print of any Hugging Face model.

FinePrint compares a model with its base and shows what was actually changed. It reads a
few MB of weights over HTTP range requests instead of downloading the model.

```bash
uv run fineprint info HuggingFaceTB/SmolLM2-135M-Instruct
uv run fineprint diff HuggingFaceTB/SmolLM2-135M-Instruct   # compares with the declared base
```

Local folders with `.safetensors` files work too.
