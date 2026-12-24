<p align="center">
  <img src="assets/narwhal.svg" width="160" alt="">
</p>

<h1 align="center">FinePrint</h1>

<p align="center"><b>Read the fine print of any Hugging Face model.</b></p>

<p align="center">
Every popular model gets hundreds of copies, quants and fine-tunes, and their model cards
don't always tell the truth. FinePrint compares a model with its base and tells you, in
plain words, what was actually changed, in a few seconds and without downloading it.
</p>

<p align="center">
<a href="https://fineprint-wayv.onrender.com"><b>Try it in your browser →</b></a>
&nbsp;·&nbsp; <a href="https://huggingface.co/spaces/victoria-lpt/fineprint">on Hugging Face Spaces</a><br>
<sub>Free hosting: the first visit after a quiet spell can take a minute to wake up.</sub>
</p>

<p align="center">
  <img src="assets/screenshot.png" width="480"
       alt="FinePrint showing a LoRA fine-tune of SmolLM2-135M-Instruct, with confidence bars and change per layer">
</p>

## What it tells you

| You'll see | What it means |
|---|---|
| **Exact copy** | Byte-for-byte the same files as the base. |
| **Same weights** | Re-saved or renamed, maybe with a resized vocabulary, but no weight changed. |
| **Precision change / quantized copy** | Same model stored in fewer bits: smaller, slightly less accurate, no training. |
| **Light fine-tune (LoRA)** | A small low-rank adapter merged in. Changes style more than knowledge. |
| **Fine-tune** (light / moderate / heavy) | The model was trained further. Shows where it changed most. |
| **Merge** | A blend of several fine-tuned models, e.g. made with mergekit. |
| **Vocabulary-extended fine-tune** | New tokens added and trained, typical for a new language. |
| **Doesn't match the base** | The weights are unrelated to the base the model card names. |
| **LoRA add-on** | A separate LoRA file that needs its base to run. Shows which layers it adjusts and how strongly. |
| **Can't compare** | The main weights don't line up with the base, as in a 4-bit MLX copy. |

It also checks the label. If a model is listed as a fine-tune but nothing was changed,
or its card calls it a quantized copy when it was trained, you get a warning:

<p>
  <img src="assets/narwhal-happy.svg" width="56" alt="" align="absmiddle"> label matches the weights
  &nbsp;&nbsp;
  <img src="assets/narwhal-suspicious.svg" width="56" alt="" align="absmiddle"> label is misleading
  &nbsp;&nbsp;
  <img src="assets/narwhal-alarmed.svg" width="56" alt="" align="absmiddle"> label is false
</p>

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/victoria-lpt/fineprint.git
cd fineprint
uv run fineprint diff HuggingFaceTB/SmolLM2-135M-Instruct
```

`diff` compares a model with the base named in its model card. You can also name the base
yourself or point it at local folders:

```bash
uv run fineprint diff some-user/some-model org/base-model
uv run fineprint diff ./my-finetune ./base-model
uv run fineprint diff some-user/some-model --details   # evidence and per-tensor numbers
uv run fineprint diff some-user/some-model --json      # machine-readable report
uv run fineprint info some-user/some-model             # files, tensors, size
uv run --extra web fineprint serve                     # the web page, on localhost:7860
```

Private or gated models use your Hugging Face token (`HF_TOKEN` or `hf auth login`).

## How it works

- **No downloads.** Model files store a table of contents at the start, and the Hub serves
  byte ranges. FinePrint reads that table and a few rows from each weight matrix, usually
  under 10 MB even for very large models.
- **Same rows, both models.** It samples the same rows from the model and its base, so the
  differences line up exactly.
- **Separate LoRA files.** It reads the LoRA's small matrices and a few rows of the base,
  usually 10–20 MB, and works out the change without merging them.
- **Readable evidence.** It looks at how much each part of the model moved, whether the
  change is low-rank (the signature of a LoRA adapter) and whether only the number format
  changed. Then it explains the result in one sentence.
- **Rules first, then a small model.** Copies, re-saves and quantized copies are clear-cut
  and handled by rules. For trained models, a small classifier trained on synthetic
  derivatives tells LoRA, full fine-tunes, merges and targeted edits apart and says how
  sure it is. A merge that averages its parts evenly looks just like a fine-tune, so those
  are reported as fine-tunes.
