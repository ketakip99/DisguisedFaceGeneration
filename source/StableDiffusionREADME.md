# FaceTrace

## Stable Diffusion v1.5 model files

The application expects a **Diffusers-format Stable Diffusion v1.5 model** in a
folder named exactly:

```text
stable-diffusion v1-5/
```


### Recommended download

Download the model from Hugging Face:

<https://huggingface.co/runwayml/stable-diffusion-v1-5>

You may need to accept the model license and sign in to Hugging Face first.
Using the Hugging Face CLI is the easiest way to restore the required files:

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli login
huggingface-cli download runwayml/stable-diffusion-v1-5 \
  --local-dir "stable-diffusion v1-5"
```

Alternatively, download the repository files from the Hugging Face page and
place them in the folder manually.

### Required folder contents

For the current FaceTrace application, these files and folders are required:

```text
stable-diffusion v1-5/
├── model_index.json
├── scheduler/
│   └── scheduler_config.json
├── text_encoder/
│   ├── config.json
│   └── model.safetensors
├── tokenizer/
│   ├── merges.txt
│   ├── special_tokens_map.json
│   ├── tokenizer_config.json
│   └── vocab.json
├── unet/
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors
└── vae/
    ├── config.json
    └── diffusion_pytorch_model.safetensors
```

The large files are the model weights. They are not source-code files and must
be downloaded as real files; Git LFS pointer files are not sufficient.

### Optional files

These files are **not required** by the current application because it creates
the pipeline with `safety_checker=None`:

```text
feature_extractor/
safety_checker/
```

The original checkpoint files below are also optional and are not needed by
`StableDiffusionImg2ImgPipeline.from_pretrained(...)`:

```text
v1-5-pruned-emaonly.safetensors
v1-5-pruned.safetensors
v1-inference.yaml
```

Do not download both original checkpoints unless another workflow specifically
needs them. They take several additional gigabytes of storage.

### Download checklist

Before running the application, verify that:

1. The folder name is exactly `stable-diffusion v1-5`.
2. The folder contains `model_index.json`.
3. `unet/diffusion_pytorch_model.safetensors`,
   `text_encoder/model.safetensors`, and
   `vae/diffusion_pytorch_model.safetensors` exist and are large binary files.
4. The path in `source/combined.py` points to the local folder. Update
   `model_path` if the project is moved.

The model is large (roughly 4 GB even without optional files), so downloading
it only when needed is expected.
