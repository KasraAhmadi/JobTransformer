Drop the trained classifier checkpoint here (HF format: config.json,
model.safetensors, tokenizer files -- matches JobTransformer's
outputs/best/ layout). The service picks it up automatically on next
restart, or on the next /evaluate call if it wasn't loaded at startup.

Override the location instead via the CLASSIFIER_MODEL_DIR env var.
