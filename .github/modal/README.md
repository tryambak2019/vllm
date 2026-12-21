# Cohere2 Vision Modal validation

The GitHub workflow builds the existing vLLM `test-deps` and `test` Docker
stages separately. Both export BuildKit caches to GHCR, so dependency and wheel
layers are reused by later commits. The final commit-addressed image is imported
into Modal as a named image; importing it does not allocate a GPU.

Configure these secrets in the `tryambak2019/vllm` fork:

- GitHub Actions secrets `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.
- A Modal secret named `ghcr-vllm-pull` containing `REGISTRY_USERNAME` and a
  read-only `REGISTRY_PASSWORD` for GHCR.

GitHub's workflow token remains inside GitHub Actions and is used only to push
the image and BuildKit caches to GHCR. Model and dataset downloads are retained
in the `cohere2-vision-cache` Modal volume for later GPU runs.

After the workflow completes, explicitly start the GPU validation with:

```bash
COHERE2_MODAL_IMAGE_TAG=<github-commit-sha> \
COHERE2_MODAL_GPU=L4 \
uvx --from modal==1.7.1 modal run .github/modal/cohere2_vision_ppl.py
```

The command runs both `mm_device_do_normalize` PPL cases. Merely pushing the
branch builds and imports the image but never allocates a GPU.
