# JobTransformer

Monorepo for the resume/JD job-matching pipeline: a fine-tuned classifier, the
service that runs it, and the job-search operations tooling around it.

## Layout

- **`training/`** — fine-tunes `Alibaba-NLP/gte-reranker-modernbert-base` as a
  cross-encoder 3-class resume↔JD fit classifier (`No Fit` / `Potential Fit` /
  `Good Fit`). Model weights under `training/outputs/` are tracked via Git LFS.
  See `training/README.md`.

  ```bash
  cd training && ./run.sh
  ```

- **`resume-service/`** — FastAPI service serving two models: the classifier
  above (`CLASSIFIER_MODEL_DIR`) and a Qwen3.5 generator for resume/cover-letter
  text generation, plus a PDF rendering pipeline. Runs as the `resume-service`
  systemd unit (`resume-service/deploy/resume-service.service`).

  ```bash
  cd resume-service
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
  sudo cp deploy/resume-service.service /etc/systemd/system/
  sudo systemctl daemon-reload && sudo systemctl restart resume-service
  ```

- **`career-ops/`** — job-search operations CLI toolkit (application tracking,
  scanning, tailoring, follow-ups). Runs via Docker Compose, not a systemd
  service.

  ```bash
  cd career-ops && docker compose up -d
  docker compose exec career-ops bash
  ```

## Git LFS

Model weight files (`*.safetensors`, `*.bin`, `*.pt`, `*.pth`) are tracked via
[Git LFS](https://git-lfs.com) — run `git lfs install` once after cloning, and
make sure `git-lfs` is installed (`apt install git-lfs`) before `git clone`/`pull`.
