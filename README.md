# CS523 GenImage detector comparison

Özyeğin University · Yiğit Karaağaç and Fulya Türkmenoğlu · Track A

Train on Stable Diffusion v1.4 and measure generalization to ADM, BigGAN, and Midjourney, sensitivity to common image corruptions, and computational cost. The binary labels are real photograph (0) and generated image (1). A real photograph retains the generator comparison cohort supplied by GenImage.

## Environment

Run the commands from the project root with Python 3.10–3.12. The CAST pilot used Python 3.10.12. On macOS, an arm64 Python 3.11 environment supports the CPU path.

```bash
mkdir -p .cache/tmp .cache/pip .cache/weights
export TMPDIR="$PWD/.cache/tmp" PIP_CACHE_DIR="$PWD/.cache/pip"
export HF_HOME="$PWD/.cache/weights/hf-home" HF_HUB_DISABLE_XET=1
export PYTHONDONTWRITEBYTECODE=1

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.txt
```

FFT/SVM and the analysis commands use this environment. For the two pretrained models, install the vision requirements and the appropriate PyTorch build.

```bash
.venv/bin/python -m pip install -r requirements-vision.txt
# Linux CPU
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.6.0 torchvision==0.21.0
# Apple silicon, use the standard PyPI wheels
# .venv/bin/python -m pip install torch==2.6.0 torchvision==0.21.0
```

On CAST the CUDA environment can coexist with the CPU environment.

```bash
python3 -m venv .venv-cuda
.venv-cuda/bin/python -m pip install -r requirements-vision.txt
.venv-cuda/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0 torchvision==0.21.0
.venv-cuda/bin/python -m pip check
```

The pretrained vision weights are TorchVision ResNet-50 IMAGENET1K_V2 and OpenAI CLIP ViT-B/32 at safetensors revision bfc19449bc6f18c54292b85378cbccc3ad91a24e. The first online model run fills .cache/weights. After both weights load, HF_HUB_OFFLINE=1 uses the existing CLIP snapshot. [TorchVision weights](https://docs.pytorch.org/vision/0.20/models/generated/torchvision.models.resnet50.html) · [CLIP revision](https://huggingface.co/openai/clip-vit-base-patch32/commit/bfc19449bc6f18c54292b85378cbccc3ad91a24e)

## Data and reproducibility

The acquisition command stages original encoded images and records original source IDs, shard and row, and source byte hashes. It verifies cached and downloaded Arrow shards against size and SHA-256 at GenImage Arrow revision 3f4b9f921a673be09a93b335ed728cea0c6ecf33. The acquisition audit lists per-shard label counts and filename class prefix coverage. GenImage official val maps to this project's held-out test. Project validation comes from SD v1.4 official train. The mirror's validation configuration is an alias for its test configuration. Use GenImage for non-commercial academic work under its upstream conditions. [GenImage](https://github.com/GenImage-Dataset/GenImage#dataset) · [Pinned mirror](https://huggingface.co/datasets/nebula/GenImage-arrow/tree/3f4b9f921a673be09a93b335ed728cea0c6ecf33) · [GenImage terms](https://github.com/GenImage-Dataset/GenImage/blob/main/License)

A separate pilot data root preserves the original candidate inventory after the main dataset grows. Its seed-42 manifest was checked byte for byte against the CAST pilot manifest.

```bash
.venv/bin/python -B -m cs523.acquire --profile pilot --data-root data/genimage-pilot
.venv/bin/python -B -m cs523.manifest --profile pilot --seed 42 \
  --data-root data/genimage-pilot --source-index data/genimage-pilot/source_index.jsonl \
  --output artifacts/pilot/manifest.csv
```

The pilot shard is 188 MB and contains 357 real and 330 generated images across 299 real and 285 generated filename class prefixes. Its manifest selects 200 images per class for training and 50 per class for validation. For an existing native folder tree, pass its location to --data-root and omit --source-index. The manifest builder accepts official train and val directories and the mirror test alias. Paths are relative to the data root.

Manifest audit, counts and original format/resolution tables sit alongside the CSV. The builder fully decodes and EXIF-orients each selected RGB image. Exact RGB hashes group duplicates. A 63-bit DCT perceptual hash with Hamming distance at most 6 proposes near-duplicates, verified using 32 × 32 RGB thumbnail RMSE at most 12. Groups stay within a project split. The audit reports any repeated real original shared by test generator cohorts. The near-duplicate audit covers decoded candidates and selected samples.

## Real pilot validation

```bash
.venv/bin/python -B -m cs523.run --manifest artifacts/pilot/manifest.csv \
  --data-root data/genimage-pilot --output-dir artifacts/pilot \
  --epochs 3 --batch-size 16 --cpu-threads 6
.venv/bin/python -B -m cs523.report \
  --predictions artifacts/pilot/predictions/validation/*.csv \
  --output-dir artifacts/pilot/report --bootstrap 1000
```

Fulya's CPU command from her project root uses the same 500 IDs after the pilot acquisition and manifest commands above. The FFT-only environment suffices.

```bash
.venv/bin/python -B -m cs523.run --manifest artifacts/pilot/manifest.csv \
  --data-root data/genimage-pilot --output-dir artifacts/fulya-pilot \
  --methods fft majority --cpu-threads 4
.venv/bin/python -B -m cs523.report \
  --predictions artifacts/fulya-pilot/predictions/validation/*.csv \
  --output-dir artifacts/fulya-pilot/report --bootstrap 1000
```

The verified CAST pilot produced eight prediction CSVs with the same 100 validation IDs each. Metrics are percentages.

| Method | Clean balanced accuracy | JPEG Q75 balanced accuracy | Clean ROC-AUC | JPEG Q75 ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| FFT + SVM | 65.00 | 61.00 | 70.28 | 58.16 |
| ResNet-50 | 63.00 | 61.00 | 70.44 | 67.08 |
| CLIP + logistic regression | 89.00 | 82.00 | 94.64 | 87.64 |
| Majority | 50.00 | 50.00 | 50.00 | 50.00 |

All real pilot photographs came from JPEG sources and all generated pilot images came from 512 × 512 PNG sources. A metadata-only diagnostic estimates generated-class frequencies in training rows by source format or by the original 512 × 512 indicator. On the 2,000-image main SD v1.4 validation set, the two indicators give 100.00% and 99.95% balanced accuracy, respectively. Excluding the 39 images exposed during the pilot leaves 1,961 validation images and yields 100.00% and 99.95%. The pixel detectors receive decoded RGB, and which encoding or resizing traces drive their predictions remains open.

On the same 50 generated pilot validation images, JPEG Q75 changed 10 FFT, 9 ResNet, and 10 CLIP predictions from generated to real. Each model recorded zero reverse changes for those images. The paired transition table also records the real-class changes and is generated for every evaluated corruption.

```bash
.venv/bin/python -B -m cs523.metadata_audit --manifest artifacts/main/manifest.csv \
  --exclude-validation-ids-from artifacts/pilot/manifest.csv \
  --output artifacts/main/metadata_shortcuts_excluding_pilot.csv
```

On castWave AMD EPYC 9354 CPU, FP32, six compute threads and batch size 16, clean validation throughput including decode and preprocessing was 142.7 images/s for FFT, 20.5 images/s for ResNet-50, and 39.3 images/s for CLIP. The clean FFT and CLIP extraction timing covers the forward feature pass, with classifier prediction timed separately. Training extraction took 2.54 s for 400 FFT examples, 10.04 s for 400 CLIP examples, and 23.29 s for the ResNet training and validation backbone passes together over 500 examples. The classifier or head fit took 0.37 s, 0.007 s and 0.040 s respectively, summed over the three ResNet head epochs.

The pilot figures and project-local failure examples are under artifacts/pilot/figures. Regenerate the figures from saved outputs.

```bash
.venv/bin/python -B -m cs523.figures --split validation \
  --metrics artifacts/pilot/report/metrics.csv --output-dir artifacts/pilot/figures \
  --errors artifacts/pilot/report/errors.csv --manifest artifacts/pilot/manifest.csv \
  --data-root data/genimage-pilot
```

## Frozen main protocol

Once the pilot and hyperparameter choices are complete, stage official evaluation data for the four selected generators. The acquisition plan reports transfer and peak additional space before downloading. The trial used 16 spread-out SD v1.4 training shards, including the pilot shard, and all 32 evaluation shards for the four generators. The source volumes are 7.60 GB for training shards and 14.39 GB for test shards. Caching and staging the original bytes can require approximately twice these volumes.

```bash
.venv/bin/python -B -m cs523.acquire --profile main-train --plan
.venv/bin/python -B -m cs523.acquire --profile main-train
.venv/bin/python -B -m cs523.acquire --profile test --plan
.venv/bin/python -B -m cs523.acquire --profile test
.venv/bin/python -B -m cs523.manifest --profile main --seed 42 \
  --data-root data/genimage --source-index data/genimage/source_index.jsonl \
  --output artifacts/main/manifest.csv
```

The target is 18,000 train, 2,000 validation, and 5,000 test per generator, balanced by label in every split and generator. The builder reports shortages explicitly. Counts can be set with --train-count, --validation-count, and --test-count for a documented fallback. The verified CAST manifest contains 40,000 unique IDs and all target counts. No selected duplicate group crosses a project split. The audit removed three training-source candidates with exact RGB matches in held-out data and found zero verified near-duplicate links. Among all staged test originals, four cross-generator pairs share identical source bytes. None of these pairs share a selected original in the final manifest. The source comparison is in artifacts/main/source_test_real_overlap.csv. The fit stage opens only SD v1.4 train and validation images.

Every method uses EXIF-oriented RGB, bilinear resize of the shorter edge to 224, and a 224 × 224 center crop. Apply each corruption independently after geometry and before normalization. JPEG uses quality 75 or 50, 4:2:0 chroma subsampling, baseline format, and optimization disabled. Gaussian blur uses Pillow radius 1.5 px. Downsampling is 224 → 112 → 224, bilinear both ways.

- M1 uses 48 radial bins of centered log FFT magnitude from mean-centered luminance, then a training-fitted standard scaler and linear SVM (C=1). The score is the generated-class margin.
- M2 uses ImageNet normalization and a frozen ResNet-50 backbone that stays in evaluation mode. A 2048-to-2 linear head trains for three epochs with Adam, learning rate 0.001, and cross-entropy. Save the head at highest clean validation balanced accuracy, preferring the earlier epoch on ties. Apply a 0.5 probability threshold.
- M3 uses CLIP normalization and frozen ViT-B/32 with an L2-normalized 512-dimensional visual embedding. Fit separate L-BFGS logistic regression (C=1) on training features and apply a 0.5 probability threshold. Cache keys and files record original IDs, model revision, preprocessing and corruption. The classifier checks score orientation.
- The majority baseline uses the training majority and chooses label 0 on ties. Use seeds 42, 43 and 44 for ResNet and one fit of each deterministic classifier. The seed is independent of the manifest selection seed.

Run on a GPU already allocated to the project, or let the CAST waiter poll all eligible GPUs. Use one or more --gpu flags to restrict polling to specific nvidia-smi indices.

```bash
export HF_HOME="$PWD/.cache/weights/hf-home" HF_HUB_OFFLINE=1
.venv-cuda/bin/python -B -m cs523.full --device cuda:0 --output-dir artifacts/main
```

```bash
.venv/bin/python -B -m cs523.gpu_wait --python .venv-cuda/bin/python \
  --interval 30 -- -B -m cs523.full --output-dir artifacts/main --estimate-runtime
```

The waiter logs two successive idle checks and a real CUDA tensor probe before handing off to the experiment. It honors a visible-device restriction and locks the output directory per active run. The CAST launcher creates a persistent monitor with separate main, data, pilot and ETA windows. Run it once the setup and main data commands have started, or rerun it to resume a stopped worker.

```bash
bash scripts/queue_main.sh
env -u TMUX tmux -S /cta/users/ykaraagac/cs523/.cache/tmux.sock attach-session -t '=cs523'
```

Run the attach command on castWave from a VS Code terminal. Select the main, data, pilot or ETA window with Ctrl-b followed by the window number. The ETA window shows the planning range while queued and a revised estimate once the selected GPU has benchmarked the frozen pipeline on pilot validation images. ETA excludes the GPU wait. Detach with Ctrl-b then d. The log, checkpoint, and saved per-condition results allow a stopped job to resume with identical protocol and manifest. Use a new output directory after changing the protocol.

E1 evaluates clean held-out SD v1.4. E2 evaluates clean ADM, BigGAN and Midjourney. E3 evaluates all four corruptions on the same held-out originals. The report computes balanced accuracy, accuracy, precision, recall, F1, ROC-AUC, and confusion matrices. Differences are in percentage points. Bootstrap intervals resample original groups within each generator and label, pairing the draw for each clean/corruption comparison. The report lists per-seed variation separately from test-sample uncertainty. It keeps per-generator results separate since real photographs can recur across generators.

## RunPod fallback

Use a Secure Cloud RTX 6000 Ada Pod with an official PyTorch template, Python 3.10–3.12, and a 40 GB persistent volume mounted at /workspace. The volume accommodates the transfer archive, extracted data, project environment and outputs. Expose TCP port 22 and register the public SSH key of the machine that will connect or upload files. In VS Code, select Remote-SSH: Add New SSH Host and use the direct SSH command from the Pod's Connect panel. Open /workspace/cs523 after connecting. [RunPod Remote-SSH guide](https://www.runpod.io/blog/connect-vscode-to-runpod)

On castWave, build the transfer archive from the frozen inputs if the archive is missing. This reads the selected image paths and pinned model files and writes the archive and SHA-256 sidecar under .cache/runpod. The default output stays local and is ignored by Git.

```bash
.venv/bin/python -B scripts/pack_runpod.py
```

From castWave, use the external TCP port and public IP shown by RunPod to copy both files. Use an SSH identity registered with RunPod. The same persistent-volume files can be staged with the S3-compatible API in a supported data center before starting a GPU Pod. [RunPod transfer guide](https://www.runpod.io/blog/how-to-connect-to-your-pod-with-ssh-and-move-files-with-scp-and-filezilla) · [S3-compatible volumes](https://docs.runpod.io/storage/s3-api)

```bash
scp -P EXTERNAL_TCP_PORT .cache/runpod/cs523-transfer.tar \
  .cache/runpod/cs523-transfer.tar.sha256 root@POD_PUBLIC_IP:/workspace/
```

Authenticate to the private project repository from the Pod and clone it to /workspace/cs523. Then run setup and start the experiment.

```bash
git clone https://github.com/Sqv51/cs523-genimage-detectors.git /workspace/cs523
cd /workspace/cs523
bash scripts/runpod_setup.sh /workspace/cs523-transfer.tar
bash scripts/runpod_run.sh
tail -F logs/runpod-main.log
```

Setup verifies the transfer checksum and frozen protocol hashes, installs project-local dependencies, and runs a CUDA tensor operation. The runner holds a project lock and survives SSH disconnects. Its log includes a short pilot speed benchmark, the main fit, test progress and an exit code. If the session stops, rerun the launcher from the same checkout and volume to resume using saved checkpoints and predictions. After completion, copy artifacts/main and logs/runpod-main.log back to your working machine.

## Working manuscript

The English IEEE journal-format manuscript is in report/cs523_draft.tex. It covers the frozen methodology and verified validation evidence while the official test runs are queued. From the project root, build the PDF with Tectonic and the generated pilot figure available.

```bash
mkdir -p artifacts/report
tectonic --outdir artifacts/report report/cs523_draft.tex
```

## Evidence and disclosure

Save the manifest and audit sidecars, protocol, runtime files, per-example predictions, metric and error tables, and logs with the report working files. Archive code/configuration and the relevant small evidence for the reproducible submission, keeping datasets, weights and caches out of the submission ZIP.

Codex assisted with repository setup, dataset acquisition and auditing, detector and evaluation implementation, GPU orchestration, real-data pilot execution, verification, and analysis artifacts. Method implementations use NumPy, Pillow, PyTorch/TorchVision, Transformers and scikit-learn. The team should verify results against the saved artifacts and record each member's actual contributions.
