1) What is the training data in the Paperspace ProGAN tutorial?
Dataset
CelebFaces Attributes (CelebA) is used as the source face dataset.  
The tutorial’s preprocessing detects and crops faces from CelebA images using MTCNN (Multi-Task Cascaded CNN), then resizes them (example shown: (128, 128)).  
What gets stored for training
Cropped face images are saved into a compressed NumPy dataset, and later loaded for training as:
dataset = load_real_samples('img_align_celeba_128.npz')  
In your case, you will restrict to 10,000 (or fewer) faces by stopping once you have collected that many (the tutorial’s loader already supports a fixed n_faces style loop).  

2) What training technique is used?
Loss (training objective)
The tutorial uses Wasserstein loss (WGAN style) via:
wasserstein_loss(y_true, y_pred) = mean(y_true * y_pred)  
It is not presented as a “vanilla GAN” BCE loss; it is explicitly Wasserstein.  
Optimizer / key hyperparameters
Adam with:
lr=0.001, beta_1=0, beta_2=0.99, epsilon=10e-8  
Progressive training schedule
The tutorial grows through 6 blocks: [4, 8, 16, 32, 64, 128].  
Batch sizes by resolution:
n_batch = [16, 16, 16, 8, 4, 4]  
Epochs by resolution:
n_epochs = [5, 8, 8, 10, 10, 10]  
The code trains:
“normal/stable” phase at each resolution, plus a “fade-in” phase when moving to the next resolution.  

3) What activation techniques are used?
Generator
Uses LeakyReLU(alpha=0.2) in the convolution blocks.  
Uses Pixel Normalization layers (instead of BatchNorm).  
Discriminator
Uses LeakyReLU(alpha=0.2) as well.  
Uses Minibatch Standard Deviation layer for improved variation detection.  

4) How is the fade-in formula implemented?
The formula
The tutorial uses the classic progressive blending:
(1-\alpha)\cdot \text{old (upscaled)} + \alpha \cdot \text{new (current output)}
They implement this via a WeightedSum layer whose merge does:
output = ((1.0 - alpha) * inputs[0]) + (alpha * inputs[1])  
What is alpha, exactly?
Alpha is a scalar in 0, 1 that is linearly increased during the fade-in training iterations.  
In code, the tutorial updates alpha every training step during the fade-in phase:
\alpha = \frac{\text{step}}{(\text{n\_steps}-1)}
Where:
n_steps = (batches_per_epoch * n_epochs)  
This means alpha starts ~0 at the beginning of fade-in and ends at ~1 at the last step of fade-in.  

5) How many epochs are used?
Per resolution stage (4→128), the tutorial uses:
n_epochs = [5, 8, 8, 10, 10, 10]  
And within each “growth step”, it runs:
Fade-in epochs at that resolution
Then normal/tuned epochs at that resolution  

6) After training, what is the input and output?
Input to the generator
A latent vector z of dimension latent_dim = 100 in the tutorial.  
Fake samples are created by sampling latent points and calling generator.predict(z) in the Keras version.  
Output
An RGB image at the current trained resolution (in their run, they show saving outputs at 32×32 during training, and the design supports up to 128×128 in their configuration).  
They periodically:
generate sample images
save a plot like plot_032x032-faded.png
save the generator model model_032x032-faded.h5  


## ProGAN Keras Faces

This project implements **Progressive Growing of GANs (ProGAN)** for face generation on a subset of the **CelebA** dataset using **TensorFlow (tensorflow-macos) + tensorflow-metal** for Apple GPU acceleration.

### Project layout

- `notebooks/`
  - `00_env_check.ipynb` – Verify TensorFlow, GPU, and device placement.
  - `01_data_preprocessing_mtcnn.ipynb` – Crop faces with MTCNN and cache 10k aligned images.
  - `02_dataset_pipeline.ipynb` – Build the `tf.data` input pipeline with dynamic resizing and caching.
  - `03_model_blocks.ipynb` – Inspect and summarize core model blocks per resolution.
  - `04_train_progressive.ipynb` – Run progressive ProGAN training (4 → 8 → 16 → 32 → 64 → 128).
  - `05_inference_and_results.ipynb` – Generate final samples and training summary.

- `src/progan/`
  - Modular implementation: configuration, logging, data prep, dataset pipeline, layers, generator, discriminator, losses, fade-in, training loop, checkpointing, and image saving.

- `outputs/`
  - `data_cache/` – Cached CelebA subset and optional `tf.data` cache.
  - `checkpoints/` – Generator and discriminator checkpoints per resolution/epoch.
  - `samples/` – Generated sample grids during training and final results.
  - `logs/` – Training and preprocessing logs.

### Environment

This project is designed for macOS with Apple Silicon or AMD GPUs via:

- `tensorflow-macos`
- `tensorflow-metal`

See `notebooks/00_env_check.ipynb` for environment validation and GPU checks.

### Kernel and dependencies

**Python:** Use **3.9, 3.10, or 3.11**. `tensorflow-macos` does not support Python 3.13+. If you only have 3.14, install 3.11 first, e.g.:

```bash
brew install python@3.11
```

To create a virtual environment, install dependencies, and register a Jupyter kernel, run from the project root:

```bash
chmod +x setup_kernel.sh
./setup_kernel.sh
```

**Kernel name to select in Jupyter/Cursor:** **`ProGAN CelebA (TF Metal)`**  
(Internal name: `progan-celebfaces`.)

If the script fails (e.g. SSL or architecture issues), install manually:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install ipykernel
.venv/bin/python -m ipykernel install --user --name=progan-celebfaces --display-name="ProGAN CelebA (TF Metal)"
```

### Usage overview

1. Run `00_env_check.ipynb` to verify TensorFlow and GPU configuration.
2. Run `01_data_preprocessing_mtcnn.ipynb` to:
   - Load CelebA from the local directory specified in `src/progan/config.py`.
   - Detect faces with MTCNN.
   - Crop, align, resize to 128×128, normalize to \([-1, 1]\).
   - Save to `outputs/data_cache/celeba_10k_128.npz`.
3. Run `02_dataset_pipeline.ipynb` to build and inspect the `tf.data` pipeline with dynamic resizing.
4. Run `03_model_blocks.ipynb` to construct and review generator/discriminator blocks for each resolution.
5. Run `04_train_progressive.ipynb` to train ProGAN with:
   - Progressive resolutions: 4 → 8 → 16 → 32 → 64 → 128.
   - Fade-in and stabilization phases with linear alpha scheduling.
   - Heavy logging, checkpoints each epoch, and sample image grids.
6. Run `05_inference_and_results.ipynb` to:
   - Load the best 128×128 generator.
   - Generate a 5×5 grid of faces.
   - Save `outputs/samples/final_result.png` and `outputs/training_summary.txt`.

All key hyperparameters, dataset paths, and training schedules are controlled via `src/progan/config.py` for reproducibility.

