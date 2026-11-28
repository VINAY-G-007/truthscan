# TruthScan AI

Explainable AI-generated image detection built with a tri-branch multimodal fusion network:
- **CNN Branch:** EfficientNet-B0 (`timm`) for local spatial artefacts
- **Transformer Branch:** ViT-Tiny (`vit_tiny_patch16_224`) for global self-attention context
- **Frequency Branch:** Custom ConvNet over the centered 2D FFT log-magnitude spectrum

Trained on the **CIFAKE** dataset (`kaggle_train.py`, 10,000 train / 2,000 test per class, 32×32 bicubic-upsampled to 224×224), achieving **96.93% accuracy**, **96.94% F1**, and **0.9955 ROC-AUC** (`results.json`).

## Project Structure

```text
TruthScan/
├── streamlit_app.py        # Streamlit web application (UI + inference + explanations)
├── src/
│   ├── __init__.py
│   ├── model.py            # TruthScan & FreqBranch PyTorch architecture
│   └── explain.py          # Grad-CAM, ViT attention rollout & Jet overlay
├── models/
│   └── truthscan.pt        # Kaggle-trained fusion model weights
├── results.json            # Held-out CIFAKE benchmark metrics
├── kaggle_train.py         # Kaggle training & ablation evaluation script
├── requirements.txt        # CPU-only PyTorch + Streamlit dependencies
├── .streamlit/config.toml  # Streamlit theme & server config
└── .gitignore
```

## Run Locally in VS Code (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Push to GitHub & Deploy on Streamlit Community Cloud

1. Initialize Git and push to a fresh GitHub repository:
   ```powershell
   git init
   git add .
   git commit -m "Initial clean TruthScan Streamlit app"
   git branch -M main
   git remote add origin https://github.com/VINAY-G-007/truthscan.git
   git push -u origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io), click **New app**, choose your repository (`main` branch, `streamlit_app.py`), and click **Deploy**.
3. Copy your live Streamlit URL into `liveUrl` for `truthscan` in your portfolio (`vinayg-in/src/data/projects.ts`).
