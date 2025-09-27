## Install
### Create a conda environment and install
```
conda create -n chpo python=3.8
conda activate chpo
cd gym-hybrid-master
pip install -e .
cd ..
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install -e .
```

# Training and testing the model
```
python train_chpo.py
```