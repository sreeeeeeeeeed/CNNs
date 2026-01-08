How to run project

(1) Create the venv
python -m venv .\ecg_env
.\ecg_env\Scripts\Activate.ps1

(2) Install packages
pip install -r requirements.txt


(3) Running
# 1D train:
python train1d.py --data_dir "archive/Psychiatry ECG" --model_out models/cnn1d.pth --epochs 30 --batch_size 32 --target_length 354 --channels 12

# 1D test:
python test1d.py --data_dir "archive/Psychiatry ECG" --model_path models/cnn1d.pth --target_length 354 --channels 12 --out cm_1d.png


# 2D train:
python train2d.py --data_dir "archive/Psychiatry ECG" --model_out models/cnn2d.pth --epochs 30 --batch_size 32 --target_length 354 --channels 12 --stft_fs 500 --stft_nperseg 64 --stft_noverlap 32


# 2D test:
python test2d.py --data_dir "archive/Psychiatry ECG" --model_path models/cnn2d.pth --target_length 354 --channels 12 --stft_fs 500 --stft_nperseg 64 --stft_noverlap 32 --out cm_2d.png


