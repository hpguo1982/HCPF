# HCPF

Bio-Inspired Hierarchical Cross-Pathway Fusion for Defect Segmentation in In-Service Aerospace Engine Blades

## 🔗 Dataset

download the dataset [ISAEB](https://github.com/Newbiejy/EGCIENet_In-service-blade-defect-detection/tree/main/Dataset) 

## Experimental Environment

```
pip install -r requirements.txt
```

## Usage

### Training

```
CUDA_VISIBLE_DEVICES=1 python train2d.py --dataset ISAEB --end_epoch 200 --warm_epochs 5 --lr 0.0003 --train_batchsize 8 --crop_size 512 512 --nclass 2
```

### Testing

```
CUDA_VISIBLE_DEVICES=1 python test2d.py --dataset ISAEB --crop_size 512 512 --nclass 2
```
