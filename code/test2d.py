import os
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import time
import torch
import numpy as np
import torch.nn.functional as F
from train2d import get_model
import argparse
from torch.utils.data import DataLoader
from dataset2d import Data
from thop import profile


class Evaluator:
    def __init__(self, cuda=True,threshold=0.5):
        self.cuda = cuda
        self.threshold = threshold
        self.MAE = list()
        self.Recall = list()
        self.Precision = list()
        self.Accuracy = list()
        self.Dice = list()
        self.IoU = list()


    def evaluate(self, pred, gt):

        pred_binary = (pred >= self.threshold).float().cuda()
        pred_binary_inverse = (pred_binary == 0).float().cuda()
        gt_binary = (gt >= 0.5).float().cuda()
        gt_binary_inverse = (gt_binary == 0).float().cuda()
        # print(pred_binary.shape)
        # print(gt_binary.shape)
        if gt_binary.shape[-1] == 2:
            gt_binary = gt_binary[:,:,0]
        if gt_binary_inverse.shape[-1] == 2:
            gt_binary_inverse = gt_binary_inverse[:,:,0]
        MAE = torch.abs(pred_binary - gt_binary).mean().cuda()
        TP = pred_binary.mul(gt_binary).sum().cuda()
        FP = pred_binary.mul(gt_binary_inverse).sum().cuda()
        TN = pred_binary_inverse.mul(gt_binary_inverse).sum().cuda()
        FN = pred_binary_inverse.mul(gt_binary).sum().cuda()
        if TP.item() == 0:
            TP = torch.Tensor([1]).cuda()
        Recall = TP / (TP + FN)
        Precision = TP / (TP + FP)
        Dice = 2 * Precision * Recall / (Precision + Recall)
        Accuracy = (TP + TN) / (TP + FP + FN + TN)
        IoU = TP / (TP + FP + FN)

        return MAE.data.cpu().numpy().squeeze(), Recall.data.cpu().numpy().squeeze(), Precision.data.cpu().numpy().squeeze(), Accuracy.data.cpu().numpy().squeeze(), Dice.data.cpu().numpy().squeeze(), IoU.data.cpu().numpy().squeeze()


    def update(self, pred, gt):

        mae, recall, precision, accuracy, dice, ioU = self.evaluate(pred, gt)
        self.MAE.append(mae)
        self.Recall.append(recall)
        self.Precision.append(precision)
        self.Accuracy.append(accuracy)
        self.Dice.append(dice)
        self.IoU.append(ioU)

    def show(self ,flag = True):
        if flag == True:
            print("MAE:", "%.2f" % (np.mean(self.MAE ) *100) ,"  Recall:", "%.2f" % (np.mean(self.Recall ) *100), "  Pre:", "%.2f" % (np.mean(self.Precision ) *100),
                  "  Acc:", "%.2f" % (np.mean(self.Accuracy ) *100) ,"  Dice:", "%.2f" % (np.mean(self.Dice ) *100)
                  ,"  IoU:" , "%.2f" % (np.mean(self.IoU ) *100))
            print('\n')
        return np.mean(self.MAE ) *100 ,np.mean(self.Recall ) *100 ,np.mean(self.Precision ) *100 ,np.mean \
            (self.Accuracy ) *100 ,np.mean(self.Dice ) *100 ,np.mean(self.IoU) *100

def cal_mIoU_metrics(pred_list, gt_list, thresh_step=0.01):
    final_iou = []
    for thresh in np.arange(0.0, 1.0, thresh_step):
        iou_list = []
        for pred, gt in zip(pred_list, gt_list):
            gt_img = (gt >= 0.5).astype(np.uint8)
            pred_img = (pred >= thresh).astype(np.uint8)
            TP = np.sum((pred_img == 1) & (gt_img == 1))
            TN = np.sum((pred_img == 0) & (gt_img == 0))
            FP = np.sum((pred_img == 1) & (gt_img == 0))
            FN = np.sum((pred_img == 0) & (gt_img == 1))
            if (FN + FP + TP) == 0:
                iou = 0
            else:
                iou_1 = TP / (FN + FP + TP)
                iou_0 = TN / (FN + FP + TN)
                iou = (iou_1 + iou_0) / 2
            iou_list.append(iou)
        final_iou.append(np.mean(iou_list))
    return np.max(final_iou)

def save_pred_gt_images(pred_prob, gt_mask, idx, save_dir_pred, save_dir_gt):
    """
    保存预测显著图和二值真值图
    """
    # 创建目录
    os.makedirs(save_dir_pred, exist_ok=True)
    os.makedirs(save_dir_gt, exist_ok=True)

    # 保存预测图（显著图）
    plt.imsave(f'{save_dir_pred}/{idx:04d}_pred.png', pred_prob, cmap='gray', vmin=0, vmax=1)
    # plt.imsave(f'{save_dir_pred}/{idx:04d}_pred_color.png', pred_prob, cmap='jet', vmin=0, vmax=1)

def Eval(dataloader_test, model, args2):

    model.eval()
    pred_list = []
    gt_list = []

    # 创建保存目录
    base_save_dir = '/home/weimengru/dataset/NEU_Seg-main/data/all0715-4'
    pred_save_dir = os.path.join(base_save_dir, 'predictions')  # 预测显著图目录

    # 确保目录存在
    os.makedirs(pred_save_dir, exist_ok=True)

    if args2.dataset in ['ISAEB']:
        evaluator = Evaluator(threshold=0.5)


    with torch.no_grad():
        for i, sample in enumerate(dataloader_test):
            image, label = sample['image'], sample['label']
            image, label = image.cuda(), label.cuda()
            if label.shape[-1] == 4:
                label = label[:,:,:,:,0]
            label = label.long().squeeze(1)
            logit = model(image, label, False)

            if args2.dataset in ['ISAEB']:
                # 二分类取前景概率
                pred_prob = F.softmax(logit, dim=1)[:, 1, :, :]  # [B,H,W]

                # 更新 evaluator，用连续概率计算指标
                evaluator.update(pred_prob[0], label[0].float())


                # 转换为numpy数组
                pred_np = pred_prob[0].float().cpu().numpy()  # 预测概率图 [H, W]
                gt_np = label[0].float().cpu().numpy()  # 真值图 [H, W]

                # 保存到列表用于 mIoU
                pred_list.append(pred_np)
                gt_list.append(gt_np)

                idx = i

                # 确保pred_np和gt_np是numpy数组
                pred_np = np.clip(pred_np, 0, 1)  # 确保在[0,1]范围内
                gt_np = (gt_np > 0.5).astype(np.float32)  # 确保是二值图

                # 调用保存函数
                save_pred_gt_images(pred_np, gt_np, idx, pred_save_dir)




    if args2.dataset in ['ISAEB']:
        mIoU = cal_mIoU_metrics(pred_list, gt_list)
        print(f"[mIoU]: {mIoU:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description='Train segmentation network')
    parser.add_argument("--dataset", type=str, default='')
    parser.add_argument("--crop_size", type=int, nargs='+', default=[256, 256], help='H, W')
    parser.add_argument("--nclass", type=int, default=2)
    args2 = parser.parse_args()

    return args2


def test():
    args2 = parse_args()
    model = get_model(args2)
    pre_dict = torch.load('/home/weimengru/dataset/ISAEB/data/all0624-2.pkl', map_location='cpu')
    model.load_state_dict(pre_dict)

    model.eval()


    real_model = next(
        m for m in model.modules() if m.__class__.__name__ == "HCPF"
    )


    data_test = Data(train=False, dataset=args2.dataset, crop_szie=args2.crop_size)
    dataloader_test = DataLoader(
        data_test,
        batch_size=1,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        sampler=None)
    # Eval(dataloader_test, model, args2)


    print("\n====== Test ======")
    P_clean = Eval(dataloader_test, model, args2)

if __name__ == '__main__':
    test()