import argparse
import torch.backends.cudnn as cudnn
import setproctitle
from dataset2d import Data
from HCPF import HCPF
import torch.nn as nn
from torch.utils.data import DataLoader
import torch
# from test2d import Eval
import numpy as np
import os


class CrossEntropyLoss(nn.Module):
    def __init__(self, weights=None, ignore_index=255):
        super(CrossEntropyLoss, self).__init__()
        if weights is not None:
            weights = torch.from_numpy(np.array(weights)).float().cuda()
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index, weight=weights)

    def forward(self, prediction, label):
        loss = self.ce_loss(prediction, label)
        return loss

class IoULoss(nn.Module):
    def __init__(self, n_classes, smooth=1e-6):
        super(IoULoss, self).__init__()
        self.n_classes = n_classes
        self.smooth = smooth

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i * torch.ones_like(input_tensor)
            temp_prob = torch.unsqueeze(temp_prob, 1)
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def forward(self, inputs, target, weight=None, softmax=True):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)

        target_one_hot = self._one_hot_encoder(target)

        if target_one_hot.shape[-1] == 4:
            target_one_hot = target_one_hot[:, :, :, :, 0]

        if weight is None:
            weight = [1.0] * self.n_classes

        assert inputs.size() == target_one_hot.size(), 'predict & target shape do not match'

        total_loss = 0.0
        for i in range(self.n_classes):
            pred_i = inputs[:, i]
            target_i = target_one_hot[:, i]

            intersection = torch.sum(pred_i * target_i, dim=(1, 2))
            union = torch.sum(pred_i, dim=(1, 2)) + torch.sum(target_i, dim=(1, 2)) - intersection

            iou = (intersection + self.smooth) / (union + self.smooth)
            iou_loss = 1 - iou

            total_loss += torch.mean(iou_loss) * weight[i]

        return total_loss / self.n_classes

class loss(nn.Module):
    def __init__(self, model, args2):
        super(loss, self).__init__()
        self.model = model
        self.ce_loss = CrossEntropyLoss()
        self.iou_loss = IoULoss(args2.nclass)
    def forward(self, input, label, train):
        output = self.model(input)
        if train:

            if label.shape[-1] == 4:
                label = label[:, :, :, 0]
            loss = self.iou_loss(output, label.long()) + self.ce_loss(output, label.long())
            return loss
        else:
            return output




def get_model(args2):
    model = HCPF(channels=[64, 128, 256, 512], num_classes=args2.nclass, img_size=args2.crop_size[0], in_chans=3)
    model = loss(model, args2)
    model = model.cuda()
    return model


def adjust_learning_rate(optimizer, base_lr, max_iters, cur_iters, warmup_iter=None, power=0.9):
    if warmup_iter is not None and cur_iters < warmup_iter:
        lr = base_lr * cur_iters / (warmup_iter + 1e-8)
    elif warmup_iter is not None:
        lr = base_lr * ((1-float(cur_iters - warmup_iter) / (max_iters - warmup_iter))**(power))
    else:
        lr = base_lr * ((1 - float(cur_iters / max_iters)) ** (power))
    optimizer.param_groups[0]['lr'] = lr


def train():
    args2 = parse_args()
    model = get_model(args2)

    # ==== 加载预训练权重 ====
    if args2.pretrained and os.path.exists(args2.pretrained):
        print(f"🔍 Loading pretrained weights from: {args2.pretrained}")
        try:
            state_dict = torch.load(args2.pretrained, map_location='cuda')
            model.load_state_dict(state_dict)
            print("✅ Successfully loaded pretrained weights.")
        except RuntimeError as e:
            print("⚠️ RuntimeError while loading pretrained weights:", e)
            print("🔁 Trying to load with strict=False ...")
            model.load_state_dict(state_dict, strict=False)
            print("✅ Loaded with strict=False.")

    data_train = Data(train=True, dataset=args2.dataset, crop_szie=args2.crop_size, nclass=args2.nclass)
    dataloader_train = DataLoader(
        data_train,
        batch_size=args2.train_batchsize,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        drop_last=False,
        sampler=None)
    data_val = Data(train=False, dataset=args2.dataset, crop_szie=args2.crop_size, nclass=args2.nclass)
    dataloader_val = DataLoader(
        data_val,
        batch_size=args2.val_batchsize,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        sampler=None)

    optimizer = torch.optim.AdamW([{'params':
                                        filter(lambda p: p.requires_grad,
                                               model.parameters()),
                                    'lr': args2.lr}],
                                  lr=args2.lr,
                                  betas=(0.9, 0.999),
                                  eps=1e-08,
                                  weight_decay=0.0001,
                                  )
    maxmIou = 0
    for epoch in range(args2.end_epoch):

        model.train()
        setproctitle.setproctitle("HCPF:" + str(epoch) + "/" + "{}".format(args2.end_epoch))
        for i, sample in enumerate(dataloader_train):
            image, label = sample['image'], sample['label']
            image, label = image.cuda(), label.cuda()
            label = label.long().squeeze(1)
            losses = model(image, label, True)
            loss = losses.mean()
            lenth_iter = len(dataloader_train)
            adjust_learning_rate(optimizer,
                                args2.lr,
                                args2.end_epoch * lenth_iter,
                                i + epoch * lenth_iter,
                                args2.warm_epochs * lenth_iter
                                )
            print("epoch:[{}/{}], iter:[{}/{}], ".format(epoch, args2.end_epoch, i, len(dataloader_train)))
            model.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch % 2 == 0:
            print('val num / batchsize:', len(dataloader_val))
            mIoU = Eval(dataloader_val, model, args2)
            if mIoU > maxmIoU:
                maxmIoU = mIoU
                print("best")
                torch.save(model.state_dict(), '/home/weimengru/dataset/NEU_Seg-main/data/all0715-4.pkl')


def parse_args():
    parser = argparse.ArgumentParser(description='Train segmentation network')
    parser.add_argument("--dataset", type=str, default='')
    parser.add_argument("--end_epoch", type=int, default=3)
    parser.add_argument("--warm_epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--train_batchsize", type=int, default=1)
    parser.add_argument("--val_batchsize", type=int, default=1)
    parser.add_argument("--crop_size", type=int, nargs='+', default=[256, 256], help='H, W')
    parser.add_argument("--nclass", type=int, default=2)



    parser.add_argument('--pretrained', type=str, default='', help='path to pretrained weights')

    args2 = parser.parse_args()
    return args2



if __name__ == '__main__':
    cudnn.benchmark = True
    cudnn.enabled = True
    train()



