import torch
import torch.nn.functional as F
import math
import argparse
import numpy as np
import os

from DSAN import DSAN
import data_loader


def load_data(root_path, src, tar, batch_size):
    """加载源域训练集、目标域训练集、目标域测试集。"""
    # DataLoader 的额外参数：
    # num_workers=1：使用 1 个子进程加载数据
    # pin_memory=True：在使用 GPU 时可加快主机到显存的数据传输
    kwargs = {'num_workers': 1, 'pin_memory': True}

    loader_src = data_loader.load_training(root_path, src, batch_size, kwargs)
    loader_tar = data_loader.load_training(root_path, tar, batch_size, kwargs)
    loader_tar_test = data_loader.load_testing(
        root_path, tar, batch_size, kwargs)
    return loader_src, loader_tar, loader_tar_test


def train_epoch(epoch, model, dataloaders, optimizer):
    """训练一个 epoch。"""
    model.train()

    # 取出三个数据加载器
    source_loader, target_train_loader, _ = dataloaders

    # 构造迭代器
    iter_source = iter(source_loader)
    iter_target = iter(target_train_loader)

    # 以源域的 batch 数为基准
    num_iter = len(source_loader)

    for i in range(1, num_iter):
        # 取一个源域 batch（包含图像和标签）
        data_source, label_source = iter_source.next()

        # 取一个目标域 batch（只需要图像，不需要标签）
        data_target, _ = iter_target.next()

        # 如果目标域迭代完了，就重新开始
        if i % len(target_train_loader) == 0:
            iter_target = iter(target_train_loader)

        # 将数据放到 GPU
        data_source, label_source = data_source.cuda(), label_source.cuda()
        data_target = data_target.cuda()

        # 梯度清零
        optimizer.zero_grad()

        # 前向传播：
        # 输出源域分类预测 + 源域/目标域之间的 LMMD 损失
        label_source_pred, loss_lmmd = model(
            data_source, data_target, label_source)

        # 源域监督分类损失
        loss_cls = F.nll_loss(
            F.log_softmax(label_source_pred, dim=1),
            label_source
        )

        # 动态调整迁移损失系数 lambd
        # 训练前期先重分类，后期逐渐增强域对齐作用
        lambd = 2 / (1 + math.exp(-10 * (epoch) / args.nepoch)) - 1

        # 总损失 = 分类损失 + 迁移损失
        loss = loss_cls + args.weight * lambd * loss_lmmd

        # 反向传播与参数更新
        loss.backward()
        optimizer.step()

        # 按设定间隔打印训练日志
        if i % args.log_interval == 0:
            print(
                f'Epoch: [{epoch:2d}], Loss: {loss.item():.4f}, cls_Loss: {loss_cls.item():.4f}, loss_lmmd: {loss_lmmd.item():.4f}'
            )


def test(model, dataloader):
    """在目标域测试集上评估模型。"""
    model.eval()
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in dataloader:
            # 数据转到 GPU
            data, target = data.cuda(), target.cuda()

            # 前向预测
            pred = model.predict(data)

            # 累加测试损失
            test_loss += F.nll_loss(F.log_softmax(pred, dim=1), target).item()

            # 取最大概率对应的类别作为预测标签
            pred = pred.data.max(1)[1]

            # 统计预测正确的样本数
            correct += pred.eq(target.data.view_as(pred)).cpu().sum()

        # 计算平均损失
        test_loss /= len(dataloader)

        # 输出测试结果
        print(
            f'Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(dataloader.dataset)} ({100. * correct / len(dataloader.dataset):.2f}%)'
        )
    return correct


def get_args():
    """解析命令行参数。"""

    def str2bool(v):
        """将字符串解析成布尔值。"""
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Unsupported value encountered.')

    parser = argparse.ArgumentParser()

    # 数据集根目录
    parser.add_argument('--root_path', type=str, help='Root path for dataset',
                        default='/data/zhuyc/OFFICE31/')

    # 源域与目标域
    parser.add_argument('--src', type=str,
                        help='Source domain', default='amazon')
    parser.add_argument('--tar', type=str,
                        help='Target domain', default='webcam')

    # 类别数
    parser.add_argument('--nclass', type=int,
                        help='Number of classes', default=31)

    # batch 大小（这里代码里写成 float，通常更合理的是 int）
    parser.add_argument('--batch_size', type=float,
                        help='batch size', default=32)

    # 总训练轮数
    parser.add_argument('--nepoch', type=int,
                        help='Total epoch num', default=200)

    # 三组学习率：
    # [特征提取层学习率, 瓶颈层学习率, 分类层学习率]
    parser.add_argument('--lr', type=list, help='Learning rate', default=[0.001, 0.01, 0.01])

    # 早停轮数：连续若干轮不提升则停止训练
    parser.add_argument('--early_stop', type=int,
                        help='Early stoping number', default=30)

    # 随机种子
    parser.add_argument('--seed', type=int,
                        help='Seed', default=2021)

    # 域适配损失权重
    parser.add_argument('--weight', type=float,
                        help='Weight for adaptation loss', default=0.5)

    # SGD 动量
    parser.add_argument('--momentum', type=float, help='Momentum', default=0.9)

    # L2 正则项
    parser.add_argument('--decay', type=float,
                        help='L2 weight decay', default=5e-4)

    # 是否使用瓶颈层
    parser.add_argument('--bottleneck', type=str2bool,
                        nargs='?', const=True, default=True)

    # 日志打印间隔
    parser.add_argument('--log_interval', type=int,
                        help='Log interval', default=10)

    # 指定 GPU 编号
    parser.add_argument('--gpu', type=str,
                        help='GPU ID', default='0')

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    # 读取命令行参数
    args = get_args()
    print(vars(args))

    # 固定随机种子，尽量保证实验可复现
    SEED = args.seed
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 设置可见 GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # 加载数据
    dataloaders = load_data(args.root_path, args.src,
                            args.tar, args.batch_size)

    # 初始化模型
    model = DSAN(num_classes=args.nclass).cuda()

    # 记录当前最佳正确数
    correct = 0

    # 记录连续多少轮没有提升，用于早停
    stop = 0

    # 根据是否使用瓶颈层来设置优化器参数组
    if args.bottleneck:
        optimizer = torch.optim.SGD([
            {'params': model.feature_layers.parameters()},
            {'params': model.bottle.parameters(), 'lr': args.lr[1]},
            {'params': model.cls_fc.parameters(), 'lr': args.lr[2]},
        ], lr=args.lr[0], momentum=args.momentum, weight_decay=args.decay)
    else:
        optimizer = torch.optim.SGD([
            {'params': model.feature_layers.parameters()},
            {'params': model.cls_fc.parameters(), 'lr': args.lr[1]},
        ], lr=args.lr[0], momentum=args.momentum, weight_decay=args.decay)

    # 开始训练
    for epoch in range(1, args.nepoch + 1):
        stop += 1

        # 每个 epoch 对各参数组学习率做衰减
        for index, param_group in enumerate(optimizer.param_groups):
            param_group['lr'] = args.lr[index] / math.pow((1 + 10 * (epoch - 1) / args.nepoch), 0.75)

        # 训练一个 epoch
        train_epoch(epoch, model, dataloaders, optimizer)

        # 在目标域测试集上评估
        t_correct = test(model, dataloaders[-1])

        # 若当前结果更好，则保存模型
        if t_correct > correct:
            correct = t_correct
            stop = 0
            torch.save(model, 'model.pkl')

        # 打印当前最优结果
        print(
            f'{args.src}-{args.tar}: max correct: {correct} max accuracy: {100. * correct / len(dataloaders[-1].dataset):.2f}%\n'
        )

        # 若连续多轮无提升，则提前停止训练
        if stop >= args.early_stop:
            print(
                f'Final test acc: {100. * correct / len(dataloaders[-1].dataset):.2f}%'
            )
            break
