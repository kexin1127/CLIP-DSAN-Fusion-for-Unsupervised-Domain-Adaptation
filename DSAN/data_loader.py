from torchvision import datasets, transforms
import torch
import os


def load_training(root_path, dir, batch_size, kwargs):
    """加载训练集数据，并返回 DataLoader。"""
    # 训练阶段的数据增强：
    # 1. 先缩放到 256×256
    # 2. 随机裁剪到 224×224
    # 3. 随机水平翻转
    # 4. 转为 Tensor
    transform = transforms.Compose(
        [transforms.Resize([256, 256]),
         transforms.RandomCrop(224),
         transforms.RandomHorizontalFlip(),
         transforms.ToTensor()])

    # ImageFolder 会自动按照子文件夹名称作为类别名进行读取
    data = datasets.ImageFolder(root=os.path.join(root_path, dir), transform=transform)

    # 构造训练用 DataLoader
    # shuffle=True：每轮打乱数据
    # drop_last=True：丢弃最后一个不足 batch_size 的 batch，保证 batch 维度一致
    train_loader = torch.utils.data.DataLoader(
        data,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        **kwargs
    )
    return train_loader


def load_testing(root_path, dir, batch_size, kwargs):
    """加载测试集数据，并返回 DataLoader。"""
    # 测试阶段不做随机增强，只做固定缩放和张量化
    transform = transforms.Compose(
        [transforms.Resize([224, 224]),
         transforms.ToTensor()])

    # 读取测试数据
    data = datasets.ImageFolder(root=os.path.join(root_path, dir), transform=transform)

    # 测试集这里也设置了 shuffle=True，表示测试时顺序不固定，
    # 一般不会影响最终准确率，但若想固定顺序可改成 False
    test_loader = torch.utils.data.DataLoader(
        data,
        batch_size=batch_size,
        shuffle=True,
        **kwargs
    )
    return test_loader
