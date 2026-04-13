import torch
import torch.nn as nn
import ResNet
import lmmd


class DSAN(nn.Module):
    """DSAN 模型：特征提取 + 可选瓶颈层 + 分类层 + LMMD 迁移损失。"""

    def __init__(self, num_classes=31, bottle_neck=True):
        super(DSAN, self).__init__()

        # 主干网络：使用 ResNet50 提取图像特征
        self.feature_layers = ResNet.resnet50(True)

        # LMMD 损失：用于对齐源域和目标域的类别条件分布
        self.lmmd_loss = lmmd.LMMD_loss(class_num=num_classes)

        # 是否使用瓶颈层
        self.bottle_neck = bottle_neck

        if bottle_neck:
            # ResNet50 输出维度为 2048，这里降到 256 维
            self.bottle = nn.Linear(2048, 256)
            # 分类层：256 -> 类别数
            self.cls_fc = nn.Linear(256, num_classes)
        else:
            # 不使用瓶颈层时，直接从 2048 维映射到类别数
            self.cls_fc = nn.Linear(2048, num_classes)

    def forward(self, source, target, s_label):
        """前向传播。

        参数：
            source: 源域图像 batch
            target: 目标域图像 batch
            s_label: 源域真实标签

        返回：
            s_pred: 源域分类预测结果
            loss_lmmd: 源域与目标域之间的 LMMD 对齐损失
        """
        # 提取源域特征
        source = self.feature_layers(source)
        if self.bottle_neck:
            source = self.bottle(source)

        # 源域分类预测
        s_pred = self.cls_fc(source)

        # 提取目标域特征
        target = self.feature_layers(target)
        if self.bottle_neck:
            target = self.bottle(target)

        # 目标域的分类输出（这里作为伪标签概率分布使用）
        t_label = self.cls_fc(target)

        # 计算 LMMD 损失
        # 源域使用真实标签，目标域使用 softmax 后的预测概率
        loss_lmmd = self.lmmd_loss.get_loss(
            source,
            target,
            s_label,
            torch.nn.functional.softmax(t_label, dim=1)
        )
        return s_pred, loss_lmmd

    def predict(self, x):
        """测试/推理阶段使用，只输出分类结果。"""
        x = self.feature_layers(x)
        if self.bottle_neck:
            x = self.bottle(x)
        return self.cls_fc(x)
