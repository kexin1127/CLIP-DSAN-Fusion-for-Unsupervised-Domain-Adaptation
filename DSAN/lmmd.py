import torch
import torch.nn as nn
import numpy as np


class LMMD_loss(nn.Module):
    """LMMD（Local Maximum Mean Discrepancy）损失。

    作用：
    不是只对齐整体分布，而是结合类别信息，对齐源域和目标域的类条件分布。
    """

    def __init__(self, class_num=31, kernel_type='rbf', kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        super(LMMD_loss, self).__init__()
        self.class_num = class_num          # 类别数
        self.kernel_num = kernel_num        # 高斯核数量
        self.kernel_mul = kernel_mul        # 相邻核带宽的倍数关系
        self.fix_sigma = fix_sigma          # 是否固定带宽
        self.kernel_type = kernel_type      # 核函数类型（这里实际主要用高斯核）

    def guassian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        """计算 source 和 target 拼接后的多核高斯核矩阵。"""
        # 样本总数 = 源域 batch + 目标域 batch
        n_samples = int(source.size()[0]) + int(target.size()[0])

        # 拼接后统一计算两两距离
        total = torch.cat([source, target], dim=0)

        # 通过扩维得到每两个样本之间的差值
        total0 = total.unsqueeze(0).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))

        # 计算两两样本的平方欧氏距离
        L2_distance = ((total0 - total1) ** 2).sum(2)

        # 若未指定固定带宽，则根据数据自适应估计带宽
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)

        # 以中间带宽为中心，构造多个不同尺度的核
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul ** i)
                          for i in range(kernel_num)]

        # 多个高斯核求和，提高分布匹配的鲁棒性
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp)
                      for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def get_loss(self, source, target, s_label, t_label):
        """计算 LMMD 损失。"""
        batch_size = source.size()[0]

        # 根据源域真实标签和目标域预测概率，计算类别相关权重矩阵
        weight_ss, weight_tt, weight_st = self.cal_weight(
            s_label, t_label, batch_size=batch_size, class_num=self.class_num)

        # 将 numpy 权重转成 GPU Tensor
        weight_ss = torch.from_numpy(weight_ss).cuda()
        weight_tt = torch.from_numpy(weight_tt).cuda()
        weight_st = torch.from_numpy(weight_st).cuda()

        # 计算核矩阵
        kernels = self.guassian_kernel(
            source,
            target,
            kernel_mul=self.kernel_mul,
            kernel_num=self.kernel_num,
            fix_sigma=self.fix_sigma
        )

        # 初始化损失
        loss = torch.Tensor([0]).cuda()

        # 如果核矩阵中出现 NaN，则直接返回 0，避免训练崩溃
        if torch.sum(torch.isnan(sum(kernels))):
            return loss

        # 从总核矩阵中拆分出：
        # SS：源域-源域
        # TT：目标域-目标域
        # ST：源域-目标域
        SS = kernels[:batch_size, :batch_size]
        TT = kernels[batch_size:, batch_size:]
        ST = kernels[:batch_size, batch_size:]

        # LMMD 核心公式
        loss += torch.sum(weight_ss * SS + weight_tt * TT - 2 * weight_st * ST)
        return loss

    def convert_to_onehot(self, sca_label, class_num=31):
        """将整数标签转换为 one-hot 编码。"""
        return np.eye(class_num)[sca_label]

    def cal_weight(self, s_label, t_label, batch_size=32, class_num=31):
        """计算 LMMD 中的权重矩阵。"""
        # 实际 batch_size 以当前源域 batch 为准
        batch_size = s_label.size()[0]

        # -------------------------
        # 处理源域标签
        # -------------------------
        s_sca_label = s_label.cpu().data.numpy()  # 源域整数标签
        s_vec_label = self.convert_to_onehot(s_sca_label, class_num=self.class_num)

        # 统计每个类别在该 batch 中出现的次数
        s_sum = np.sum(s_vec_label, axis=0).reshape(1, class_num)

        # 防止分母为 0
        s_sum[s_sum == 0] = 100

        # 类别归一化
        s_vec_label = s_vec_label / s_sum

        # -------------------------
        # 处理目标域标签
        # -------------------------
        # t_sca_label：目标域预测出来的类别编号
        t_sca_label = t_label.cpu().data.max(1)[1].numpy()

        # t_vec_label：目标域每个样本的类别概率
        t_vec_label = t_label.cpu().data.numpy()

        # 统计目标域 batch 中各类别概率和
        t_sum = np.sum(t_vec_label, axis=0).reshape(1, class_num)

        # 防止分母为 0
        t_sum[t_sum == 0] = 100

        # 类别归一化
        t_vec_label = t_vec_label / t_sum

        # 只保留源域和目标域当前 batch 共同出现的类别
        index = list(set(s_sca_label) & set(t_sca_label))

        # 生成 mask，只对共有类别进行分布对齐
        mask_arr = np.zeros((batch_size, class_num))
        mask_arr[:, index] = 1
        t_vec_label = t_vec_label * mask_arr
        s_vec_label = s_vec_label * mask_arr

        # 分别计算源-源、目标-目标、源-目标的权重矩阵
        weight_ss = np.matmul(s_vec_label, s_vec_label.T)
        weight_tt = np.matmul(t_vec_label, t_vec_label.T)
        weight_st = np.matmul(s_vec_label, t_vec_label.T)

        # 用共有类别数进行归一化
        length = len(index)
        if length != 0:
            weight_ss = weight_ss / length
            weight_tt = weight_tt / length
            weight_st = weight_st / length
        else:
            # 如果没有共有类别，则返回 0，表示该 batch 不进行有效对齐
            weight_ss = np.array([0])
            weight_tt = np.array([0])
            weight_st = np.array([0])

        return weight_ss.astype('float32'), weight_tt.astype('float32'), weight_st.astype('float32')
