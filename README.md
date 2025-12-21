CIFAR-10 图像分类
这是一个基于JAX、Flax和PyTorch实现的 CIFAR-10 图像分类任务，采用改进的 CNN 卷积神经网络架构，结合现代训练策略（学习率热身 + 余弦衰减、AdamW 优化）完成模型训练与评估。
项目介绍
数据集
CIFAR-10 是经典的图像分类数据集，包含 60000 张 32×32 的彩色图像，分为 10 个类别（飞机、汽车、鸟类、猫、鹿、狗、青蛙、马、船、卡车），其中 50000 张用于训练，10000 张用于测试。
技术栈

    JAX：谷歌开源的数值计算库，支持自动微分、JIT 编译和硬件加速（GPU/TPU）。
    Flax (nnx)：JAX 生态的深度学习库，使用新一代nnx模块系统构建神经网络。
    Optax：JAX 生态的优化器库，提供学习率调度和梯度优化策略。
    PyTorch：仅用于数据集加载（Dataset/DataLoader），简化批量数据处理。

模型架构
采用三层卷积 + 两层全连接的改进 CNN 架构，核心结构如下：
网络层	参数与操作	输出尺寸（输入 32×32×3）
卷积层 1	64 个 5×5 卷积核，SAME 填充 + ReLU	32×32×64 → 池化后 16×16×64
卷积层 2	128 个 3×3 卷积核，SAME 填充 + ReLU	16×16×128 → 池化后 8×8×128
卷积层 3	256 个 3×3 卷积核，SAME 填充 + ReLU	8×8×256 → 池化后 4×4×256
全连接层 1	4096 → 256，ReLU	256 维向量
全连接层 2	256 → 10（分类输出）	10 维 Logits
环境配置
依赖安装
bash
运行

# 基础依赖
pip install jax jaxlib flax optax torch numpy requests

# 若使用GPU，需安装对应CUDA版本的jaxlib（示例为CUDA 12.x）
pip install jaxlib==0.4.20+cuda12.cudnn89 -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
