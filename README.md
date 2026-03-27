# 智能输入法模型 (Input Method RNN)

基于循环神经网络 (RNN) 的中文智能输入法模型，能够根据用户输入的历史文本预测下一个可能出现的汉字或词语。

## 项目简介

本项目实现了一个基于 RNN 的语言模型，用于中文输入法预测。模型使用滑动窗口方式处理输入序列，通过学习文本数据中的语言模式，为用户提供智能的输入建议。

## 项目结构

```
input_method_rnn/
├── data/                    # 数据目录
│   ├── raw/                # 原始数据
│   │   └── synthesized_.jsonl
│   └── processed/         # 处理后的数据
│       ├── train.jsonl
│       └── test.jsonl
├── models/                 # 模型文件
│   ├── best_model.pt      # 最优模型参数
│   └── vocab.txt          # 词表文件
├── logs/                   # 训练日志
├── src/                    # 源代码
│   ├── config.py          # 配置文件
│   ├── model.py           # 模型定义
│   ├── train.py           # 训练脚本
│   ├── predict.py         # 预测脚本
│   ├── dataset.py         # 数据集处理
│   ├── tokenizer.py       # 分词器
│   ├── preprocess.py      # 数据预处理
│   └── evaluate.py        # 模型评估
└── test/                   # 测试文件
    ├── 1_json_test.ipynb
    ├── 2_tensorboard_test.ipynb
    └── test.json
```

## 技术栈

- **深度学习框架**: PyTorch
- **分词工具**: Jieba
- **可视化**: TensorBoard
- **进度条**: tqdm

## 模型架构

模型采用单层单向 RNN 架构，包含以下组件：

1. **词嵌入层 (Embedding)**: 将输入的词索引转换为稠密向量表示
   - 嵌入维度: 128

2. **RNN 层**: 处理序列数据，捕捉上下文信息
   - 隐藏层维度: 256
   - 单层单向 RNN

3. **全连接层**: 将 RNN 输出映射到词表大小的概率分布
   - 输出维度: 词表大小

## 超参数配置

| 参数           | 值   | 说明                     |
| -------------- | ---- | ------------------------ |
| SEQ_LEN        | 5    | 序列长度（滑动窗口大小） |
| BATCH_SIZE     | 64   | 批次大小                 |
| EMBEDDING_SIZE | 128  | 词嵌入维度               |
| HIDDEN_SIZE    | 256  | RNN 隐藏层维度           |
| LEARNING_RATE  | 1e-3 | 学习率                   |
| EPOCHS         | 35   | 训练轮数                 |

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 数据预处理

```bash
cd src
python preprocess.py
```

### 2. 训练模型

```bash
cd src
python train.py
```

训练过程中会自动：

- 创建数据加载器
- 初始化模型和优化器
- 使用 TensorBoard 记录训练损失
- 保存最优模型到 `models/best_model.pt`

查看训练日志：

```bash
tensorboard --logdir=../logs
```

### 3. 运行预测

```bash
cd src
python predict.py
```

进入交互式预测模式，输入文本即可获得 Top-5 预测结果：

```
欢迎使用智能输入法模型！输入q或者quit退出...
> 我们公司
预测结果：['的', '在', '是', '有', '和']
> q
欢迎下次再来！
```

## 核心功能

### 训练功能

- 支持批量训练
- 自动保存最优模型
- TensorBoard 可视化训练过程
- 进度条显示训练进度

### 预测功能

- 交互式输入预测
- 支持 Top-K 预测结果
- 基于历史输入的上下文预测
- 实时响应用户输入

## 模型特点

1. **轻量级**: 使用简单的 RNN 架构，训练和推理速度快
2. **上下文感知**: 基于滑动窗口捕捉局部上下文信息
3. **易于扩展**: 可轻松替换为 LSTM、GRU 等更复杂的架构
4. **完整流程**: 包含数据预处理、训练、预测的完整流程

## 数据说明

项目使用合成的中文文本数据进行训练，数据格式为 JSONL：

```json
{ "text": "我们公司是一家科技公司" }
```

数据经过分词、构建词表、生成训练样本等预处理步骤。

## 未来改进方向

- [ ] 使用 LSTM 或 GRU 替代 RNN 提升性能
- [ ] 增加注意力机制
- [ ] 支持更长的上下文序列
- [ ] 添加 beam search 解码策略
- [ ] 支持多语言输入
- [ ] 优化模型推理速度

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！

## 联系方式

如有问题或建议，请通过 GitHub Issues 联系。
