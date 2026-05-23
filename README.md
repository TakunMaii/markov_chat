# Easy Chatbot

一个基于 4 阶字符级马尔可夫链的本地聊天文本生成器。

## 特点

- 不依赖 LLM
- 使用本地 `traindata.txt` 训练
- 训练后把模型保存为本地 JSON
- 仅使用 Python 标准库

## 快速开始

直接运行：

```bash
python3 main.py
```

程序会进入终端菜单，你可以在里面选择训练模型、生成文本或进入交互聊天。

也保留了命令行子命令模式，适合脚本化使用。

训练模型：

```bash
python3 main.py train --input traindata.txt --output models/markov_model.json
```

生成文本：

```bash
python3 main.py generate --model models/markov_model.json --seed 你好
```

交互式聊天：

```bash
python3 main.py chat --model models/markov_model.json
```

## 隐私说明

- 程序只在本地读取训练文件。
- 模型会保存字符状态转移统计，不会原样复制整份训练文本。
- 如果训练语料包含真实姓名、手机号、地址等敏感信息，模型仍可能学到这些局部片段。使用前建议先清洗原始数据。
