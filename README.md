# 一个天气 Agent，两种写法

同一个"查天气 Agent"写了两遍，用来回答一个问题：`create_agent` 那几行到底替你做了什么？

- **`weather.py`** —— LangChain 框架版，声明式。57 行。
- **`weather_native.py`** —— 原生 OpenAI SDK，手写 Agent 循环。123 行。

两者行为应该是等价的：模型判断要不要调工具 → 执行工具 → 把结果塞回消息列表 → 再问一次模型 → 直到它不再需要工具。区别只在于**这段循环由谁来写**。

## 环境准备

需要 Python 3.10 及以上。虚拟环境不在仓库里，克隆后自己建：

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install langchain langchain-openai openai
```

## 配置密钥

两个文件都从环境变量读密钥，代码里没有任何硬编码。

默认走豆包的 OpenAI 兼容接口：

```bash
export DOUBAO_API_KEY=你的密钥
```

想换成 OpenAI 官方，加两行就行，代码不用改：

```bash
export OPENAI_API_KEY=sk-xxx
export OPENAI_BASE_URL=https://api.openai.com/v1
export OPENAI_MODEL=gpt-4o-mini
```

## 怎么跑

```bash
python3 weather.py            # 框架版
python3 weather_native.py     # 原生版
```

默认分别问北京和深圳的天气。想换城市，改文件末尾那行 `user_input` / `question`。

`weather_native.py` 运行时会打印每一步，能直接看到循环转了几圈：

```
用户: What is the weather in Shenzhen?
  [工具] get_weather({'city': 'Shenzhen'}) -> 晴，最高 21°C，最低 14°C
（第 2 轮，模型不再需要工具，收尾）
AI助手: 深圳现在晴，最高 21°C，最低 14°C。
```

`weather.py` 默认只打印最终答案。想看中间过程，把最后一行换成遍历 `result["messages"]`。

## 差异对照

| | `weather.py` | `weather_native.py` |
|---|---|---|
| 行数 | 57 | 123 |
| 依赖 | `langchain` + `langchain-openai` | `openai` |
| 工具声明 | 类型注解 + docstring 自动生成 | 手写 `TOOLS` JSON |
| 工具注册 | 塞进 `tools=[...]` | 额外维护 `REGISTRY` |
| 加第 2 个工具 | 改 2 处 | 改 3 处（名字要逐字一致） |
| Agent 循环 | `create_agent` 内部（实为 LangGraph） | `run()` 里的 `for` |
| 参数传错类型 | 错误回喂模型，让它自己修正 | 直接抛异常 |
| 工具内部报错 | 抛异常，整个调用失败 | 抛异常，整个调用失败 |
| 多轮记忆 | 传 `checkpointer` 即可 | 得自己存 messages |
| 中间过程 | 默认不可见 | 每轮打印 |

## 结论

`weather.py` 更方便维护，因为**一个函数就是一个工具**，不用再额外填写"工具名、参数、描述"那份说明书。

**加工具只加一个函数**，不会出现"忘了改另一处"的隐患。

**模型传错参数会自己改正**，不用你写错误处理。

反过来，`weather_native.py` 的价值在于透明：它把那层被框架藏起来的循环摆在你面前，读完就知道 Agent 不是魔法，就是"请求模型 → 执行函数 → 再请求模型"。

想搞懂原理看原生版，想写业务用框架版。