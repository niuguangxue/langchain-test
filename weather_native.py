"""weather_native.py · 不依赖 LangChain，用 OpenAI SDK 手写一个 Agent

Agent 的本质就是下面这个循环，LangChain 只是把这些活儿包起来了：

    1. 把 Python 函数翻译成 tools 里的 JSON 说明书
    2. 把消息发给模型，看它要不要调工具
    3. 要就执行函数，把结果按 tool_call_id 塞回消息列表
    4. 再发一次，直到它不再要工具

跑法：
    export DOUBAO_API_KEY=你的key
    python3 weather_native.py

client.chat.completions.create 走的是 OpenAI 兼容协议，
换厂商只改 BASE_URL 和 MODEL 两个常量，循环逻辑不用动。
"""
import json
import os

from openai import OpenAI

API_KEY = os.getenv("DOUBAO_API_KEY") or os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
MODEL = os.getenv("OPENAI_MODEL", "doubao-seed-2-1-pro-260915")

# ---------- 1. 工具：普通函数 + 一份给模型看的说明书 ----------
WEATHER = {
    "beijing": "晴，最高 21°C，最低 3°C",
    "shanghai": "多云，最高 18°C，最低 8°C",
    "guangzhou": "阴，最高 16°C，最低 11°C",
    "shenzhen": "晴，最高 21°C，最低 14°C",
}


def get_weather(city: str) -> str:
    """查询城市天气。city 用英文城市名，例如 shenzhen。"""
    return WEATHER.get(city.strip().lower(), f"没有「{city}」的天气数据")


# 名字 → 真函数。模型只返回名字字符串，靠这张表找到能执行的东西。
REGISTRY = {"get_weather": get_weather}

# 模型看不到你的代码，只看到这段 JSON。@tool 干的就是自动生成它。
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询城市天气，返回温度和天气状况",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "英文城市名，小写，如 shenzhen"},
            },
            "required": ["city"],
        },
    },
}]

# ---------- 2. 客户端（惰性创建，import 这个文件不会发请求）----------
_client = None


def client() -> OpenAI:
    global _client
    if _client is None:
        if not API_KEY:
            raise SystemExit("请先 export DOUBAO_API_KEY=你的key")
        _client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    return _client


# ---------- 3. Agent 循环 ----------
def run(question: str, max_steps: int = 5) -> str:
    messages = [
        {"role": "system", "content": "你是天气助手。回答天气必须调用 get_weather，不要编造数据。"},
        {"role": "user", "content": question},
    ]

    for step in range(1, max_steps + 1):
        resp = client().chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            temperature=0.1,
        )
        msg = resp.choices[0].message

        # 这条回复必须进历史。它带着 tool_calls 和各自的 id，少了它，
        # 下一轮塞工具结果时 API 会报"找不到对应的 tool_call_id"。
        entry = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.function.name, "arguments": c.function.arguments},
                }
                for c in msg.tool_calls
            ]
        messages.append(entry)

        if not msg.tool_calls:
            print(f"（第 {step} 轮，模型不再需要工具，收尾）")
            return msg.content or ""

        for c in msg.tool_calls:
            args = json.loads(c.function.arguments or "{}")
            name = c.function.name
            result = REGISTRY[name](**args) if name in REGISTRY else f"没有名为 {name} 的工具"
            print(f"  [工具] {name}({args}) -> {result}")
            # role 必须是 tool，tool_call_id 要和模型给的 id 对上，否则模型不认账
            messages.append({"role": "tool", "tool_call_id": c.id, "content": result})

    return f"超过 {max_steps} 轮还没结束，可能有死循环"


def main():
    question = "What is the weather in Shenzhen?"
    print(f"用户: {question}")
    print(f"AI助手: {run(question)}")


if __name__ == "__main__":
    main()