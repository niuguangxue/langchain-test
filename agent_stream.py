"""agent 流式输出：最小的可运行版本

跑法：
    python agent_stream.py
"""

import os
import sys

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.messages import HumanMessage, AIMessageChunk


@tool
def get_weather(city: str) -> str:
    """Get weather information for a given city.
    args:
        city: 城市名，小写英文
    """
    data = {
        "beijing": "晴，最高 21°C",
        "北京": "晴，最高 21°C",
        "shanghai": "多云，最高 18°C",
        "上海": "多云，最高 18°C",
    }
    return data.get(city.strip().lower(), "不知道这个城市")


def build_llm():
    key = os.getenv("DOUBAO_API_KEY")
    if not key:
        sys.exit("没找到 DOUBAO_API_KEY，先 export DOUBAO_API_KEY=你的key")
    return init_chat_model(
        "doubao-seed-2-1-pro-260915",
        model_provider="openai",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        api_key=key,
        temperature=0,
    )


def main():
    agent = create_agent(
        model=build_llm(),
        tools=[get_weather],
        system_prompt="你是个简洁的助手。", #不必每次都写系统提示词了，固定在创建时期就可以了
    )

    # 关键就这一行：invoke 换成 stream，返回值从"最终结果"变成"生成器"
    for chunk, meta in agent.stream(
        {"messages": [HumanMessage("北京天气怎么样？")]},
        stream_mode="messages",
    ):
        if not isinstance(chunk, AIMessageChunk):
            continue  # 这里还会混进 ToolMessage（工具返回），跳过

        # 1) 正文：一次只来几个字，直接打印
        if chunk.content:
            print(chunk.content, end="", flush=True)

        # 2) 工具调用：这时 content 是空的，参数还在一点点拼
        for tc in chunk.tool_call_chunks or []:
            if tc.get("name"):
                print(f"\n[决定调用 {tc['name']}]\n", end="")
            if tc.get("args"):
                print(tc["args"], end="", flush=True)

    print()


if __name__ == "__main__":
    main()
