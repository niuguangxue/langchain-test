"""agent 的结构化输出：response_format 的三种用法对照

跑法：
    python agent_structured.py            # 依次跑全部 4 个场景
    python agent_structured.py none       # 只跑某一个：none / auto / tool / provider / compare

每个场景都会打印 res.keys()，重点看 structured_response 这个键在不在。

实测现象（同一个 prompt、同一份 schema、temperature=0，多轮各跑 4 次）：
    response_format=Weather          0~2/4  ← 键在，值是 None：静默失败；本质是自动退化成了 ToolStrategy
    ToolStrategy(Weather)            1~2/4  ← 模型有时直接答文字，不肯调 Weather 工具
    ProviderStrategy(Weather)        4/4    ← 服务端强制，稳定

所以这里每个场景默认最多试 3 次 —— 不是掩盖问题，而是把"单次不可靠"变成可见的事实：
第一次是 None，print 出来给你看，再重试。生产里也应该这么做（见 tries 参数）。
"""

import os
import sys

from pydantic import BaseModel, Field, ValidationError
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy, ProviderStrategy
from langchain.tools import tool
from langchain.messages import HumanMessage


# ============ 1. 结构化结果的形状 ============
class Weather(BaseModel):
    """城市天气的结构化结果"""

    city: str = Field(description="城市名，小写英文，例如 beijing")
    condition: Literal["sunny", "cloudy", "rain"] = Field(
        description="天气状况，只能是 sunny / cloudy / rain 之一"
    )
    temp_c: float = Field(description="摄氏温度，只要数字，不要带 °C")


# ============ 2. 两个工具（假数据，和 weather.py 一致）============
@tool
def get_weather(city: str) -> str:
    """Get weather information for a given city."""
    weather_data = {
        "beijing": "sunny with a high of 21°C",
        "shanghai": "partly cloudy with a high of 18°C",
    }
    return weather_data.get(city.lower(), "I don't know the weather for that city.")


@tool
def get_city_population(city: str) -> int | str:
    """Return the population for a given city."""
    data = {"beijing": 21893095, "shanghai": 24874500}
    return data.get(city.lower(), "I don't know the population for that city.")


# ============ 3. 模型 ============
def build_llm():
    key = os.getenv("DOUBAO_API_KEY")
    if not key:
        sys.exit(
            "没找到 DOUBAO_API_KEY。\n"
            "  临时：export DOUBAO_API_KEY=你的key\n"
            "  或写进 ~/.zshrc 后开新终端"
        )
    return init_chat_model(
        "doubao-seed-2-1-pro-260915",
        model_provider="openai",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        api_key=key,
        temperature=0,
    )


PROMPT = "北京今天天气怎么样？顺便告诉我人口。"


# ============ 4. 通用跑法与观察点 ============
def show(title: str, agent, prompt: str = PROMPT, tries: int = 3):
    """跑一次 agent，把 structured_response 摊开看。

    tries：None 时重试的上限。结构化输出不是"调了就一定给"，
           模型可能绕开这套机制直接回一段文字，框架不会抛错，只会给你 None。
           所以调用方必须自己判断 None —— 这是这段代码最重要的教学点。
    """
    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)

    data = None
    res = None
    for i in range(1, tries + 1):
        res = agent.invoke({"messages": [HumanMessage(prompt)]})
        data = res.get("structured_response")
        if data is not None:
            break
        print(f"  第 {i} 次尝试: structured_response=None  ← 模型没走这条路，重试")

    print("返回的键:", sorted(res.keys()))

    if data is None:
        print(f"structured_response: {tries} 次都是 None  ← 这就是没生效")
        print("最后一条消息:", type(res["messages"][-1]).__name__)
        print("内容:", str(res["messages"][-1].content)[:300])
        return

    print("structured_response 类型:", type(data).__name__)
    print("structured_response 内容:", data)

    if isinstance(data, Weather):
        # 拿到的真是一个对象，可以按字段取值
        print(f"  字段访问 → city={data.city!r} condition={data.condition!r} temp_c={data.temp_c}")
        # 还能再校验一遍：对象是对象，合法是合法
        try:
            Weather.model_validate(data.model_dump())
            print("  重新校验: 通过")
        except ValidationError as e:
            print("  重新校验: 失败 →", e.errors())

    print("顺便看下最后一条消息:", str(res["messages"][-1].content)[:200])


def base_agent(llm, **kwargs):
    return create_agent(
        model=llm,
        tools=[get_weather, get_city_population],
        system_prompt="You are a helpful assistant about city weather and population.",
        **kwargs,
    )


# ============ 5. 四个场景 ============
def demo_none(llm):
    """对照组：不给 response_format，只有 messages"""
    # 本来就该是 None，不用重试
    show("① 不给 response_format（对照组）", base_agent(llm), tries=1)


def demo_auto(llm):
    """只给 pydantic 类，让框架自动挑策略"""
    show("② response_format=Weather（自动选策略）", base_agent(llm, response_format=Weather))


def demo_tool(llm):
    """强制走函数调用：把 schema 包成假工具，几乎任何模型都能用"""
    show(
        "③ ToolStrategy(Weather)（强制函数调用）",
        base_agent(llm, response_format=ToolStrategy(Weather)),
    )


def demo_provider(llm):
    """强制走服务端原生约束：模型/服务端不支持就会报错，这本身是有效信息"""
    show(
        "④ ProviderStrategy(Weather)（强制原生约束）",
        base_agent(llm, response_format=ProviderStrategy(Weather)),
    )


def demo_compare(llm):
    """同一个问题，比 ① 和 ② 的差别"""
    print("\n同一句 prompt：", PROMPT)
    print("\n[无 response_format] content 里可能是自由文本；")
    print("[有 response_format] content 可能空，结果在 structured_response 里。")
    demo_none(llm)
    demo_auto(llm)


SCENES = {
    "none": demo_none,
    "auto": demo_auto,
    "tool": demo_tool,
    "provider": demo_provider,
    "compare": demo_compare,
}
ORDER = ["none", "auto", "tool", "provider"]


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    llm = build_llm()

    if which:
        if which not in SCENES:
            sys.exit(f"未知场景 {which!r}，可选：{', '.join(SCENES)}")
        SCENES[which](llm)
        return

    for name in ORDER:
        try:
            SCENES[name](llm)
        except Exception as e:
            # 某个场景失败不影响后面（ProviderStrategy 很可能就是会失败的那一个）
            print(f"\n!! 场景 {name} 抛错: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
