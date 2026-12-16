import os
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

@tool
def get_city_population(city: str) -> int | None:
    """
    Return the population for a given city.

    Args:
        city: The name of the city.

    Returns:
        The population count if the city exists; otherwise, None.
    """
    city_population_data = {
        "beijing": 21893095,
        "shanghai": 24874500,
        "new york": 8336817,
    }
    # Look up the population by city name.
    return city_population_data.get(city.lower(), "I don't know the population for that city.")

@tool
def get_weather(city: str) -> str:
    """Get weather information for a given city."""
    weather_data = {
            "beijing": "sunny with a high of 21°C",
            "shanghai": "partly cloudy with a high of 18°C",
            "guangzhou": "cloudy with a high of 16°C",
            "shenzhen": "sunny with a high of 21°C",
    }
    return weather_data.get(city.lower(), "I don't know the weather for that city.")

# llm = ChatOpenAI(
#     model="doubao-seed-2-1-pro-260915",  # 指定具体的豆包模型版本
#     api_key=os.getenv("DOUBAO_API_KEY"),    # 填入你在火山引擎/豆包平台申请的 API Key
#     base_url="https://ark.cn-beijing.volces.com/api/v3", # 豆包官方兼容接口地址
#     temperature=0
# )

llm = init_chat_model(
    "openai:doubao-seed-2-1-pro-260915",   # 关键：必须带 openai: 前缀
    base_url="https://ark.cn-beijing.volces.com/api/v3",
    api_key=os.getenv("DOUBAO_API_KEY"),
    temperature=0,
)

llm1 = init_chat_model(
    "doubao-seed-2-1-pro-260915",   
    model_provider="openai",        # 这样也可以
    base_url="https://ark.cn-beijing.volces.com/api/v3",
    api_key=os.getenv("DOUBAO_API_KEY"),
    temperature=0,
    extra_body = {"thinking":{"type": "enabled"}}
)

agent = create_agent(
    model=llm1,
    tools=[get_weather, get_city_population],
    system_prompt="""
    You are a helpful assistant that can answer questions about city weather and population.
    """,
)

user_input = "What is the weather and the population of beijing?"
print(f"{user_input}")

# 这里是调用 agent
# result = agent.invoke({
#     "messages":[{"role": "user", "content": user_input}]
# })
# print(f"AI助手: {result['messages'][-1].content}")

result1 = agent.invoke({
    "messages":[
        SystemMessage(content="You are a helpful assistant that can answer questions about city weather and population."),
        HumanMessage(content=user_input)
    ]
})

print(f"AI助手: {result1['messages'][-1].content}")

# 这里是调用模型
# result = llm1.invoke("who are you?")
# print(f"模型: {result}")

# 模型调用，输入是字符串、元组列表或字典列表都可以，输出一个AIMessage
# Agent调用，输入必须是dict，输出也是dict，键是messages
