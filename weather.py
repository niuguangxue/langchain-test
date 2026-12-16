import os
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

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

def get_weather(city: str) -> str:
    """Get weather information for a given city."""
    weather_data = {
            "beijing": "sunny with a high of 21°C",
            "shanghai": "partly cloudy with a high of 18°C",
            "guangzhou": "cloudy with a high of 16°C",
            "shenzhen": "sunny with a high of 21°C",
    }
    return weather_data.get(city.lower(), "I don't know the weather for that city.")

llm = ChatOpenAI(
    model="doubao-seed-2-1-pro-260915",  # 指定具体的豆包模型版本
    api_key=os.getenv("DOUBAO_API_KEY"),    # 填入你在火山引擎/豆包平台申请的 API Key
    base_url="https://ark.cn-beijing.volces.com/api/v3", # 豆包官方兼容接口地址
    temperature=0
)


agent = create_agent(
    model=llm,
    tools=[get_weather, get_city_population],
    system_prompt="""
    You are a helpful assistant that can answer questions about city weather and population.
    """,
)

user_input = "What is the weather and the population of beijing?"
print(f"{user_input}")

result = agent.invoke({
    "messages":[{"role": "user", "content": user_input}]
})

print(f"AI助手: {result['messages'][-1].content}")

