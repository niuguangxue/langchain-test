import os

from pydantic import BaseModel, Field
from typing import Literal
from langchain.chat_models import init_chat_model

llm = init_chat_model(
    "doubao-seed-2-1-pro-260915",   
    model_provider="openai",        # 这样也可以
    base_url="https://ark.cn-beijing.volces.com/api/v3",
    api_key=os.getenv("DOUBAO_API_KEY"),
    temperature=0,
    extra_body = {"thinking":{"type": "enabled"}}
)


class Weather(BaseModel):
    """城市天气的结构化结果"""
    city: str = Field(description="城市名，小写英文")
    condition: Literal["sunny", "cloudy", "rain"] = Field(description="三选一")
    temp_c: float = Field(description="摄氏温度")

structured_llm = llm.with_structured_output(Weather)
obj = structured_llm.invoke("北京今天天气怎么样？")
print(obj)   # 直接拿到对象，不是字符串

