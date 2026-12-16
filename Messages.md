langchain的两个核心概念
一个协议：Runnable
一个格式：Message

```
ABC
└─ Serializable                    可序列化
   └─ BaseMessage                  .type / .content / .id
      ├─ SystemMessage             type="system"
      ├─ HumanMessage              type="human"
      ├─ AIMessage                 type="ai"       + tool_calls / usage_metadata
      ├─ ToolMessage               type="tool"     + tool_call_id
      ├─ ChatMessage               type="chat"     + role（任意角色名）
      ├─ FunctionMessage           type="function" 旧版遗留
      ├─ RemoveMessage             删除历史用
      └─ BaseMessageChunk          流式片段基类
         ├─ AIMessageChunk         = AIMessage + BaseMessageChunk
         ├─ HumanMessageChunk      = HumanMessage + BaseMessageChunk
         ├─ SystemMessageChunk     = SystemMessage + BaseMessageChunk
         └─ ToolMessageChunk       = ToolMessage + BaseMessageChunk

```