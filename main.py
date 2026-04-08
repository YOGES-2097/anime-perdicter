import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, ToolMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from typing import Annotated, TypedDict
from tools.anime_tools import anime_tools

load_dotenv()

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.5)
llm_with_tools = llm.bind_tools(anime_tools)

def chatbot_node(state: State):
    persona = SystemMessage(content="You are an expert Anime Recommendation Agent. Use your tools to check real anime scores and synopses before predicting what the user should watch next.")
    
    messages_to_pass = [persona] + state["messages"]
    
    response = llm_with_tools.invoke(messages_to_pass)
    return {"messages": [response]}

def tool_executor_node(state: State):
    last_message = state["messages"][-1]
    tool_messages = []
    tool_map = {t.name: t for t in anime_tools}
    
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        
        if tool_name in tool_map:
            tool_result = tool_map[tool_name].invoke(tool_args)
            
            tool_messages.append(
                ToolMessage(
                    content=str(tool_result), 
                    name=tool_name, 
                    tool_call_id=tool_call["id"]
                )
            )
    return {"messages": tool_messages}

def should_continue(state: State):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END

graph = StateGraph(State)
graph.add_node("chatbot", chatbot_node)
graph.add_node("tools", tool_executor_node)

graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot", should_continue)
graph.add_edge("tools", "chatbot")

memory = MemorySaver()
app = graph.compile(checkpointer=memory)

if __name__ == "__main__":
    print("\n" + "="*50)
    print("Anime Prediction Agent Ready!")
    print("Try asking: 'what should I watch?'")
    print("="*50)
    
    config = {"configurable": {"thread_id": "yoges_anime_session_01"}}
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ['q', 'quit', 'exit']:
            print("Shutting down... Goodbye!")
            break
        events = app.stream({"messages": [("user", user_input)]}, config=config, stream_mode="values")
        
        for event in events:
            last_msg = event["messages"][-1]
            
            if last_msg.type == "ai" and last_msg.tool_calls:
                print(f"   [Searching Anime Database via: {last_msg.tool_calls[0]['name']}...]")
            
            elif last_msg.type == "ai" and not last_msg.tool_calls:
                print(f"Bot: {last_msg.content}")