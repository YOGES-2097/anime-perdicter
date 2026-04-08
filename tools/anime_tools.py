from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

@tool
def search_anime(query: str) -> str:
    """Use this tool to search for an anime by name to get its exact synopsis, score, and genres."""
    try:
        # We use a secondary Gemini instance as our "Database"
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            temperature=0)
        
        # We give it a strict prompt so it acts like an API returning data, not a chatbot
        prompt = f"Provide the title, a score out of 10, the genres, and a short 2-sentence synopsis for the anime: '{query}'. Keep the response strictly factual and concise."
        
        response = llm.invoke(prompt)
        return response.content
        
    except Exception as e:
        return f"Failed to fetch anime data from Gemini: {e}"

@tool
def get_top_airing_anime() -> str:
    """Use this tool to get the current top airing anime to recommend to users."""
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
        
        prompt = "What are 3 of the most popular and highly rated anime airing right now? Format your response as a simple list with 'Title | Expected Score/10'."
        
        response = llm.invoke(prompt)
        return response.content
        
    except Exception as e:
        return f"Failed to fetch top anime from Gemini: {e}"

anime_tools = [search_anime, get_top_airing_anime]