import os
import json
import logging
import requests
from dotenv import load_dotenv

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

# Imports for manual tool calling flow
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

# -----------------------
# Tools
# -----------------------
search_tool = TavilySearchResults(max_results=5)

@tool
def weather(city: str) -> str:
    """Get a short 3-day weather summary for a city."""
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=10
        ).json()

        if not geo.get("results"):
            return f"Could not find city: {city}"

        lat = geo["results"][0]["latitude"]
        lon = geo["results"][0]["longitude"]

        wx = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "forecast_days": 3,
                "timezone": "auto"
            },
            timeout=10
        ).json()

        d = wx.get("daily", {})
        dates = d.get("time", [])
        tmax = d.get("temperature_2m_max", [])
        tmin = d.get("temperature_2m_min", [])
        pop  = d.get("precipitation_probability_max", [])

        if not dates:
            return "Weather unavailable."

        out = []
        for i in range(len(dates)):
            out.append(f"{dates[i]}: {tmin[i]}–{tmax[i]}°C, rain {pop[i]}%")
        return " | ".join(out)
    except Exception as e:
        return f"Weather tool error: {e}"

# Map for easy lookup
tools = [search_tool, weather]
tools_map = {t.name: t for t in tools}

# -----------------------
# Model & Routes
# -----------------------

@app.get("/", response_class=HTMLResponse)
def home():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/plan")
def plan(payload: dict):
    try:
        # Initialize Model
        llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.4)
        llm_with_tools = llm.bind_tools(tools)
        
        # Prepare User Input
        destination = payload.get("destination", "")
        days = payload.get("days", 3)
        budget = payload.get("budget_inr")
        style = payload.get("style", "balanced")
        interests = payload.get("interests", "")
        msg = payload.get("message", "")

        user_content = json.dumps({
            "destination": destination, 
            "days": days, 
            "preferences": {"budget": budget, "style": style, "interests": interests},
            "request": msg
        })

        SYSTEM_PROMPT = """
        You are a travel agent. Use tools (search_tool, weather) to plan a trip.
        Output allowed: STRICT JSON ONLY. No markdown.
        JSON Schema:
        {
          "destination": "...",
          "days": 0,
          "preferences": {},
          "weather_summary": "...",
          "itinerary": [{"day": 1, "activities": ["..."]}]
        }
        """

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_content)
        ]

        # 1. First Call
        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)

        # 2. Tool Execution Loop (Multi-turn support)
        # We loop until the model stops calling tools, or we hit a limit (e.g., 3 turns)
        params = {"max_turns": 3, "turn": 0}
        
        while ai_msg.tool_calls and params["turn"] < params["max_turns"]:
            logger.info(f"Turn {params['turn']}: Processing {len(ai_msg.tool_calls)} tool calls")
            params["turn"] += 1
            
            for tool_call in ai_msg.tool_calls:
                tool_name = tool_call["name"].lower()
                selected_tool = tools_map.get(tool_name) or tools_map.get(tool_name.replace("_", ""))
                
                if not selected_tool:
                    # Fallback or error for unknown tool
                    logger.warning(f"Unknown tool called: {tool_name}")
                    content = f"Error: Tool {tool_name} not found."
                    # We must append a result to keep history consistent
                    messages.append(ToolMessage(tool_call_id=tool_call["id"], content=content))
                    continue
                
                # Execute tool
                try:
                    # Note: invoke(tool_call) usually returns a ToolMessage automatically 
                    # if using correctly updated LangChain packages.
                    # If not, we might need to manually wrap it. 
                    # For safety with loose versions, let's trust the invoke behavior first
                    # but if it returns a string, we wrap it.
                    tool_output = selected_tool.invoke(tool_call)
                    
                    if not isinstance(tool_output, ToolMessage):
                        # Construct proper ToolMessage if raw output returned
                        tool_output = ToolMessage(
                            tool_call_id=tool_call["id"], 
                            content=str(tool_output)
                        )
                    
                    messages.append(tool_output)
                    
                except Exception as e:
                    logger.error(f"Tool execution failed: {e}")
                    messages.append(ToolMessage(tool_call_id=tool_call["id"], content=f"Error: {str(e)}"))

            # Get next response from model
            ai_msg = llm_with_tools.invoke(messages)
            messages.append(ai_msg)

        # 3. Final processing
        text = ai_msg.content
        logger.info(f"Final Model Content: {text}")
        
        # If still empty (model returned tool calls again after max turns, or hallucinated), provide fallback
        if not text:
            return {"error": "Model failed to generate a final itinerary after tool use.", "debug_info": "Max turns reached or empty response."}

        # Cleanup Markdown
        if text.startswith("```json"): text = text[7:]
        if text.startswith("```"): text = text[3:]
        if text.endswith("```"): text = text[:-3]
        
        # Robust JSON extraction
        try:
            # 1. Try to find the JSON object within the text (start from first '{', end at last '}')
            start = text.find('{')
            end = text.rfind('}')
            
            if start != -1 and end != -1:
                json_str = text[start : end + 1]
                return json.loads(json_str)
            
            # 2. Fallback: try loading the whole text if no brackets found (unlikely for valid JSON)
            return json.loads(text.strip())
            
        except Exception as e:
            logger.error(f"JSON Parse Error: {e}")
            return {"error": f"JSON Parse Error: {str(e)}", "raw": text}

    except Exception as e:
        logger.error(f"Error: {e}")
        return {"error": str(e)}
