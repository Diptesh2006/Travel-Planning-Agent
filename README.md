# minimal-travel-agent

A minimal AI travel planning web application built with **FastAPI** and **LangChain**.

It uses **Groq (Llama 3)** for high-speed inference and **Tavily** for real-time web search to generate detailed travel itineraries.

## Features
- **AI Agent**: Custom tool-calling loop using `llama-3.3-70b-versatile`.
- **Tools**: Weather (Open-Meteo) and Search (Tavily).
- **Frontend**: Simple HTML/JS interface.
- **Robust**: Handles multi-turn reasoning and ensures strict JSON output.

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/yourusername/minimal-travel-agent.git
    cd minimal-travel-agent
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3.  Configure API keys:
    - Rename `.env.example` to `.env`
    - Add your **Groq** and **Tavily** API keys.

## Usage

1.  Run the server:
    ```bash
    uvicorn app:app --reload
    ```

2.  Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.
