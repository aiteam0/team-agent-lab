"""
LangServe FastAPI Server with multi-LLM support
완전히 독립적인 구현 - 외부 의존성 없음
"""
import os
import logging
from typing import Dict, Any
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langserve import add_routes
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage
from tools import tavily_search

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def get_llm():
    """
    Create LLM instance based on environment variables
    No factory pattern - direct implementation for independence
    """
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    streaming = os.getenv("LLM_STREAMING", "true").lower() == "true"
    max_tokens = int(os.getenv("LLM_MAX_TOKENS", "2000"))
    
    logger.info(f"Initializing LLM provider: {provider}")
    
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4"),
            api_key=api_key,
            temperature=temperature,
            streaming=streaming,
            max_tokens=max_tokens
        )
    
    elif provider == "azure":
        from langchain_openai import AzureChatOpenAI
        
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
        
        if not all([api_key, endpoint, deployment]):
            raise ValueError("Azure OpenAI configuration incomplete. Check AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, and AZURE_OPENAI_DEPLOYMENT")
        
        return AzureChatOpenAI(
            azure_deployment=deployment,
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
            temperature=temperature,
            streaming=streaming,
            max_tokens=max_tokens
        )
    
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not found in environment variables")
        
        return ChatAnthropic(
            model=os.getenv("ANTHROPIC_MODEL", "claude-3-opus-20240229"),
            api_key=api_key,
            temperature=temperature,
            streaming=streaming,
            max_tokens=max_tokens
        )
    
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}. Supported: openai, azure, anthropic")

def create_agent():
    """Create LangGraph style agent (no AgentExecutor needed)"""
    try:
        # Create LLM instance
        llm = get_llm()
        logger.info(f"LLM initialized successfully: {os.getenv('LLM_PROVIDER', 'openai')}")
        
        # Set up tools
        tools = [tavily_search]
        logger.info(f"Tools configured: {[tool.name for tool in tools]}")
        
        # System prompt from environment or default
        system_prompt = os.getenv(
            "AGENT_SYSTEM_PROMPT",
            f"""You are a helpful AI assistant with web search capabilities.
            Use web search to find current and accurate information when needed.
            Always provide well-structured and informative responses.
            Current LLM Provider: {os.getenv('LLM_PROVIDER', 'openai')}
            Available tools: Tavily web search"""
        )
        
        # Create LangGraph's create_react_agent - returns complete executable graph
        agent = create_react_agent(
            model=llm,
            tools=tools,
            state_modifier=system_prompt
        )
        
        logger.info("Agent created successfully")
        return agent
        
    except Exception as e:
        logger.error(f"Failed to create agent: {e}")
        raise

# Create FastAPI app
app = FastAPI(
    title=os.getenv("API_TITLE", "Multi-LLM Agent API"),
    description="AI Agent with Tavily web search and multi-LLM support",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
cors_origins = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize agent
try:
    agent = create_agent()
    logger.info(f"Agent initialized with {os.getenv('LLM_PROVIDER', 'openai')} provider")
except Exception as e:
    logger.error(f"Failed to initialize agent: {e}")
    agent = None

# Add LangServe routes
if agent:
    add_routes(
        app,
        agent,  # LangGraph agent directly (no AgentExecutor!)
        path="/agent",
        enable_feedback_endpoint=True,
        enable_public_trace_link_endpoint=True,
        playground_type="default"
    )
    logger.info("LangServe routes added successfully")

# Health check endpoint
@app.get("/health")
async def health_check():
    """Check if the service is healthy"""
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    return {
        "status": "healthy",
        "provider": os.getenv("LLM_PROVIDER", "openai"),
        "model": os.getenv(f"{os.getenv('LLM_PROVIDER', 'openai').upper()}_MODEL", "N/A")
    }

# Configuration info endpoint
@app.get("/config")
async def get_config():
    """Get current configuration (excluding sensitive data)"""
    return {
        "llm_provider": os.getenv("LLM_PROVIDER", "openai"),
        "search_depth": os.getenv("TAVILY_SEARCH_DEPTH", "advanced"),
        "max_results": os.getenv("TAVILY_MAX_RESULTS", "5"),
        "streaming": os.getenv("LLM_STREAMING", "true"),
        "temperature": os.getenv("LLM_TEMPERATURE", "0.7"),
        "max_tokens": os.getenv("LLM_MAX_TOKENS", "2000")
    }

# Test endpoint for quick testing
@app.post("/test")
async def test_agent(query: str = "What are the latest AI developments?"):
    """Test the agent with a simple query"""
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        result = await agent.ainvoke({
            "messages": [HumanMessage(content=query)]
        })
        
        # Extract the last message
        if result.get("messages"):
            last_message = result["messages"][-1]
            return {
                "query": query,
                "response": last_message.content,
                "provider": os.getenv("LLM_PROVIDER", "openai")
            }
        else:
            return {"error": "No response from agent"}
            
    except Exception as e:
        logger.error(f"Test failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Root endpoint
@app.get("/")
async def root():
    """Welcome message"""
    return {
        "message": "Multi-LLM Agent API with Tavily Search",
        "docs": "/docs",
        "playground": "/agent/playground",
        "health": "/health",
        "config": "/config"
    }

# Error handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Global error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)}
    )

if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv("SERVER_HOST", "0.0.0.0")
    port = int(os.getenv("SERVER_PORT", "8000"))
    reload = os.getenv("SERVER_RELOAD", "true").lower() == "true"
    
    logger.info(f"Starting server on {host}:{port}")
    logger.info(f"API documentation: http://{host}:{port}/docs")
    logger.info(f"LangServe playground: http://{host}:{port}/agent/playground")
    
    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        reload=reload,
        log_level=os.getenv("LOG_LEVEL", "info").lower()
    )