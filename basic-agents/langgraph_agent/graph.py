"""
LangGraph Agent with multi-LLM support and Tavily search
완전히 독립적인 구현 - 외부 의존성 없음
"""
import os
import logging
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import add_messages
from langgraph.prebuilt import create_react_agent
from tools import tavily_search

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class AgentState(TypedDict):
    """Agent state for message history"""
    messages: Annotated[list[BaseMessage], add_messages]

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

def create_graph():
    """Create LangGraph agent with tools"""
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
        
        # Create LangGraph agent (no AgentExecutor needed!)
        agent = create_react_agent(
            model=llm,
            tools=tools,
            state_modifier=system_prompt
        )
        
        logger.info("LangGraph agent created successfully")
        return agent
        
    except Exception as e:
        logger.error(f"Failed to create agent: {e}")
        raise

# Create and export graph for LangGraph deployment
graph = create_graph()

# Local testing
if __name__ == "__main__":
    import asyncio
    
    async def test_agent():
        """Test the agent locally"""
        try:
            # Test queries for different scenarios
            test_queries = [
                "What are the latest developments in AI?",
                "Search for Python best practices 2024",
                "Find information about LangGraph framework"
            ]
            
            print("\n" + "="*60)
            print(f"Testing LangGraph Agent with {os.getenv('LLM_PROVIDER', 'openai')}")
            print("="*60 + "\n")
            
            for query in test_queries[:1]:  # Test with first query
                print(f"Query: {query}")
                print("-" * 40)
                
                # Invoke agent
                result = await graph.ainvoke({
                    "messages": [HumanMessage(content=query)]
                })
                
                # Print response
                if result.get("messages"):
                    last_message = result["messages"][-1]
                    if isinstance(last_message, AIMessage):
                        print(f"Response:\n{last_message.content}\n")
                else:
                    print("No response received\n")
                    
        except Exception as e:
            print(f"Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Run test
    asyncio.run(test_agent())