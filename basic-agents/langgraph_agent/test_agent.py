#!/usr/bin/env python
"""
Test script for LangGraph agent with all LLM providers
"""
import os
import sys
import asyncio
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

async def test_provider(provider: str):
    """Test agent with specific LLM provider"""
    print(f"\n{'='*60}")
    print(f"Testing with {provider.upper()} Provider")
    print('='*60)
    
    # Set the provider
    original_provider = os.getenv("LLM_PROVIDER")
    os.environ["LLM_PROVIDER"] = provider
    
    try:
        # Import graph after setting provider
        from graph import create_graph
        
        # Create agent
        agent = create_graph()
        print(f"✅ Agent created successfully with {provider}")
        
        # Test queries
        test_queries = [
            "What is LangGraph framework?",
            "Search for the latest Python 3.12 features",
            "Find information about Tavily search API"
        ]
        
        for query in test_queries[:1]:  # Test with first query
            print(f"\n📝 Query: {query}")
            print("-" * 40)
            
            try:
                # Invoke agent
                result = await agent.ainvoke({
                    "messages": [HumanMessage(content=query)]
                })
                
                # Extract response
                if result.get("messages"):
                    last_message = result["messages"][-1]
                    response = last_message.content
                    
                    # Truncate long responses for display
                    if len(response) > 500:
                        response = response[:500] + "..."
                    
                    print(f"✅ Response:\n{response}\n")
                else:
                    print("❌ No response received\n")
                    
            except Exception as e:
                print(f"❌ Query failed: {e}\n")
                
    except Exception as e:
        print(f"❌ Failed to create agent with {provider}: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Restore original provider
        if original_provider:
            os.environ["LLM_PROVIDER"] = original_provider

async def main():
    """Main test function"""
    print("\n" + "🚀 " * 20)
    print("LANGGRAPH AGENT TEST SUITE")
    print("🚀 " * 20)
    
    # Check for required environment variables
    providers_to_test = []
    
    # Check OpenAI
    if os.getenv("OPENAI_API_KEY"):
        providers_to_test.append("openai")
        print("✅ OpenAI API key found")
    else:
        print("⚠️  OpenAI API key not found - skipping OpenAI tests")
    
    # Check Azure OpenAI
    if all([
        os.getenv("AZURE_OPENAI_API_KEY"),
        os.getenv("AZURE_OPENAI_ENDPOINT"),
        os.getenv("AZURE_OPENAI_DEPLOYMENT")
    ]):
        providers_to_test.append("azure")
        print("✅ Azure OpenAI configuration found")
    else:
        print("⚠️  Azure OpenAI configuration incomplete - skipping Azure tests")
    
    # Check Anthropic
    if os.getenv("ANTHROPIC_API_KEY"):
        providers_to_test.append("anthropic")
        print("✅ Anthropic API key found")
    else:
        print("⚠️  Anthropic API key not found - skipping Anthropic tests")
    
    # Check Tavily
    if os.getenv("TAVILY_API_KEY"):
        print("✅ Tavily API key found")
    else:
        print("❌ TAVILY_API_KEY not found - this is required!")
        return
    
    if not providers_to_test:
        print("\n❌ No LLM providers configured. Please set up at least one provider in .env")
        return
    
    print(f"\n📋 Will test {len(providers_to_test)} provider(s): {', '.join(providers_to_test)}")
    
    # Test each provider
    for provider in providers_to_test:
        await test_provider(provider)
    
    print("\n" + "="*60)
    print("✅ All tests completed!")
    print("="*60)

if __name__ == "__main__":
    asyncio.run(main())