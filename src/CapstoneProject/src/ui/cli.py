"""
CLI Interface for CPG Decision Support Agent
Run with: python cli.py
"""
import argparse
import sys
from pathlib import Path
import pandas as pd
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data_loader import DataLoader
from src.agent import CPGDecisionAgent, AgentMemory


def main():
    parser = argparse.ArgumentParser(
        description="CPG Decision Support Agent - CLI"
    )
    
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Path to sales data file (CSV or Parquet)'
    )
    
    parser.add_argument(
        '--query',
        type=str,
        help='Business question to ask'
    )
    
    parser.add_argument(
        '--report',
        action='store_true',
        help='Generate executive report'
    )
    
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Start interactive mode'
    )
    
    parser.add_argument(
        '--mock-llm',
        action='store_true',
        default=True,
        help='Use mock LLM (no API key required)'
    )
    
    parser.add_argument(
        '--provider',
        type=str,
        default='openai',
        choices=['openai', 'azure_openai'],
        help='LLM provider'
    )
    
    args = parser.parse_args()
    
    # Load data
    print(f"\n🔄 Loading data from {args.data}...")
    print("the provided are are as below", args)
    loader = DataLoader(use_spark=False)
    df = loader.load_data(args.data)
    print(f"✓ Loaded {len(df)} records")
    
    # Initialize agent
    print(f"\n🤖 Initializing agent (provider: {args.provider})...")
    agent = CPGDecisionAgent(
        df,
        use_mock=False,
        use_langchain=True
    )
    print("✓ Agent initialized")
    
    # Process request
    if args.report:
        generate_report(agent)
    elif args.query:
        ask_question(agent, args.query)
    elif args.interactive:
        interactive_mode(agent)
    else:
        print("\n❌ Please specify --query, --report, or --interactive")
        parser.print_help()


def ask_question(agent, question):
    """Ask a single question"""
    print(f"\n❓ Question: {question}")
    print("\n🔍 Processing...\n")
    
    response = agent.query(question)
    
    print("="*70)
    print("ANSWER")
    print("="*70)
    print(response['answer'])
    print("="*70)
    
    if 'supporting_data' in response:
        print("\n📊 Supporting Data:")
        print(json.dumps(response['supporting_data'], indent=2)[:500] + "...")


def generate_report(agent):
    """Generate executive report"""
    print("\n📋 Generating Executive Report...\n")
    
    report = agent.generate_executive_report()
    
    print("="*70)
    print("EXECUTIVE REPORT")
    print("="*70)
    print(report)
    print("="*70)
    
    # Save to file
    output_file = "executive_report.txt"
    with open(output_file, 'w') as f:
        f.write(report)
    print(f"\n💾 Report saved to {output_file}")


def interactive_mode(agent):
    """Interactive chat mode"""
    print("\n" + "="*70)
    print("CPG DECISION SUPPORT AGENT - Interactive Mode")
    print("="*70)
    print("\nType your questions below. Commands:")
    print("  'exit' or 'quit' - Exit the session")
    print("  'report' - Generate executive report")
    print("  'help' - Show available commands")
    print("="*70 + "\n")
    
    memory = AgentMemory()
    
    while True:
        try:
            question = input("\n❓ You: ").strip()
            
            if not question:
                continue
            
            # Handle commands
            if question.lower() in ['exit', 'quit']:
                print("\n👋 Goodbye!")
                break
            
            elif question.lower() == 'report':
                report = agent.generate_executive_report()
                print(f"\n🤖 Agent:\n{report}")
                memory.add_interaction(question, report, tool_used='report')
                continue
            
            elif question.lower() == 'help':
                print("\nAvailable commands:")
                print("  exit/quit - Exit interactive mode")
                print("  report - Generate executive report")
                print("  help - Show this help")
                print("\nOr ask any business question!")
                continue
            
            # Process question
            response = agent.query(question)
            answer = response.get('answer', 'No response generated')
            
            print(f"\n🤖 Agent:\n{answer}")
            
            # Add to memory
            memory.add_interaction(
                question,
                answer,
                tool_used=response.get('method')
            )
        
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
    
    # Session summary
    summary = memory.get_summary()
    print(f"\n📊 Session Summary:")
    print(f"  Total interactions: {summary['total_interactions']}")
    print(f"  Topics discussed: {', '.join(summary['recent_topics'])}")


if __name__ == "__main__":
    main()
