# ============================================================================
# FILE: main.py
# ============================================================================
"""Main entry point for the RAG CLI application."""
from datastore import Datastore
from config import TOP_N_RESULTS

def print_welcome():
    """Print welcome message."""
    print("="*60)
    print("🚀 MODULAR RAG CHATBOT - Local Ollama Version")
    print("="*60)
    print("Features:")
    print("  • Batch embedding processing for 10x faster indexing")
    print("  • Vectorized similarity search")
    print("  • Persistent database with caching")
    print("  • Performance monitoring")
    print("="*60)


def print_commands():
    """Print available commands."""
    print("\nAvailable Commands:")
    print("  • Ask any question naturally")
    print("  • 'load <filepath>' - Index a new dataset")
    print("  • 'stats' - Show performance statistics")
    print("  • 'clear' - Clear the database")
    print("  • 'help' - Show this help message")
    print("  • 'exit' or 'quit' - Exit the application")


def main():
    """Main application loop."""
    print_welcome()
    
    # Initialize datastore
    datastore = Datastore(load_existing=True)
    
    # Check if database is empty
    if len(datastore.vector_db) == 0:
        print("\n⚠️ Database is empty! Please load a dataset first.")
        dataset_path = input("Enter dataset file path (or press Enter to skip): ").strip()
        
        if dataset_path:
            print(f"\n📂 Loading dataset from: {dataset_path}")
            datastore.index_dataset(dataset_path, batch_size=50)
    
    print_commands()
    
    # Main loop
    while True:
        try:
            user_input = input("\n💬 You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Saving database and exiting. Goodbye!")
                datastore.save_database()
                break
            
            elif user_input.lower() == 'help':
                print_commands()
            
            elif user_input.lower() == 'stats':
                datastore.print_stats()
            
            elif user_input.lower() == 'clear':
                confirm = input("⚠️ Are you sure you want to clear the database? (yes/no): ")
                if confirm.lower() == 'yes':
                    datastore.clear_database()
            
            elif user_input.lower().startswith('load '):
                filepath = user_input[5:].strip()
                print(f"\n📂 Loading dataset from: {filepath}")
                datastore.index_dataset(filepath, batch_size=50)
            
            else:
                # Process as a query
                if len(datastore.vector_db) == 0:
                    print("⚠️ Database is empty! Please load a dataset first using 'load <filepath>'")
                    continue
                
                datastore.query(user_input, top_n=TOP_N_RESULTS, show_sources=True)
        
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Saving database and exiting...")
            datastore.save_database()
            break
        
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            print("Please try again or type 'help' for available commands.")


if __name__ == "__main__":
    main()