#!/usr/bin/env python3
"""Test script for conversation-based training data loading."""

import sys
from pathlib import Path
from types import SimpleNamespace

# Add project root to path
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from train_grpo import create_training_data


def test_conversation_loading():
    """Test loading training data from conversation histories."""
    
    # Test with user system messages
    print("=" * 60)
    print("Test 1: Loading with --use_user_system_messages")
    print("=" * 60)
    
    args = SimpleNamespace(
        training_data_jsonl="data_demo/training_conversations_example.jsonl",
        scenarios_jsonl=None,
        scenario_filter=None,
        use_user_system_messages=True,
    )
    
    root_nodes = create_training_data(args)
    print(f"Loaded {len(root_nodes)} root nodes\n")
    
    for i, root in enumerate(root_nodes, 1):
        print(f"Root Node {i}:")
        print(f"  Role: {root.role}")
        print(f"  Message: {root.message}")
        print(f"  Depth: {root.depth}")
        print(f"  Children: {len(root.children)}")
        
        # Check system messages
        if "system_messages_user" in root.metadata:
            sys_msg = root.metadata["system_messages_user"]
            print(f"  System Messages (User): {sys_msg[0]['content'][:50]}...")
        
        # Get conversation history with user system messages
        history = root.get_conversation_history(system_messages_key="system_messages_user")
        print(f"  Full History Length: {len(history)} messages")
        for j, msg in enumerate(history):
            print(f"    [{j}] {msg['role']}: {msg['content'][:50]}...")
        
        print()
    
    # Test with assistant system messages (default)
    print("=" * 60)
    print("Test 2: Loading without --use_user_system_messages")
    print("=" * 60)
    
    args2 = SimpleNamespace(
        training_data_jsonl="data_demo/training_conversations_example.jsonl",
        scenarios_jsonl=None,
        scenario_filter=None,
        use_user_system_messages=False,
    )
    
    root_nodes2 = create_training_data(args2)
    print(f"Loaded {len(root_nodes2)} root nodes\n")
    
    root = root_nodes2[0]
    print(f"Sample Root Node:")
    print(f"  Role: {root.role}")
    print(f"  Message: {root.message}")
    
    # Check system messages
    if "system_messages_assistant" in root.metadata:
        sys_msg = root.metadata["system_messages_assistant"]
        print(f"  System Messages (Assistant): {sys_msg[0]['content'][:50]}...")
    
    # Get conversation history with assistant system messages
    history = root.get_conversation_history(system_messages_key="system_messages_assistant")
    print(f"  Full History Length: {len(history)} messages")
    for j, msg in enumerate(history):
        print(f"    [{j}] {msg['role']}: {msg['content'][:50]}...")
    
    print("\n" + "=" * 60)
    print("✅ All tests passed!")
    print("=" * 60)


def test_backward_compatibility():
    """Test that scenario-based loading still works."""
    
    print("\n" + "=" * 60)
    print("Test 3: Backward Compatibility with scenarios.jsonl")
    print("=" * 60)
    
    args = SimpleNamespace(
        training_data_jsonl=None,
        scenarios_jsonl="data_demo/scenarios.jsonl",
        scenario_filter=None,
        use_user_system_messages=False,
    )
    
    root_nodes = create_training_data(args)
    print(f"Loaded {len(root_nodes)} root nodes from scenarios.jsonl")
    
    root = root_nodes[0]
    print(f"\nSample Root Node:")
    print(f"  Role: {root.role}")
    print(f"  Message: {root.message}")
    print(f"  Metadata keys: {list(root.metadata.keys())}")
    
    print("\n✅ Backward compatibility maintained!")


if __name__ == "__main__":
    try:
        test_conversation_loading()
        test_backward_compatibility()
        print("\n🎉 All tests completed successfully!")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


