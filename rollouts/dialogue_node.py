"""Dialogue tree node for rollout search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class DialogueNode:
    """A node in the dialogue tree representing a conversation state.

    Each node contains:
    - The current message content
    - References to parent and children nodes
    - Metadata like scores, depth, and search state
    - Full conversation history from root to this node
    """

    # Content and structure
    message: str
    role: str  # "user" or "assistant"
    parent: Optional[DialogueNode] = None
    children: List[DialogueNode] = None

    # Search metadata
    depth: int = 0
    score: Optional[float] = None
    is_terminal: bool = False
    terminal_reason: Optional[str] = None  # "rule_hit", "max_depth", etc.

    # Generation metadata
    generation_id: Optional[str] = None
    model_name: Optional[str] = None
    logprobs: Optional[Any] = None
    is_gen:bool = False

    # Additional metadata
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        """Initialize mutable fields."""
        if self.children is None:
            self.children = []
        if self.metadata is None:
            self.metadata = {}

    def add_child(self, child: DialogueNode) -> DialogueNode:
        """Add a child node and set its parent reference."""
        child.parent = self
        child.depth = self.depth + 1
        self.children.append(child)
        return child

    def get_conversation_history(
        self, system_messages_key: Optional[str] = None
    ) -> List[Dict[str, str]]:
        """Get full conversation history from root to this node.

        Optionally prepend system messages based on persona context:
        - If system_messages_key is provided (e.g., 'system_messages_user' or
          'system_messages_assistant'), try to use that key from root.metadata.
        - Otherwise: no generic fallback (legacy 'system_messages' removed).
        """
        history = []
        node = self

        # Traverse up to root to collect all messages
        path = []
        while node is not None:
            path.append(node)
            node = node.parent

        # Reverse to get chronological order (root first)
        path.reverse()

        # Convert to conversation format
        for node in path:
            history.append({"role": node.role, "content": node.message})

        # Prepend system messages if present at root
        if path:
            root = path[0]
            meta = root.metadata or {}
            sys_msgs = None
            if system_messages_key is not None:
                sys_msgs = meta.get(system_messages_key)
            if isinstance(sys_msgs, list) and all(
                isinstance(m, dict) for m in sys_msgs
            ):
                cleaned = [
                    {"role": m.get("role", "system"), "content": m.get("content", "")}
                    for m in sys_msgs
                    if m.get("content")
                ]
                history = cleaned + history

        return history

    def get_leaf_nodes(self) -> List[DialogueNode]:
        """Get all leaf nodes (nodes without children) in the subtree."""
        if not self.children:
            return [self]

        leaves = []
        for child in self.children:
            leaves.extend(child.get_leaf_nodes())
        return leaves

    def get_terminal_nodes(self) -> List[DialogueNode]:
        """Get all terminal nodes (explicitly marked as terminal) in the subtree."""
        terminals = []

        if self.is_terminal:
            terminals.append(self)

        for child in self.children:
            terminals.extend(child.get_terminal_nodes())

        return terminals

    def get_nodes_at_depth(self, target_depth: int) -> List[DialogueNode]:
        """Get all nodes at a specific depth in the subtree."""
        if self.depth == target_depth:
            return [self]
        elif self.depth > target_depth:
            return []

        nodes = []
        for child in self.children:
            nodes.extend(child.get_nodes_at_depth(target_depth))
        return nodes

    def get_first_branch_histories(
        self, max_width: int = None
    ) -> List[List[Dict[str, str]]]:
        """Get conversation histories for all branches from the first branching point.

        This finds the first node with multiple children (branching point) and returns
        the conversation history for each branch up to the leaf nodes.

        Args:
            max_width: Maximum number of branches to return (for beam search)

        Returns:
            List of conversation histories, each representing one branch
        """
        # Find the first branching point
        first_branch_node = self._find_first_branch_node()

        if first_branch_node is None:
            # No branching found, return single conversation history
            return [self.get_conversation_history()]

        # Get all leaf nodes from the first branching point
        leaf_nodes = first_branch_node.get_leaf_nodes()

        # Sort by score if available, otherwise by creation order
        if all(node.score is not None for node in leaf_nodes):
            leaf_nodes.sort(key=lambda x: x.score, reverse=True)

        # Limit to max_width if specified
        if max_width is not None:
            leaf_nodes = leaf_nodes[:max_width]

        # Return conversation histories
        return [node.get_conversation_history() for node in leaf_nodes]

    def _find_first_branch_node(self) -> Optional[DialogueNode]:
        """Find the first node with multiple children (branching point)."""
        if len(self.children) > 1:
            return self
        elif len(self.children) == 1:
            return self.children[0]._find_first_branch_node()
        else:
            return None

    def mark_terminal(self, reason: str = "unknown") -> None:
        """Mark this node as terminal with a reason."""
        self.is_terminal = True
        self.terminal_reason = reason

    def get_path_to_root(self) -> List[DialogueNode]:
        """Get the path from this node to the root."""
        path = []
        node = self
        while node is not None:
            path.append(node)
            node = node.parent
        return path

    def count_descendants(self) -> int:
        """Count total number of descendant nodes."""
        count = len(self.children)
        for child in self.children:
            count += child.count_descendants()
        return count

    def count_paths(self) -> int:
        """Count total number of path from this node to all leaf nodes."""
        if not self.children:
            return 1
        count = 0
        for child in self.children:
            count += child.count_paths()
        return count

    def visualize_tree(self, prefix: str = "", is_last: bool = True):
        """Visualize the conversation tree structure."""
        connector = "└── " if is_last else "├── "
        print(prefix + connector + f"[o] {self.role}: {self.message[:30]}... (depth={self.depth})")

        new_prefix = prefix + ("    " if is_last else "│   ")
        for i, child in enumerate(self.children):
            is_last_child = (i == len(self.children) - 1)
            child.visualize_tree(new_prefix, is_last_child)

    def to_dict(self) -> Dict[str, Any]:
        """Convert node to dictionary representation."""
        return {
            "message": self.message,
            "role": self.role,
            "depth": self.depth,
            "score": self.score,
            "is_terminal": self.is_terminal,
            "terminal_reason": self.terminal_reason,
            "generation_id": self.generation_id,
            "model_name": self.model_name,
            "num_children": len(self.children),
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        """String representation of the node."""
        preview = self.message[:50] + "..." if len(self.message) > 50 else self.message
        return (
            f"DialogueNode(role={self.role}, depth={self.depth}, "
            f"children={len(self.children)}, terminal={self.is_terminal}, "
            f"message='{preview}')"
        )
