"""
VLLM Client Example for Policy Agent Training

This example demonstrates how to use the VLLM client for:
1. Connecting to a VLLM server
2. Generating text completions
3. Hot updating model parameters for online RL training

Prerequisites:
1. Start VLLM server: vllm serve --model Qwen/Qwen3-1.7B-Instruct --port 8887
2. Install dependencies: pip install requests vllm
3. Run this script: python examples/vllm_client_example.py
"""

import logging
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import traceback
# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.vllm_client import VLLMClient

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class VLLMExample:
    """Example class demonstrating VLLM client usage"""
    
    def __init__(self, 
                 base_url: str = "http://localhost:8887",
                 model_path: str = "data6/models/Qwen3-1.7B-nothink",
                 device: str = "cuda"):
        """Initialize the VLLM example
        
        Args:
            base_url: VLLM server URL
            model_path: Path to the HuggingFace model
            device: Device for model operations
        """
        self.base_url = base_url
        self.model_path = model_path
        self.device = device
        self.vllm_client = None
        self.tokenizer = None
        self.hf_model = None
        
    def setup_client(self) -> bool:
        """Setup VLLM client and verify connection
        
        Returns:
            bool: True if setup successful, False otherwise
        """
        try:
            logger.info(f"Connecting to VLLM server at {self.base_url}")
            self.vllm_client = VLLMClient(
                base_url=self.base_url,
                connection_timeout=10.0
            )
            
            # Initialize communicator for parameter updates
            logger.info("Initializing communicator...")
            
            # get model device
            # model_device = next(self.hf_model.parameters()).device  # e.g., cuda:7
            # self.vllm_client.init_communicator(device=model_device)
            self.vllm_client.init_communicator(device=self.device)
            
            logger.info("VLLM client setup successful!")
            return True
            
        except Exception as e:
            traceback.print_exc()
            logger.error(f"Failed to setup VLLM client: {e}")
            return False
    
    def load_model_and_tokenizer(self) -> bool:
        """Load HuggingFace model and tokenizer
        
        Returns:
            bool: True if loading successful, False otherwise
        """
        try:
            if not os.path.exists(self.model_path):
                logger.error(f"Model path does not exist: {self.model_path}")
                return False
                
            logger.info(f"Loading model from {self.model_path}")
            self.hf_model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            
            logger.info("Model and tokenizer loaded successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def update_model_parameters(self) -> bool:
        """Update VLLM server parameters with HuggingFace model
        
        Returns:
            bool: True if update successful, False otherwise
        """
        try:
            if self.hf_model is None or self.vllm_client is None:
                logger.error("Model or client not initialized")
                return False
                
            logger.info("Updating VLLM server parameters...")
            self.vllm_client.update_model_params(self.hf_model)
            logger.info("Model parameters updated successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Failed to update model parameters: {e}")
            return False
    
    def test_text_generation(self) -> List[str]:
        """Test basic text generation
        
        Returns:
            List of generated texts
        """
        try:
            prompts = [
                "Tell me a joke about programming",
                "What is artificial intelligence?", 
                "Explain machine learning in simple terms"
            ]
            
            logger.info("Testing text generation...")
            # Use the correct generate method that returns token IDs
            completion_ids = self.vllm_client.generate(
                prompts=prompts,
                max_tokens=256,
                temperature=0.8,
                top_p=0.9,
                n=1  # Generate 1 completion per prompt
            )
            
            # Convert token IDs to text
            texts = []
            for prompt_idx, completion_id in enumerate(completion_ids):
                text = self.tokenizer.decode(completion_id, skip_special_tokens=True)
                texts.append(text)
            
            logger.info("Text generation completed!")
            return texts
            
        except Exception as e:
            logger.error(f"Text generation failed: {e}")
            return []
    
    def test_conversation_generation(self) -> List[str]:
        """Test conversation response generation
        
        Returns:
            List of generated responses
        """
        try:
            # Convert conversation to a single prompt
            system_prompt = "You are a helpful AI assistant specializing in machine learning."
            conversation = [
                {"role": "user", "content": "Hello, how are you today?"},
                {"role": "assistant", "content": "I'm doing well, thank you! How can I help you?"},
                {"role": "user", "content": "Can you help me understand reinforcement learning?"}
            ]
            
            # Format conversation as a single prompt
            formatted_prompt = f"System: {system_prompt}\n"
            for msg in conversation:
                role = msg["role"].title()
                content = msg["content"]
                formatted_prompt += f"{role}: {content}\n"
            formatted_prompt += "Assistant:"
            
            logger.info("Testing conversation generation...")
            # Use the correct generate method
            completion_ids = self.vllm_client.generate(
                prompts=[formatted_prompt],
                max_tokens=512,
                temperature=0.7,
                n=3  # Generate 3 candidate responses
            )
            
            # Convert token IDs to text
            responses = []
            for prompt_idx, completion_id in enumerate(completion_ids):
                text = self.tokenizer.decode(completion_id, skip_special_tokens=True)
                responses.append(text)
            

            logger.info("Conversation generation completed!")
            return responses
            
        except Exception as e:
            logger.error(f"Conversation generation failed: {e}")
            return []
    
    def run_example(self):
        """Run the complete VLLM example"""
        logger.info("Starting VLLM client example...")
        try:
            # Step 1: Setup client
            if not self.setup_client():
                logger.error("Failed to setup VLLM client. Exiting.")
                return False
            
            # Step 2: Load model and tokenizer
            if not self.load_model_and_tokenizer():
                logger.error("Failed to load model. Exiting.")
                return False
            
            # Step 3: Update model parameters
            if not self.update_model_parameters():
                logger.error("Failed to update model parameters. Exiting.")
                return False
            
            # Step 4: Test text generation
            logger.info("\n" + "="*50)
            logger.info("TESTING TEXT GENERATION")
            logger.info("="*50)
            texts = self.test_text_generation()
            if texts:
                for i, text in enumerate(texts, 1):
                    logger.info(f"Generated Text {i}:")
                    logger.info(f"{text}\n")
            
            # Step 5: Test conversation generation
            logger.info("\n" + "="*50)
            logger.info("TESTING CONVERSATION GENERATION")
            logger.info("="*50)
            responses = self.test_conversation_generation()
            if responses:
                for i, response in enumerate(responses, 1):
                    logger.info(f"Conversation Response {i}:")
                    logger.info(f"{response}\n")
            
            logger.info("VLLM client example completed successfully!")
            return True
        except Exception as e:
            traceback.print_exc()
            logger.error(f"Failed to run example: {e}")
            return False
        finally:
            self.vllm_client.close_communicator()

def main():
    """Main function to run the example"""
    # Configuration
    config = {
        "base_url": "http://localhost:8887",
        "model_path": "/data6/models/Qwen3-1.7B-nothink",  # Update this path as needed
        "device": 0
    }
    
    # Check if CUDA is available
    if torch.cuda.is_available():
        logger.info(f"CUDA available. Using device: {torch.cuda.get_device_name()}")
    else:
        logger.warning("CUDA not available. Using CPU.")
    
    # Create and run example
    example = VLLMExample(**config)
    success = example.run_example()
    
    if success:
        logger.info("Example completed successfully!")
    else:
        logger.error("Example failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
