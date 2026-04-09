import os
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from typing import Dict, List, Optional, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from rollouts.dialogue_node import DialogueNode

from reward.prompts import llm_judge_prompt_cn, llm_judge_prompt_en


BERT_LABEL2SCORE = {'A': 10, 'B': 8, 'C': 6, 'X': 4, 'F': 2}
BERT_DEFAULT_SCORE = 5


class SaleRewardConfig:
    def __init__(
        self,
        bert_path: Optional[str] = None,
        bert_max_length: int = 512,
        bert_last_token_num: int = 512,
        llm_model_name: str = "gpt-4",
        llm_api_key: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        llm_max_tokens: int = 512,
        llm_timeout: float = 30.0,
        llm_weight: float = 0.5,
        bert_weight: float = 0.5,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.bert_path = bert_path
        self.bert_max_length = bert_max_length
        self.bert_last_token_num = bert_last_token_num
        self.llm_model_name = llm_model_name
        self.llm_api_key = llm_api_key or os.getenv("OPENAI_API_KEY")
        self.llm_base_url = llm_base_url
        self.llm_max_tokens = llm_max_tokens
        self.llm_timeout = llm_timeout
        self.llm_weight = llm_weight
        self.bert_weight = bert_weight
        self.device = device


class BERTBuyerIntentModel:
    def __init__(
        self,
        model_path: str,
        device: Optional[Union[str, torch.device]] = None,
        max_length: int = 512,
        last_token_num: int = 512,
    ):
        self.model_path = model_path
        self.max_length = max_length
        self.last_token_num = last_token_num

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

    def predict_intent(self, text: str) -> float:
        inputs = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            pred_label = torch.argmax(logits, dim=-1).item()

            id2label = self.model.config.id2label
            label_str = id2label[pred_label]

            score = BERT_LABEL2SCORE.get(label_str, BERT_DEFAULT_SCORE)

        return float(score)

    def predict_intent_from_dialogue(self, messages: List[Dict[str, str]]) -> float:
        flat_text = self._flatten_dialogue(messages)
        return self.predict_intent(flat_text)

    def _flatten_dialogue(self, messages: List[Dict[str, str]], max_turns: Optional[int] = None) -> str:
        if max_turns is not None and len(messages) > max_turns * 2:
            messages = messages[-max_turns * 2:]

        flatten_msgs = ""
        for msg in messages:
            label = "[ASSISTANT]" if msg.get("role") == "assistant" else "[USER]"
            flatten_msgs += label + msg.get("content", "") + "\n"

        return flatten_msgs.strip()


class LLMJudgeCaller:
    def __init__(
        self,
        model_name: str = "gpt-4",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: int = 512,
        timeout: float = 30.0,
        max_retries: int = 3,
    ):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package is required for LLM judge. Install with: pip install openai")

        self.model_name = model_name
        self.max_tokens = max_tokens
        self.max_retries = max_retries

        client_kwargs = {"timeout": timeout}
        if api_key:
            client_kwargs["api_key"] = api_key
        if base_url:
            client_kwargs["base_url"] = base_url

        self.client = OpenAI(**client_kwargs)

    def __call__(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=0.0,
            # Disable thinking animation
            extra_body={"chat_template_kwargs": {"enable_thinking": False}}
        )
        return response.choices[0].message.content.strip()


class SaleRewardCalculator:
    def __init__(self, config: SaleRewardConfig):
        self.config = config
        self.bert_model: Optional[BERTBuyerIntentModel] = None
        self.llm_caller: Optional[LLMJudgeCaller] = None

        if config.bert_path:
            self.bert_model = BERTBuyerIntentModel(
                model_path=config.bert_path,
                device=config.device,
                max_length=config.bert_max_length,
                last_token_num=config.bert_last_token_num,
            )

        if config.llm_api_key:
            self.init_llm_caller()

    def init_llm_caller(self) -> None:
        if self.config.llm_api_key is None:
            raise ValueError("OpenAI API key is required for LLM judge. Set OPENAI_API_KEY environment variable or pass llm_api_key to config.")
        self.llm_caller = LLMJudgeCaller(
            model_name=self.config.llm_model_name,
            api_key=self.config.llm_api_key,
            base_url=self.config.llm_base_url,
            max_tokens=self.config.llm_max_tokens,
            timeout=self.config.llm_timeout,
        )

    def __call__(self, node: "DialogueNode", conversation_history: List[Dict[str, str]]) -> float:
        """Interface compatible with trainer reward_function.

        Args:
            node: DialogueNode from rollouts
            conversation_history: List of {role, content} dicts

        Returns:
            float: Combined reward score
        """
        assistant_goal = self._extract_assistant_goal(node, conversation_history)
        
        # Determine language
        sample_text = " ".join(msg.get("content", "") for msg in conversation_history[-2:])
        language = self._detect_language(sample_text)

        # 1. BERT Score
        bert_score = 5.0
        if self.bert_model:
            try:
                bert_score = self.bert_model.predict_intent_from_dialogue(conversation_history)
            except Exception as e:
                print(f"BERT prediction failed: {e}")

        # 2. LLM Score
        llm_score = 5.0
        if self.llm_caller:
            prompt = self._build_llm_judge_prompt(conversation_history, assistant_goal, language)
            
            for attempt in range(self.llm_caller.max_retries):
                try:
                    llm_response = self.llm_caller(prompt)
                    parsed_score = self._parse_llm_score(llm_response)
                    if parsed_score is not None:
                        llm_score = float(parsed_score)
                        break
                except Exception as e:
                    print(f"LLM judge call failed on attempt {attempt+1}: {e}")

        # 3. Combine Score
        total_reward = (
            self.config.llm_weight * llm_score +
            self.config.bert_weight * bert_score
        )

        return total_reward

    def _extract_assistant_goal(self, node: "DialogueNode", conversation_history: List[Dict[str, str]]) -> str:
        """Extract assistant goal from node metadata or conversation history.

        Falls back to system_messages_user in conversation history if not available.
        """
        if hasattr(node, 'goal') and node.goal:
            return node.goal

        sys_msgs = node.metadata.get("system_messages_user", []) if node.metadata else []
        if isinstance(sys_msgs, list) and sys_msgs:
            for msg in sys_msgs:
                if isinstance(msg, dict) and msg.get("content"):
                    return msg["content"]

        for msg in conversation_history:
            if msg.get("role") == "system" and msg.get("content"):
                return msg["content"]

        return ""

    def _flatten_dialogue(self, messages: List[Dict[str, str]], max_turns: Optional[int] = None) -> str:
        if max_turns is not None and len(messages) > max_turns * 2:
            messages = messages[-max_turns * 2:]

        flatten_msgs = ""
        for msg in messages:
            label = "[ASSISTANT]" if msg.get("role") == "assistant" else "[USER]"
            flatten_msgs += label + msg.get("content", "") + "\n"

        return flatten_msgs.strip()

    def _detect_language(self, text: str) -> str:
        chinese_chars = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
        english_chars = sum(1 for char in text if char.isascii())
        return "cn" if chinese_chars > english_chars else "en"

    def _build_llm_judge_prompt(
        self,
        conversation_history: List[Dict[str, str]],
        assistant_goal: str,
        language: str
    ) -> str:
        history = self._flatten_dialogue(conversation_history)
        prompt_template = llm_judge_prompt_cn if language == "cn" else llm_judge_prompt_en
        return prompt_template.format(assistant_goal=assistant_goal, history=history)

    def _parse_llm_score(self, response: str) -> Optional[int]:
        response_clean = response.strip()
        for char in response_clean:
            if char.isdigit():
                score = int(char)
                if 0 <= score <= 10:
                    return score
        return None


def default_reward_fn(node: "DialogueNode", conversation_history: List[Dict[str, str]]) -> float:
    """Default instance factory for train_grpo.py --reward_udf parameter.
    
    Reads configurations from Environment Variables:
    - BERT_MODEL_PATH: Path to the BERT model
    - OPENAI_API_KEY: OpenAI API key
    - OPENAI_BASE_URL: Optional OpenAI base URL
    - LLM_MODEL_NAME: LLM model name (default: gpt-4)
    - LLM_WEIGHT: float (default 0.5)
    - BERT_WEIGHT: float (default 0.5)
    """
    if not hasattr(default_reward_fn, "instance"):
        config = SaleRewardConfig(
            bert_path=os.getenv("BERT_MODEL_PATH"),
            llm_model_name=os.getenv("LLM_MODEL_NAME", "gpt-4"),
            llm_api_key=os.getenv("OPENAI_API_KEY"),
            llm_base_url=os.getenv("OPENAI_BASE_URL"),
            llm_weight=float(os.getenv("LLM_WEIGHT", "0.5")),
            bert_weight=float(os.getenv("BERT_WEIGHT", "0.5")),
        )
        # Store as attribute to reuse the same instance across calls
        default_reward_fn.instance = SaleRewardCalculator(config)
        
    return default_reward_fn.instance(node, conversation_history)

