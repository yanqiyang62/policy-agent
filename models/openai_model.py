"""OpenAI API model implementation - call OpenAI service via API"""

import asyncio
import time
from typing import Any, Dict, List, Optional, Tuple

import openai
import torch
from openai import AsyncOpenAI, OpenAI

from .base import ModelType, ReadOnlyModel


class OpenAIModel(ReadOnlyModel):
    """OpenAI API model class - call OpenAI service via API"""

    def __init__(
        self,
        name: str,
        model_name: str = "gpt-3.5-turbo",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: int = 512,
        timeout: float = 30.0,
        max_retries: int = 3,
        async_mode: bool = False,
        channel: str = "doubao",
        doubao_version: str = "1.6-thinking",

        **kwargs: Any,
    ):
        """Initialize OpenAI model

        Args:
            name: Model name
            model_name: OpenAI model name (e.g. gpt-3.5-turbo, gpt-4)
            api_key: OpenAI API key
            base_url: APIbase URL (用于custom services)
            max_tokens: 最大生成token数
            timeout: 请求超时时间
            max_retries: 最大重试次数
            async_mode: 是否启用异步模式
            **kwargs: Other parameters
        """
        super().__init__(name, ModelType.OPENAI_API, **kwargs)

        self.model_name = model_name
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.async_mode = async_mode
        self.channel = channel
        self.doubao_version = doubao_version

        # Initialize client
        client_kwargs = {"timeout": timeout}
        if api_key:
            client_kwargs["api_key"] = api_key
        if base_url:
            client_kwargs["base_url"] = base_url

        self.client = OpenAI(**client_kwargs)
        if async_mode:
            self.async_client = AsyncOpenAI(**client_kwargs)
        else:
            self.async_client = None

        # Set default generation config
        self.generation_config.update(
            {
                "temperature": 0.6,
                "top_p": 0.99,
                "max_tokens": max_tokens,
                "stream": False,
            }
        )

        # Request statistics
        self.request_count = 0
        self.total_tokens_used = 0
        self.last_request_time = None

    def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any,
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Generate response

        Args:
            conversation_history: Conversation history
            max_length: Maximum length (对应max_tokens)
            temperature: 采样温度
            top_p: Top-p参数
            **kwargs: Other parameters

        Returns:
            List of (生成的文本, None) tuples - OpenAI API不返回logprobs
        """
        enable_thinking = False
        if self.channel == "doubao":
            enable_thinking = kwargs.get("enable_thinking", False)
            kwargs.pop("enable_thinking", None)
            if enable_thinking:
                kwargs["reasoning_effort"] = "high"
            else:
                kwargs["reasoning_effort"] = "minimal"



        # sampling mode, generate num_responses responses
        num_responses = kwargs.get("num_responses", 1)
        kwargs["n"] = num_responses
        kwargs.pop("num_responses", None)

        # logprobs
        logprobs = kwargs.get("return_logprobs", False)
        kwargs["logprobs"] = logprobs
        kwargs.pop("return_logprobs", None)

        # Check if doubao and n exceeds threshold (4)
        doubao_max_n = 4
        n_value = kwargs.get("n", 1)
        if self.channel == "doubao" and n_value > doubao_max_n:
            # Split into multiple concurrent requests
            return self._generate_with_split_requests(
                conversation_history,
                max_length,
                temperature,
                top_p,
                n_value,
                doubao_max_n,
                **kwargs,
            )

        if self.async_mode:
            # Async mode needs to run in event loop
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # If already in event loop, create new task
                    asyncio.create_task(
                        self._async_generate_response(
                            conversation_history,
                            max_length,
                            temperature,
                            top_p,
                            **kwargs,
                        )
                    )
                    # Note: cannot directly await here, needs external processing
                    return [("Async generation started", None)]
                else:
                    return loop.run_until_complete(
                        self._async_generate_response(
                            conversation_history,
                            max_length,
                            temperature,
                            top_p,
                            **kwargs,
                        )
                    )
            except RuntimeError:
                # If no event loop, use sync mode
                return self._sync_generate_response(
                    conversation_history, max_length, temperature, top_p, **kwargs
                )
        else:
            return self._sync_generate_response(
                conversation_history, max_length, temperature, top_p, **kwargs
            )

    def _generate_with_split_requests(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int,
        temperature: float,
        top_p: float,
        total_n: int,
        max_n_per_request: int,
        **kwargs: Any,
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Split large n requests into multiple concurrent requests for doubao
        
        Args:
            conversation_history: Conversation history
            max_length: Maximum length
            temperature: Temperature
            top_p: Top-p parameter
            total_n: Total number of responses needed
            max_n_per_request: Maximum n per request (4 for doubao)
            **kwargs: Other parameters
            
        Returns:
            Combined list of all responses
        """
        # Calculate number of requests needed
        num_full_requests = total_n // max_n_per_request
        remainder = total_n % max_n_per_request
        
        # Create list of n values for each request
        request_n_values = [max_n_per_request] * num_full_requests
        if remainder > 0:
            request_n_values.append(remainder)
        
        # Prepare kwargs for each request (remove n, will be set per request)
        base_kwargs = kwargs.copy()
        base_kwargs.pop("n", None)
        
        if self.async_mode:
            # Use async mode - run concurrent async requests
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # If already in event loop, create tasks
                    tasks = []
                    for n_val in request_n_values:
                        request_kwargs = base_kwargs.copy()
                        request_kwargs["n"] = n_val
                        tasks.append(
                            self._async_generate_response(
                                conversation_history,
                                max_length,
                                temperature,
                                top_p,
                                **request_kwargs,
                            )
                        )
                    # Note: cannot directly await here, needs external processing
                    # Return placeholder, actual results need to be handled externally
                    return [("Async split generation started", None)]
                else:
                    # Run all requests concurrently
                    async def run_all_requests():
                        tasks = []
                        for n_val in request_n_values:
                            request_kwargs = base_kwargs.copy()
                            request_kwargs["n"] = n_val
                            tasks.append(
                                self._async_generate_response(
                                    conversation_history,
                                    max_length,
                                    temperature,
                                    top_p,
                                    **request_kwargs,
                                )
                            )
                        results = await asyncio.gather(*tasks)
                        # Flatten all results
                        all_responses = []
                        for result in results:
                            all_responses.extend(result)
                        return all_responses
                    
                    return loop.run_until_complete(run_all_requests())
            except RuntimeError:
                # No event loop, use sync mode with asyncio.run
                async def run_all_requests():
                    if not self.async_client:
                        # Fallback to sync if async client not available
                        return self._run_split_requests_sync(
                            conversation_history,
                            max_length,
                            temperature,
                            top_p,
                            request_n_values,
                            base_kwargs,
                        )
                    tasks = []
                    for n_val in request_n_values:
                        request_kwargs = base_kwargs.copy()
                        request_kwargs["n"] = n_val
                        tasks.append(
                            self._async_generate_response(
                                conversation_history,
                                max_length,
                                temperature,
                                top_p,
                                **request_kwargs,
                            )
                        )
                    results = await asyncio.gather(*tasks)
                    # Flatten all results
                    all_responses = []
                    for result in results:
                        all_responses.extend(result)
                    return all_responses
                
                return asyncio.run(run_all_requests())
        else:
            # Sync mode - use asyncio.run to execute async requests concurrently
            return self._run_split_requests_sync(
                conversation_history,
                max_length,
                temperature,
                top_p,
                request_n_values,
                base_kwargs,
            )
    
    def _run_split_requests_sync(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int,
        temperature: float,
        top_p: float,
        request_n_values: List[int],
        base_kwargs: Dict[str, Any],
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Run split requests in sync mode using asyncio.run"""
        async def run_all_requests():
            # Try to use async client if available, otherwise create temporary one
            async_client = self.async_client
            if not async_client:
                # Create temporary async client for concurrent requests
                client_kwargs = {"timeout": self.timeout}
                if hasattr(self.client, "api_key") and self.client.api_key:
                    client_kwargs["api_key"] = self.client.api_key
                if hasattr(self.client, "base_url") and self.client.base_url:
                    client_kwargs["base_url"] = self.client.base_url
                try:
                    async_client = AsyncOpenAI(**client_kwargs)
                except Exception:
                    # Fallback: run sync requests sequentially
                    all_responses = []
                    for n_val in request_n_values:
                        request_kwargs = base_kwargs.copy()
                        request_kwargs["n"] = n_val
                        result = self._sync_generate_response(
                            conversation_history,
                            max_length,
                            temperature,
                            top_p,
                            **request_kwargs,
                        )
                        all_responses.extend(result)
                    return all_responses
            
            # Use async client for concurrent requests
            tasks = []
            for n_val in request_n_values:
                request_kwargs = base_kwargs.copy()
                request_kwargs["n"] = n_val
                # Create a temporary async model instance for this request
                tasks.append(
                    self._async_generate_response_with_client(
                        async_client,
                        conversation_history,
                        max_length,
                        temperature,
                        top_p,
                        **request_kwargs,
                    )
                )
            results = await asyncio.gather(*tasks)
            # Flatten all results
            all_responses = []
            for result in results:
                all_responses.extend(result)
            return all_responses
        
        try:
            return asyncio.run(run_all_requests())
        except RuntimeError:
            # If asyncio.run fails, fallback to sequential sync requests
            all_responses = []
            for n_val in request_n_values:
                request_kwargs = base_kwargs.copy()
                request_kwargs["n"] = n_val
                result = self._sync_generate_response(
                    conversation_history,
                    max_length,
                    temperature,
                    top_p,
                    **request_kwargs,
                )
                all_responses.extend(result)
            return all_responses
    
    async def _async_generate_response_with_client(
        self,
        async_client: AsyncOpenAI,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any,
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Generate response asynchronously with a specific async client"""
        # Prepare request args
        request_params = {
            "model": self.model_name,
            "messages": self._format_messages(conversation_history),
            "max_tokens": min(self.max_tokens, max_length),
            "temperature": temperature,
            "top_p": top_p,
            **kwargs,
        }

        # Retry logic
        for attempt in range(self.max_retries):
            try:
                start_time = time.time()

                response = await async_client.chat.completions.create(
                    **request_params
                )

                # Update statistics
                self.request_count += 1
                self.last_request_time = time.time() - start_time

                if hasattr(response, "usage") and response.usage:
                    self.total_tokens_used += response.usage.total_tokens

                # Extract generated text - support multiple responses
                if response.choices:
                    responses = []
                    for choice in response.choices:
                        if choice.message and choice.message.content:
                            responses.append((choice.message.content.strip(), None))
                    
                    if responses:
                        return responses
                    else:
                        return [("No responses generated", None)]
                else:
                    return [("No response generated", None)]

            except openai.RateLimitError as e:
                if attempt < self.max_retries - 1:
                    wait_time = 2**attempt
                    print(f"Rate limit exceeded, waiting {wait_time}s before retry...")
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    return [(f"Rate limit exceeded: {str(e)}", None)]

            except openai.APITimeoutError as e:
                if attempt < self.max_retries - 1:
                    print(f"Request timeout, retrying... (attempt {attempt + 1})")
                    continue
                else:
                    return [(f"Request timeout: {str(e)}", None)]

            except openai.APIError as e:
                if attempt < self.max_retries - 1:
                    print(f"API error, retrying... (attempt {attempt + 1}): {str(e)}")
                    await asyncio.sleep(1)
                    continue
                else:
                    return [(f"API error: {str(e)}", None)]

            except Exception as e:
                return [(f"Unexpected error: {str(e)}", None)]

        return [("Failed to generate response after all retries", None)]

    def _sync_generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any,
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Generate response synchronously"""

        # Prepare request args
        request_params = {
            "model": self.model_name,
            "messages": self._format_messages(conversation_history),
            "max_tokens": min(self.max_tokens, max_length),
            "temperature": temperature,
            "top_p": top_p,
            **kwargs,
        }

        # Retry logic
        for attempt in range(self.max_retries):
            try:
                start_time = time.time()

                response = self.client.chat.completions.create(**request_params)

                # Update statistics
                self.request_count += 1
                self.last_request_time = time.time() - start_time

                if hasattr(response, "usage") and response.usage:
                    self.total_tokens_used += response.usage.total_tokens

                # Extract generated text - support multiple responses
                if response.choices:
                    responses = []
                    for choice in response.choices:
                        if choice.message and choice.message.content:
                            responses.append((choice.message.content.strip(), None))
                    
                    if responses:
                        return responses
                    else:
                        return [("No responses generated", None)]
                else:
                    return [("No response generated", None)]

            except openai.RateLimitError as e:
                if attempt < self.max_retries - 1:
                    wait_time = 2**attempt  # Exponential backoff
                    print(f"Rate limit exceeded, waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                    continue
                else:
                    return [(f"Rate limit exceeded: {str(e)}", None)]

            except openai.APITimeoutError as e:
                if attempt < self.max_retries - 1:
                    print(f"Request timeout, retrying... (attempt {attempt + 1})")
                    continue
                else:
                    return [(f"Request timeout: {str(e)}", None)]

            except openai.APIError as e:
                if attempt < self.max_retries - 1:
                    print(f"API error, retrying... (attempt {attempt + 1}): {str(e)}")
                    time.sleep(1)
                    continue
                else:
                    return [(f"API error: {str(e)}", None)]

            except Exception as e:
                return [(f"Unexpected error: {str(e)}", None)]

        return [("Failed to generate response after all retries", None)]

    async def _async_generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any,
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Generate response asynchronously"""

        if not self.async_client:
            return [("Async client not initialized", None)]

        # Prepare request args
        request_params = {
            "model": self.model_name,
            "messages": self._format_messages(conversation_history),
            "max_tokens": min(self.max_tokens, max_length),
            "temperature": temperature,
            "top_p": top_p,
            **kwargs,
        }

        # Retry logic
        for attempt in range(self.max_retries):
            try:
                start_time = time.time()

                response = await self.async_client.chat.completions.create(
                    **request_params
                )

                # Update statistics
                self.request_count += 1
                self.last_request_time = time.time() - start_time

                if hasattr(response, "usage") and response.usage:
                    self.total_tokens_used += response.usage.total_tokens

                # Extract generated text - support multiple responses
                if response.choices:
                    responses = []
                    for choice in response.choices:
                        if choice.message and choice.message.content:
                            responses.append((choice.message.content.strip(), None))
                    
                    if responses:
                        return responses
                    else:
                        return [("No responses generated", None)]
                else:
                    return [("No response generated", None)]

            except openai.RateLimitError as e:
                if attempt < self.max_retries - 1:
                    wait_time = 2**attempt
                    print(f"Rate limit exceeded, waiting {wait_time}s before retry...")
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    return [(f"Rate limit exceeded: {str(e)}", None)]

            except openai.APITimeoutError as e:
                if attempt < self.max_retries - 1:
                    print(f"Request timeout, retrying... (attempt {attempt + 1})")
                    continue
                else:
                    return [(f"Request timeout: {str(e)}", None)]

            except openai.APIError as e:
                if attempt < self.max_retries - 1:
                    print(f"API error, retrying... (attempt {attempt + 1}): {str(e)}")
                    await asyncio.sleep(1)
                    continue
                else:
                    return [(f"API error: {str(e)}", None)]

            except Exception as e:
                return [(f"Unexpected error: {str(e)}", None)]

        return [("Failed to generate response after all retries", None)]

    async def async_generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any,
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Public interface for asynchronous response generation"""
        if not self.async_client:
            raise RuntimeError("Async mode not enabled")

        return await self._async_generate_response(
            conversation_history, max_length, temperature, top_p, **kwargs
        )

    def _format_messages(
        self, conversation_history: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        """格式化Conversation history为OpenAI API格式

        Args:
            conversation_history: Conversation history

        Returns:
            OpenAI API格式的消息列表
        """
        messages = []

        # Optionally add system message
        system_prompt = self.get_metadata("system_prompt")
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

            # Add conversation history
        for turn in conversation_history:
            role = turn["role"]
            content = turn["content"]

            # Ensure role names are correct
            if role in ["user", "assistant", "system"]:
                messages.append({"role": role, "content": content})
            else:
                # Process other role names
                if role.lower() in ["human", "user"]:
                    messages.append({"role": "user", "content": content})
                elif role.lower() in ["assistant", "ai", "bot"]:
                    messages.append({"role": "assistant", "content": content})
                else:
                    # Default process as user message
                    messages.append({"role": "user", "content": content})

        return messages

    def set_system_prompt(self, system_prompt: str) -> None:
        """Set system prompt

        Args:
            system_prompt: 系统提示内容
        """
        self.set_metadata("system_prompt", system_prompt)

    def get_usage_stats(self) -> Dict[str, Any]:
        """Get usage statistics

        Returns:
            使用统计字典
        """
        return {
            "request_count": self.request_count,
            "total_tokens_used": self.total_tokens_used,
            "last_request_time": self.last_request_time,
            "model_name": self.model_name,
        }

    def estimate_cost(self, pricing_per_1k_tokens: float = 0.002) -> float:
        """估算使用成本

        Args:
            pricing_per_1k_tokens: 每1000个token的价格

        Returns:
            估算的总成本
        """
        return (self.total_tokens_used / 1000.0) * pricing_per_1k_tokens

    def reset_stats(self) -> None:
        """Reset statistics"""
        self.request_count = 0
        self.total_tokens_used = 0
        self.last_request_time = None

    def test_connection(self) -> Tuple[bool, str]:
        """Test API connection

        Returns:
            (连接成功, 错误信息或成功信息)
        """
        try:
            test_messages = [{"role": "user", "content": "Hi"}]
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=test_messages,
                max_tokens=5,
                temperature=0.1,
            )

            if response.choices and response.choices[0].message:
                return True, "Connection successful"
            else:
                return False, "No response from API"

        except Exception as e:
            return False, f"Connection failed: {str(e)}"

    def get_available_models(self) -> List[str]:
        """Get available model list

        Returns:
            可用Model name列表
        """
        try:
            models = self.client.models.list()
            return [model.id for model in models.data if "gpt" in model.id.lower()]
        except Exception as e:
            print(f"Failed to fetch models: {e}")
            return []

    def clone_with_different_model(self, new_model_name: str) -> "OpenAIModel":
        """Create clone instance with different model

        Args:
            new_model_name: 新的Model name

        Returns:
            新的OpenAI模型实例
        """
        return OpenAIModel(
            name=f"{self.name}_{new_model_name}",
            model_name=new_model_name,
            api_key=self.client.api_key,
            base_url=getattr(self.client, "base_url", None),
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            max_retries=self.max_retries,
            async_mode=self.async_mode,
        )
