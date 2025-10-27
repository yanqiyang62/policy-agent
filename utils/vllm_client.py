"""trl VLLM client utility for online RL training with hot parameter updates"""

import atexit
import base64
import logging
import socket
import time
from io import BytesIO
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlparse

import torch
import torch.nn as nn

try:
    import requests
    from requests import ConnectionError
    IS_REQUESTS_AVAILABLE = True
except ImportError:
    IS_REQUESTS_AVAILABLE = False

try:
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.utils import StatelessProcessGroup
    IS_VLLM_AVAILABLE = True
except ImportError:
    IS_VLLM_AVAILABLE = False

logger = logging.getLogger(__name__)


class VLLMClient:
    """
    VLLM client for online RL training with hot parameter updates.
    
    This client provides methods to:
    1. Generate completions using VLLM server
    2. Hot update model parameters for online RL training
    3. Manage communication with VLLM server
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        host: str = "0.0.0.0",
        server_port: int = 8000,
        group_port: int = 51216,
        connection_timeout: float = 240.0,
    ):
        """Initialize VLLM client

        Args:
            base_url: Base URL for the vLLM server (e.g., "http://localhost:8000")
            host: IP address of the vLLM server
            server_port: Port number of the vLLM server
            group_port: Port number for the weight update group
            connection_timeout: Timeout duration to wait for server
        """
        if not IS_REQUESTS_AVAILABLE:
            raise ImportError("requests is not installed. Please install it with `pip install requests`.")
        if not IS_VLLM_AVAILABLE:
            raise ImportError("vLLM is not installed. Please install it with `pip install vllm`.")

        self.session = requests.Session()
        self.group_port = group_port
        self.pynccl_comm = None
        self.rank = None
        self.communicator_initialized = False

        # Setup VLLM server connection
        if base_url is not None:
            # Parse the base_url to extract host and port
            parsed_url = urlparse(base_url)
            # For localhost, use 127.0.0.1 directly to avoid Docker IP resolution issues
            if parsed_url.hostname in ["localhost", "127.0.0.1"]:
                self.host = "127.0.0.1"
            else:
                self.host = socket.gethostbyname(parsed_url.hostname)
            scheme = parsed_url.scheme or "http"
            self.base_url = f"{scheme}://{parsed_url.netloc}{parsed_url.path}"
        else:
            self.host = host
            self.server_port = server_port
            self.base_url = f"http://{self.host}:{self.server_port}"

        # Check server availability
        self.check_server(connection_timeout)


        # Detect vLLM version and whether it supports 'enable_thinking'
        self.vllm_version_str = "unknown"
        self.vllm_supports_thinking = False
        try:
            import vllm as _vllm_mod  # type: ignore
            _version_str = getattr(_vllm_mod, "__version__", None)
            if _version_str is None:
                try:
                    from importlib.metadata import version as _pkg_version  # type: ignore
                    _version_str = _pkg_version("vllm")
                except Exception:
                    _version_str = None
            self.vllm_version_str = _version_str or "unknown"
            if _version_str is not None:
                try:
                    from packaging.version import Version as _Version  # type: ignore
                    self.vllm_supports_thinking = _Version(_version_str) >= _Version("0.9.0")
                except Exception:
                    # Fallback naive comparison if packaging is unavailable
                    def _to_tuple(v):
                        parts = []
                        for p in str(v).split("."):
                            num = ""
                            for ch in p:
                                if ch.isdigit():
                                    num += ch
                                else:
                                    break
                            parts.append(int(num) if num != "" else 0)
                        while len(parts) < 3:
                            parts.append(0)
                        return tuple(parts[:3])
                    self.vllm_supports_thinking = _to_tuple(_version_str) >= (0, 9, 0)
        except Exception:
            # If version detection fails, conservatively disable the flag
            self.vllm_supports_thinking = False



    def check_server(self, total_timeout: float = 0.0, retry_interval: float = 2.0):
        """Check server availability with retries on failure"""
        url = f"{self.base_url}/health/"
        start_time = time.time()

        while True:
            try:
                response = requests.get(url)
            except requests.exceptions.RequestException as exc:
                elapsed_time = time.time() - start_time
                if elapsed_time >= total_timeout:
                    raise ConnectionError(
                        f"The vLLM server can't be reached at {self.base_url} after {total_timeout} seconds. "
                        "Make sure the server is running by running `trl vllm-serve`."
                    ) from exc
            else:
                if response.status_code == 200:
                    # if "X-Forwarded-For" in response.headers:
                    #     self.host = response.headers["X-Forwarded-For"]
                    logger.info("VLLM server is up!")
                    return None

            logger.info(f"VLLM server is not up yet. Retrying in {retry_interval} seconds...")
            time.sleep(retry_interval)

    def _normalize_cuda_device(self, device: Union[torch.device, str, int]) -> torch.device:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available, but NCCL communicator requires a CUDA device.")

        if isinstance(device, torch.device):
            if device.type != "cuda":
                raise ValueError(f"Expected a CUDA device, got {device}")
            return device

        if isinstance(device, int):
            # int 索引：和 CUDA_VISIBLE_DEVICES 对齐，0 表示可见的第0张卡
            return torch.device(f"cuda:{device}")

        if isinstance(device, str):
            d = device.lower()
            if d == "cpu":
                raise ValueError("NCCL communicator does not support CPU. Please use a CUDA device.")
            if d == "cuda":
                # 未显式指定索引：使用当前设备，否则默认0
                idx = torch.cuda.current_device() if torch.cuda.device_count() > 0 else 0
                return torch.device(f"cuda:{idx}")
            if d.startswith("cuda:"):
                return torch.device(d)

        raise ValueError(f"Unsupported device spec: {device!r}")

    def init_communicator(self, device: Union[torch.device, str, int] = 0):
        # 1) 先从 vLLM 拿 world_size（你的原逻辑保持不变）
        url = f"{self.base_url}/get_world_size/"
        response = requests.get(url)
        if response.status_code == 200:
            vllm_world_size = response.json()["world_size"]
        else:
            raise Exception(f"Request failed: {response.status_code}, {response.text}")

        world_size = vllm_world_size + 1
        self.rank = vllm_world_size

        # 2) 规范化CUDA设备
        cuda_device = self._normalize_cuda_device(device)

        # 3) 取本设备UUID（注意 get_device_properties 需要索引）
        device_index = cuda_device.index if cuda_device.index is not None else torch.cuda.current_device()
        client_device_uuid = str(torch.cuda.get_device_properties(device_index).uuid)

        # 4) 通知服务器初始化通信器
        url = f"{self.base_url}/init_communicator/"
        response = self.session.post(
            url,
            json={
                "host": self.host,
                "port": self.group_port,
                "world_size": world_size,
                "client_device_uuid": client_device_uuid,
            },
        )
        if response.status_code != 200:
            raise Exception(f"Request failed: {response.status_code}, {response.text}")

        time.sleep(0.2)

        # 5) 进程组 & NCCL 通信器（显式设置当前设备也更稳）
        torch.cuda.set_device(device_index)

        pg = StatelessProcessGroup.create(
            host=self.host, port=self.group_port, rank=self.rank, world_size=world_size
        )
        self.pynccl_comm = PyNcclCommunicator(pg, device=cuda_device)
        self.communicator_initialized = True

        # Register cleanup
        atexit.register(self.close_communicator)
    
    def is_communicator_initialized(self):
        return self.communicator_initialized

    def generate(
        self,
        prompts: List[str],
        images: Optional[List] = None,
        n: int = 1,
        repetition_penalty: float = 1.0,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        min_p: float = 0.0,
        max_tokens: int = 16,
        guided_decoding_regex: Optional[str] = None,
        generation_kwargs: Optional[dict] = {},
        enable_thinking: bool = False,
    ) -> List[List[int]]:
        """Generate completions using VLLM server

        Args:
            prompts: List of text prompts for generation
            images: List of PIL Images (optional)
            n: Number of completions to generate for each prompt
            repetition_penalty: Parameter for repetition penalty
            temperature: Temperature parameter for sampling
            top_p: Top-p sampling parameter
            top_k: Top-k sampling parameter
            min_p: Minimum probability for sampling
            max_tokens: Maximum number of tokens to generate
            guided_decoding_regex: Regular expression to guide decoding
            generation_kwargs: Additional generation parameters

        Returns:
            List of lists of token IDs representing completions
        """
        url = f"{self.base_url}/generate/"
        # Work on a copy to avoid mutating caller's dict/default
        generation_kwargs = dict(generation_kwargs or {})
        # For vLLM < 0.9, do not send 'enable_thinking' at all
        if not getattr(self, "vllm_supports_thinking", False):
            if "enable_thinking" in generation_kwargs:
                generation_kwargs.pop("enable_thinking", None)
            if enable_thinking:
                logger.warning(
                    "'enable_thinking' requested but vLLM %s does not support it; ignoring.",
                    getattr(self, "vllm_version_str", "unknown"),
                )
        else:
            # TODO: using chat_template_kwargs and extra_body to support enable_thinking not generate_kwargs
            if enable_thinking:
                generation_kwargs["chat_template_kwargs"] = {
                    "chat_template_kwargs": {"enable_thinking": True}
                }
            else:
                generation_kwargs["chat_template_kwargs"] = {
                    "chat_template_kwargs": {"enable_thinking": False}
                }
        
        def pil_to_base64(image):
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            img_bytes = buffer.getvalue()
            return base64.b64encode(img_bytes).decode("utf-8")

        # Convert PIL images to base64 strings
        # TODO: remove this if not using images
        images = [pil_to_base64(img) for img in images] if images else None

        response = self.session.post(
            url,
            json={
                "prompts": prompts,
                "images": images,
                "n": n,
                "repetition_penalty": repetition_penalty,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "min_p": min_p,
                "max_tokens": max_tokens,
                "extra_body": generation_kwargs,
                
            },
        )
        if response.status_code == 200:
            return response.json()["completion_ids"]
        else:
            raise Exception(f"Request failed: {response.status_code}, {response.text}")

    def update_named_param(self, name: str, weights: torch.Tensor):
        """Update a specific named parameter and broadcast to VLLM server

        Args:
            name: Name of the layer whose weights are being updated
            weights: Tensor containing the updated weights
        """
        dtype, shape = str(weights.dtype), tuple(weights.shape)
        url = f"{self.base_url}/update_named_param/"
        response = self.session.post(url, json={"name": name, "dtype": dtype, "shape": shape})
        if response.status_code != 200:
            raise Exception(f"Request failed: {response.status_code}, {response.text}")

        # Broadcast the weights to the other processes
        if self.pynccl_comm is not None:
            self.pynccl_comm.broadcast(weights, src=self.rank)
            self.pynccl_comm.group.barrier()

    def update_model_params(self, model: nn.Module):
        """Update all parameters of the VLLM server with given model

        Args:
            model: Model whose parameters are to be updated
        """
        for name, param in model.named_parameters():
            self.update_named_param(name, param.data)

    def reset_prefix_cache(self):
        """Reset the prefix cache for the VLLM server"""
        url = f"{self.base_url}/reset_prefix_cache/"
        response = self.session.post(url)
        if response.status_code != 200:
            raise Exception(f"Request failed: {response.status_code}, {response.text}")

    def close_communicator(self):
        """Close the weight update group and clean up"""
        url = f"{self.base_url}/close_communicator/"
        try:
            response = self.session.post(url)
        except ConnectionError:
            # Server might be down
            pass
        else:
            if response.status_code != 200:
                logger.warning(f"Failed to close communicator: {response.status_code}, {response.text}")

# Example usage
if __name__ == "__main__":
    from vllm import SamplingParams

    client = VLLMClient()
    client.init_communicator(device="cuda")

    # Generate completions
    responses = client.generate(["Hello, AI!", "Tell me a joke"], n=4, max_tokens=32, sampling_params=SamplingParams())
    print("Responses:", responses)  # noqa

    # Update model weights
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B").to("cuda")
    client.update_model_params(model)
