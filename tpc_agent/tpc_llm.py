
import os
import sys
from typing import List, Dict, Any

project_root_path = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
# 仓库根目录
repo_root_path = os.path.dirname(project_root_path)
if project_root_path not in sys.path:
    sys.path.append(project_root_path)
if os.path.dirname(project_root_path) not in sys.path:
    sys.path.append(os.path.dirname(project_root_path))

# 尽量避免在 Windows 上导入 vLLM 依赖的模块
try:
    from agent.llms import AbstractLLM  # 正常路径（可能在 Linux/WSL2 下使用）
except Exception:
    # 本地最小替代接口，避免导入 agent.llms 时带出 vLLM 依赖
    from abc import ABC, abstractmethod

    class AbstractLLM(ABC):
        class ModeError(Exception):
            pass

        def __init__(self):
            self.input_token_count = 0
            self.output_token_count = 0
            self.input_token_maxx = 0

        def __call__(self, messages, one_line: bool = True, json_mode: bool = False):
            if one_line and json_mode:
                raise self.ModeError("one_line and json_mode cannot be True at the same time")
            return self._get_response(messages, one_line, json_mode)

        @abstractmethod
        def _get_response(self, messages, one_line: bool, json_mode: bool):
            pass

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class TPCLLM(AbstractLLM):
    def __init__(self, model_dir: str | None = None, max_new_tokens: int | None = None):
        super().__init__()
        self.name = "TPCLLM"

        # 模型路径优先级：参数 > 环境变量 > 项目默认（使用7B模型）
        if model_dir is None:
            # 环境变量优先
            model_dir = os.environ.get("TPC_LLM_MODEL_DIR")
            
            if model_dir is None:
                # 尝试多个可能的路径，优先使用7B模型
                possible_paths = [
                    r"E:\\Code\\ChinaTravel-main\\chinatravel\\local_llm\\Qwen2.5-7B-Instruct",
                    os.path.join(repo_root_path, "chinatravel", "local_llm", "Qwen2.5-7B-Instruct"),
                    os.path.join(repo_root_path, "chinatravel", "local_llm", "Qwen2.5-8B-Instruct"),  # 备用8B模型
                    "Qwen/Qwen2.5-7B-Instruct",  # 直接从HuggingFace下载
                ]
                
                for path in possible_paths:
                    if os.path.isdir(path) or path.startswith("Qwen/"):
                        model_dir = path
                        break
                
                if model_dir is None:
                    # 如果都找不到，使用HuggingFace 7B路径
                    model_dir = "Qwen/Qwen2.5-7B-Instruct"
                    print("未找到本地模型，将从HuggingFace下载Qwen2.5-7B-Instruct...")
        
        self.model_dir = model_dir
        print(f"使用模型路径: {self.model_dir}")

        # 检查本地目录是否存在（如果是本地路径）
        if not self.model_dir.startswith("Qwen/") and not os.path.isdir(self.model_dir):
            print(f"警告: 本地模型目录不存在: {self.model_dir}")
            print("将尝试从HuggingFace下载Qwen2.5-7B-Instruct模型...")
            self.model_dir = "Qwen/Qwen2.5-7B-Instruct"

        # 推理长度 - 旅行规划需要更长的输出
        if max_new_tokens is None:
            max_new_tokens = int(os.environ.get("TPC_LLM_MAX_NEW_TOKENS", "4096"))
        self.max_new_tokens = max_new_tokens

        # 设备与精度
        use_cuda = torch.cuda.is_available()
        torch_dtype = torch.float16 if use_cuda else torch.float32

        # 加载分词器与模型（Transformers 进程内推理）
        # Qwen2.5-8B-Instruct 支持更好的指令遵循能力
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_dir, 
                trust_remote_code=True, 
                local_files_only=False,  # 允许从hub下载配置
                padding_side="left"  # 为了批处理推理
            )
        except Exception as e:
            print(f"使用local_files_only=False重试加载分词器: {e}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_dir, 
                trust_remote_code=True, 
                local_files_only=False,
                padding_side="left"
            )
        
        # 设置pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        try:
            # 配置int4量化以减少GPU内存使用
            quantization_config = None
            if use_cuda:
                try:
                    from transformers import BitsAndBytesConfig
                    
                    quantization_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4"
                    )
                    
                    print("使用int4量化加载模型以节省GPU内存...")
                except ImportError:
                    print("BitsAndBytesConfig不可用，使用标准加载...")
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_dir,
                torch_dtype=torch_dtype,
                device_map="auto" if use_cuda else None,
                local_files_only=False,  # 允许从hub下载配置
                trust_remote_code=True,
                quantization_config=quantization_config,
            )
        except Exception as e:
            print(f"模型加载失败，尝试不使用flash attention: {e}")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_dir,
                torch_dtype=torch_dtype,
                device_map="auto" if use_cuda else None,
                local_files_only=False,
                trust_remote_code=True,
                quantization_config=quantization_config,
            )
        self.model.eval()
        
        print(f"TPCLLM 初始化完成，使用模型: {self.model_dir}")
        print(f"设备: {'CUDA' if use_cuda else 'CPU'}")
        print(f"最大生成长度: {self.max_new_tokens}")

    def _apply_chat_template(self, messages: List[Dict[str, Any]]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            # 兜底：简单拼接
            chunks = []
            for m in messages:
                role = m.get("role", "user")
                content = m.get("content", "")
                chunks.append(f"{role}: {content}")
            chunks.append("assistant:")
            return "\n".join(chunks)

    def _get_response(self, messages, one_line: bool, json_mode: bool):
        prompt_text = self._apply_chat_template(messages)
        inputs = self.tokenizer(prompt_text, return_tensors="pt", padding=True, truncation=True)

        # 将输入移动到模型设备
        device = next(self.model.parameters()).device
        for k in inputs:
            inputs[k] = inputs[k].to(device)

        # 生成参数配置
        generation_config = {
            "max_new_tokens": self.max_new_tokens,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
            "repetition_penalty": 1.1,  # 减少重复
        }
        
        if json_mode:
            # JSON模式：更严格的生成参数
            generation_config.update({
                "do_sample": False,
                "temperature": 0.1,
                "top_p": 0.9,
                "num_beams": 1,
            })
        else:
            # 普通模式：更有创造性的生成
            generation_config.update({
                "do_sample": True,
                "temperature": 0.3,
                "top_p": 0.85,
                "top_k": 40,
            })

        with torch.no_grad():
            # 流式生成
            print(f"\n🤖 模型开始生成回答...")
            print("=" * 50)
            
            # 使用流式生成
            from transformers import TextIteratorStreamer
            import threading
            
            streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            generation_kwargs = dict(inputs, streamer=streamer, **generation_config)
            
            # 在单独的线程中运行生成
            thread = threading.Thread(target=self.model.generate, kwargs=generation_kwargs)
            thread.start()
            
            # 收集生成的文本并实时显示
            generated_text = ""
            for new_text in streamer:
                print(new_text, end='', flush=True)
                generated_text += new_text
            
            thread.join()
            print("\n" + "=" * 50)
            print("🤖 模型生成完成")
            
            res = generated_text.strip()

        # 后处理
        if one_line:
            res = res.split("\n")[0]
        
        # 如果是JSON模式，尝试清理输出
        if json_mode:
            # 移除可能的markdown代码块标记
            if res.startswith("```json"):
                res = res[7:]
            if res.endswith("```"):
                res = res[:-3]
            res = res.strip()
        
        return res