"""
QLoRA fine-tuning pipeline for the offline code assistant.
Supports efficient fine-tuning of Llama models with minimal resources.
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import structlog
from unittest.mock import Mock

# Mock external dependencies if not available
try:
    import torch
except ImportError:
    torch = Mock()
    torch.Tensor = Mock

try:
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        DataCollatorForLanguageModeling
    )
except ImportError:
    AutoTokenizer = Mock()
    AutoModelForCausalLM = Mock()
    TrainingArguments = Mock()
    Trainer = Mock()
    DataCollatorForLanguageModeling = Mock()

try:
    from peft import LoraConfig, get_peft_model, TaskType, PeftModel
except ImportError:
    LoraConfig = Mock()
    get_peft_model = Mock()
    TaskType = Mock()
    PeftModel = Mock()

try:
    from datasets import Dataset, DatasetDict
except ImportError:
    Dataset = Mock()
    DatasetDict = Mock()

try:
    import numpy as np
except ImportError:
    np = Mock()

logger = structlog.get_logger()

@dataclass
class FineTuningConfig:
    """Configuration for fine-tuning"""
    model_name: str = "meta-llama/Llama-2-7b-hf"
    dataset_path: str = "./datasets"
    output_dir: str = "./fine_tuned_models"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"])
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 100
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    max_seq_length: int = 512
    use_4bit: bool = True
    use_nested_quant: bool = False
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"

@dataclass
class TrainingMetrics:
    """Metrics collected during training"""
    epoch: int
    step: int
    train_loss: float
    eval_loss: float
    perplexity: float
    learning_rate: float
    timestamp: datetime

class QLoRATrainer:
    """QLoRA fine-tuning trainer for code models"""
    
    def __init__(self, config: FineTuningConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self.trainer = None
        self.training_history: List[TrainingMetrics] = []
        
        # Create output directories
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        Path(config.dataset_path).mkdir(parents=True, exist_ok=True)
        
        logger.info("Initialized QLoRATrainer", 
                   device=str(self.device),
                   model=config.model_name,
                   lora_r=config.lora_r,
                   use_4bit=config.use_4bit)
    
    def prepare_model(self) -> None:
        """Load and prepare the model for QLoRA fine-tuning"""
        logger.info("Loading base model", model=self.config.model_name)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True,
            padding_side="right"
        )
        
        # Add pad token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Load model with quantization
        model_kwargs = {
            "torch_dtype": torch.float16,
            "device_map": "auto",
            "trust_remote_code": True
        }
        
        if self.config.use_4bit:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=self.config.bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=getattr(torch, self.config.bnb_4bit_compute_dtype),
                bnb_4bit_use_double_quant=self.config.use_nested_quant
            )
            model_kwargs["quantization_config"] = bnb_config
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            **model_kwargs
        )
        
        # Prepare model for training
        self.model.config.use_cache = False
        self.model.config.pretraining_tp = 1
        
        # Setup LoRA
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.target_modules,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
        
        logger.info("Model prepared for QLoRA training",
                   trainable_params=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                   total_params=sum(p.numel() for p in self.model.parameters()))
    
    def prepare_dataset(self, dataset_name: str) -> DatasetDict:
        """Prepare dataset for fine-tuning"""
        dataset_path = Path(self.config.dataset_path) / f"{dataset_name}.json"
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")
        
        # Load dataset
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        
        # Convert to Dataset
        dataset = Dataset.from_list(data)
        
        # Split dataset
        split_dataset = dataset.train_test_split(test_size=0.1, seed=42)
        
        logger.info("Dataset prepared",
                   name=dataset_name,
                   total_samples=len(dataset),
                   train_samples=len(split_dataset['train']),
                   eval_samples=len(split_dataset['test']))
        
        return split_dataset
    
    def tokenize_function(self, examples: Dict[str, List[str]]) -> Dict[str, torch.Tensor]:
        """Tokenize the dataset"""
        # Combine instruction and response
        texts = []
        for instruction, response in zip(examples.get('instruction', []), examples.get('response', [])):
            if instruction and response:
                # Format as instruction-following
                text = f"### Instruction:\\n{instruction}\\n\\n### Response:\\n{response}{self.tokenizer.eos_token}"
            elif response:
                # Just code completion
                text = f"{response}{self.tokenizer.eos_token}"
            else:
                continue
            texts.append(text)
        
        # Tokenize
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            padding=False,
            max_length=self.config.max_seq_length,
            return_tensors=None
        )
        
        return tokenized
    
    def train(self, dataset_name: str) -> str:
        """Run fine-tuning on the specified dataset"""
        logger.info("Starting QLoRA fine-tuning", dataset=dataset_name)
        
        # Prepare model and dataset
        if self.model is None:
            self.prepare_model()
        
        dataset = self.prepare_dataset(dataset_name)
        
        # Tokenize datasets
        tokenized_datasets = dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=dataset['train'].column_names
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
            pad_to_multiple_of=8
        )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            overwrite_output_dir=True,
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            warmup_steps=self.config.warmup_steps,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            eval_steps=self.config.eval_steps,
            evaluation_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            fp16=True,
            dataloader_pin_memory=False,
            report_to="tensorboard",
            logging_dir=f"{self.config.output_dir}/logs"
        )
        
        # Create trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_datasets['train'],
            eval_dataset=tokenized_datasets['test'],
            data_collator=data_collator,
            tokenizer=self.tokenizer
        )
        
        # Start training
        train_result = self.trainer.train()
        
        # Save model
        model_save_path = Path(self.config.output_dir) / f"{dataset_name}_qlora"
        self.trainer.save_model(str(model_save_path))
        self.tokenizer.save_pretrained(str(model_save_path))
        
        # Save training metrics
        metrics = train_result.metrics
        self.trainer.log_metrics("train", metrics)
        self.trainer.save_metrics("train", metrics)
        self.trainer.save_state()
        
        logger.info("Fine-tuning completed",
                   dataset=dataset_name,
                   model_path=str(model_save_path),
                   train_loss=metrics.get('train_loss'),
                   eval_loss=metrics.get('eval_loss'))
        
        return str(model_save_path)
    
    def evaluate(self, model_path: str, test_dataset: Dataset) -> Dict[str, float]:
        """Evaluate fine-tuned model"""
        logger.info("Evaluating model", model_path=model_path)
        
        # Load fine-tuned model
        from peft import PeftModel
        base_model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, model_path)
        
        # Tokenize test dataset
        tokenized_test = test_dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=test_dataset.column_names
        )
        
        # Evaluate
        eval_results = self.trainer.evaluate(tokenized_test)
        
        # Calculate perplexity
        perplexity = torch.exp(torch.tensor(eval_results['eval_loss']))
        eval_results['perplexity'] = perplexity.item()
        
        logger.info("Evaluation completed",
                   eval_loss=eval_results['eval_loss'],
                   perplexity=eval_results['perplexity'])
        
        return eval_results
    
    def generate_sample(self, model_path: str, prompt: str, max_length: int = 200) -> str:
        """Generate sample code with fine-tuned model"""
        # Load fine-tuned model
        from peft import PeftModel
        base_model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, model_path)
        
        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove the original prompt
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt):]
        
        return generated_text.strip()

class DatasetBuilder:
    """Builds datasets for fine-tuning"""
    
    def __init__(self, output_dir: str = "./datasets"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def build_python_dataset(self, repo_path: str) -> str:
        """Build Python-specific dataset from repository"""
        logger.info("Building Python dataset", repo_path=repo_path)
        
        dataset = []
        repo = Path(repo_path)
        
        # Collect Python files
        python_files = list(repo.rglob("*.py"))
        
        for py_file in python_files:
            try:
                content = py_file.read_text(encoding='utf-8')
                
                # Extract functions and classes
                lines = content.split('\n')
                for i, line in enumerate(lines):
                    if line.strip().startswith('def '):
                        # Extract function
                        func_lines = []
                        indent = len(line) - len(line.lstrip())
                        func_lines.append(line)
                        
                        # Get function body
                        for j in range(i + 1, len(lines)):
                            if lines[j].strip() == '':
                                func_lines.append(lines[j])
                            elif len(lines[j]) - len(lines[j].lstrip()) > indent:
                                func_lines.append(lines[j])
                            else:
                                break
                        
                        func_code = '\n'.join(func_lines)
                        
                        # Create instruction-response pair
                        dataset.append({
                            "instruction": f"Write a Python function that {line.strip()[4:].split('(')[0].strip()}",
                            "response": func_code,
                            "language": "python",
                            "file": str(py_file.relative_to(repo))
                        })
                    
                    elif line.strip().startswith('class '):
                        # Extract class
                        class_lines = []
                        indent = len(line) - len(line.lstrip())
                        class_lines.append(line)
                        
                        # Get class body
                        for j in range(i + 1, len(lines)):
                            if lines[j].strip() == '':
                                class_lines.append(lines[j])
                            elif len(lines[j]) - len(lines[j].lstrip()) > indent:
                                class_lines.append(lines[j])
                            else:
                                break
                        
                        class_code = '\n'.join(class_lines)
                        
                        dataset.append({
                            "instruction": f"Create a Python class named {line.strip()[6:].split('(')[0].strip()}",
                            "response": class_code,
                            "language": "python",
                            "file": str(py_file.relative_to(repo))
                        })
            except Exception as e:
                logger.warning("Failed to process Python file", file=str(py_file), error=str(e))
        
        # Save dataset
        dataset_path = self.output_dir / "python_code.json"
        with open(dataset_path, 'w') as f:
            json.dump(dataset, f, indent=2)
        
        logger.info("Python dataset built",
                   samples=len(dataset),
                   path=str(dataset_path))
        
        return str(dataset_path)
    
    def build_javascript_dataset(self, repo_path: str) -> str:
        """Build JavaScript-specific dataset from repository"""
        logger.info("Building JavaScript dataset", repo_path=repo_path)
        
        dataset = []
        repo = Path(repo_path)
        
        # Collect JavaScript/TypeScript files
        js_files = list(repo.rglob("*.js")) + list(repo.rglob("*.ts")) + list(repo.rglob("*.jsx")) + list(repo.rglob("*.tsx"))
        
        for js_file in js_files:
            try:
                content = js_file.read_text(encoding='utf-8')
                
                # Extract functions and classes
                lines = content.split('\n')
                for i, line in enumerate(lines):
                    if 'function ' in line or 'const ' in line and '=>' in line:
                        # Extract function
                        func_lines = []
                        indent = len(line) - len(line.lstrip())
                        func_lines.append(line)
                        
                        # Get function body
                        brace_count = line.count('{') - line.count('}')
                        j = i + 1
                        while j < len(lines) and brace_count > 0:
                            func_lines.append(lines[j])
                            brace_count += lines[j].count('{') - lines[j].count('}')
                            j += 1
                        
                        func_code = '\n'.join(func_lines)
                        
                        dataset.append({
                            "instruction": f"Write a JavaScript function",
                            "response": func_code,
                            "language": "javascript",
                            "file": str(js_file.relative_to(repo))
                        })
            except Exception as e:
                logger.warning("Failed to process JavaScript file", file=str(js_file), error=str(e))
        
        # Save dataset
        dataset_path = self.output_dir / "javascript_code.json"
        with open(dataset_path, 'w') as f:
            json.dump(dataset, f, indent=2)
        
        logger.info("JavaScript dataset built",
                   samples=len(dataset),
                   path=str(dataset_path))
        
        return str(dataset_path)
