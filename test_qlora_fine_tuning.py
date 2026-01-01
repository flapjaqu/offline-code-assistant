#!/usr/bin/env python3
"""
Tests for QLoRA fine-tuning functionality.
"""

import pytest
import tempfile
import json
import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# Mock torch if not available
try:
    import torch
except ImportError:
    torch = Mock()

from qlora_fine_tuning import QLoRATrainer, FineTuningConfig, DatasetBuilder

class TestFineTuningConfig:
    
    def test_default_config(self):
        """Test default fine-tuning configuration"""
        config = FineTuningConfig()
        
        assert config.model_name == "meta-llama/Llama-2-7b-hf"
        assert config.lora_r == 16
        assert config.lora_alpha == 32
        assert config.learning_rate == 2e-4
        assert config.num_train_epochs == 3
        assert config.use_4bit is True
        assert config.max_seq_length == 512
    
    def test_custom_config(self):
        """Test custom fine-tuning configuration"""
        config = FineTuningConfig(
            model_name="custom/model",
            lora_r=32,
            learning_rate=1e-4,
            num_train_epochs=5
        )
        
        assert config.model_name == "custom/model"
        assert config.lora_r == 32
        assert config.learning_rate == 1e-4
        assert config.num_train_epochs == 5

class TestDatasetBuilder:
    
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for testing"""
        with tempfile.TemporaryDirectory() as temp_dir:
            yield Path(temp_dir)
    
    def test_build_python_dataset(self, temp_dir):
        """Test building Python dataset from repository"""
        # Create test Python files
        test_repo = temp_dir / "test_repo"
        test_repo.mkdir()
        
        # Create a Python file with functions and classes
        py_file = test_repo / "example.py"
        py_file.write_text("""
def hello_world():
    print("Hello, World!")

class Calculator:
    def __init__(self):
        self.result = 0
    
    def add(self, x, y):
        self.result = x + y
        return self.result
""")
        
        # Build dataset
        builder = DatasetBuilder(output_dir=str(temp_dir / "datasets"))
        dataset_path = builder.build_python_dataset(str(test_repo))
        
        # Verify dataset was created
        assert Path(dataset_path).exists()
        
        # Load and verify dataset content
        with open(dataset_path, 'r') as f:
            dataset = json.load(f)
        
        assert len(dataset) >= 2  # Should extract function and class
        
        # Check function extraction
        function_items = [item for item in dataset if "def hello_world" in item['response']]
        assert len(function_items) > 0
        assert function_items[0]['language'] == 'python'
        assert "hello_world" in function_items[0]['instruction']
        
        # Check class extraction
        class_items = [item for item in dataset if "class Calculator" in item['response']]
        assert len(class_items) > 0
        assert class_items[0]['language'] == 'python'
        assert "Calculator" in class_items[0]['instruction']
    
    def test_build_javascript_dataset(self, temp_dir):
        """Test building JavaScript dataset from repository"""
        # Create test JavaScript files
        test_repo = temp_dir / "test_repo"
        test_repo.mkdir()
        
        # Create a JavaScript file
        js_file = test_repo / "example.js"
        js_file.write_text("""
function greet(name) {
    return `Hello, ${name}!`;
}

const add = (a, b) => {
    return a + b;
};

class User {
    constructor(name) {
        this.name = name;
    }
}
""")
        
        # Build dataset
        builder = DatasetBuilder(output_dir=str(temp_dir / "datasets"))
        dataset_path = builder.build_javascript_dataset(str(test_repo))
        
        # Verify dataset was created
        assert Path(dataset_path).exists()
        
        # Load and verify dataset content
        with open(dataset_path, 'r') as f:
            dataset = json.load(f)
        
        assert len(dataset) >= 1  # Should extract at least one function
        assert all(item['language'] == 'javascript' for item in dataset)

class TestQLoRATrainer:
    
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for testing"""
        with tempfile.TemporaryDirectory() as temp_dir:
            yield Path(temp_dir)
    
    @pytest.fixture
    def config(self, temp_dir):
        """Create test configuration"""
        # Create directories
        (temp_dir / "datasets").mkdir(exist_ok=True)
        (temp_dir / "models").mkdir(exist_ok=True)
        
        return FineTuningConfig(
            dataset_path=str(temp_dir / "datasets"),
            output_dir=str(temp_dir / "models"),
            num_train_epochs=1,  # Short for testing
            per_device_train_batch_size=1,
            max_seq_length=128
        )
    
    def test_trainer_initialization(self, config):
        """Test QLoRA trainer initialization"""
        trainer = QLoRATrainer(config)
        
        assert trainer.config == config
        assert trainer.tokenizer is None
        assert trainer.model is None
        assert trainer.trainer is None
        assert len(trainer.training_history) == 0
    
    @patch('qlora_fine_tuning.AutoTokenizer')
    @patch('qlora_fine_tuning.AutoModelForCausalLM')
    def test_prepare_model(self, mock_model, mock_tokenizer, config):
        """Test model preparation"""
        # Mock tokenizer
        mock_tok = Mock()
        mock_tok.pad_token = None
        mock_tok.eos_token = "<eos>"
        mock_tok.eos_token_id = 1
        mock_tokenizer.from_pretrained.return_value = mock_tok
        
        # Mock model
        mock_model_instance = Mock()
        mock_model_instance.config = Mock()
        mock_model.from_pretrained.return_value = mock_model_instance
        
        trainer = QLoRATrainer(config)
        trainer.prepare_model()
        
        # Verify tokenizer was loaded
        mock_tokenizer.from_pretrained.assert_called_once()
        assert mock_tok.pad_token == mock_tok.eos_token
        
        # Verify model was loaded
        mock_model.from_pretrained.assert_called_once()
        assert trainer.model is not None
    
    def test_tokenize_function(self, config):
        """Test tokenization function"""
        trainer = QLoRATrainer(config)
        
        # Mock tokenizer
        trainer.tokenizer = Mock()
        trainer.tokenizer.eos_token = "<eos>"
        trainer.tokenizer.return_value = {
            "input_ids": [[1, 2, 3]],
            "attention_mask": [[1, 1, 1]]
        }
        
        # Test data
        examples = {
            "instruction": ["Write a function"],
            "response": ["def test(): pass"]
        }
        
        result = trainer.tokenize_function(examples)
        
        # Verify tokenizer was called with formatted text
        trainer.tokenizer.assert_called_once()
        call_args = trainer.tokenizer.call_args[0][0]
        assert any("### Instruction:" in text for text in call_args)
        assert any("### Response:" in text for text in call_args)
    
    @patch('qlora_fine_tuning.AutoTokenizer')
    @patch('qlora_fine_tuning.AutoModelForCausalLM')
    def test_prepare_dataset(self, mock_model, mock_tokenizer, config, temp_dir):
        """Test dataset preparation"""
        # Create test dataset
        dataset_path = Path(config.dataset_path) / "test.json"
        test_data = [
            {"instruction": "Write hello", "response": "def hello(): pass"},
            {"instruction": "Create class", "response": "class Test: pass"}
        ]
        dataset_path.write_text(json.dumps(test_data))
        
        trainer = QLoRATrainer(config)
        
        # Mock tokenizer
        mock_tok = Mock()
        mock_tok.pad_token = "<pad>"
        mock_tok.eos_token = "<eos>"
        mock_tokenizer.from_pretrained.return_value = mock_tok
        
        dataset = trainer.prepare_dataset("test")
        
        assert 'train' in dataset
        assert 'test' in dataset
        assert len(dataset['train']) > 0
        assert len(dataset['test']) > 0
    
    @patch('qlora_fine_tuning.Trainer')
    @patch('qlora_fine_tuning.AutoTokenizer')
    @patch('qlora_fine_tuning.AutoModelForCausalLM')
    def test_train(self, mock_model, mock_tokenizer, mock_trainer_class, config, temp_dir):
        """Test training process"""
        # Create test dataset
        dataset_path = Path(config.dataset_path) / "test.json"
        test_data = [
            {"instruction": "Write hello", "response": "def hello(): pass"}
        ]
        dataset_path.write_text(json.dumps(test_data))
        
        # Mock tokenizer
        mock_tok = Mock()
        mock_tok.pad_token = "<pad>"
        mock_tok.eos_token = "<eos>"
        mock_tok.return_value = {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}
        mock_tokenizer.from_pretrained.return_value = mock_tok
        
        # Mock model
        mock_model_instance = Mock()
        mock_model_instance.config = Mock()
        mock_model.from_pretrained.return_value = mock_model_instance
        
        # Mock trainer
        mock_trainer = Mock()
        mock_trainer.train.return_value = Mock(metrics={"train_loss": 0.5, "eval_loss": 0.6})
        mock_trainer_class.return_value = mock_trainer
        
        trainer = QLoRATrainer(config)
        result_path = trainer.train("test")
        
        # Verify training was called
        mock_trainer.train.assert_called_once()
        mock_trainer.save_model.assert_called_once()
        
        # Verify result path
        assert Path(result_path).exists()
        assert "test_qlora" in result_path
    
    @patch('qlora_fine_tuning.PeftModel')
    @patch('qlora_fine_tuning.AutoModelForCausalLM')
    def test_generate_sample(self, mock_model, mock_peft, config):
        """Test sample generation"""
        # Mock model
        mock_model_instance = Mock()
        mock_model_instance.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])
        mock_model.from_pretrained.return_value = mock_model_instance
        
        # Mock PEFT model
        mock_peft_instance = Mock()
        mock_peft.from_pretrained.return_value = mock_peft_instance
        
        # Mock tokenizer
        trainer = QLoRATrainer(config)
        trainer.tokenizer = Mock()
        trainer.tokenizer.return_value = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}
        trainer.tokenizer.decode.return_value = "def hello(): pass"
        trainer.tokenizer.eos_token = "<eos>"
        trainer.device = "cpu"
        
        result = trainer.generate_sample("test_model", "Write a function")
        
        # Verify generation
        mock_peft_instance.generate.assert_called_once()
        trainer.tokenizer.decode.assert_called_once()
        assert result == "def hello(): pass"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
