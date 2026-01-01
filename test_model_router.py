#!/usr/bin/env python3
"""
Tests for model routing functionality.
"""

import pytest
import tempfile
import json
from pathlib import Path
from unittest.mock import Mock, patch
from model_router import (
    ModelRouter, TaskClassifier, TaskType, ComplexityLevel, Language,
    TaskFeatures, ModelInfo
)

class TestTaskClassifier:
    
    def test_classify_code_completion(self):
        """Test classification of code completion task"""
        classifier = TaskClassifier()
        
        prompt = "Complete this Python function: def calculate_sum(a, b):"
        features = classifier.classify_task(prompt)
        
        assert features.task_type == TaskType.CODE_COMPLETION
        assert features.language == Language.PYTHON
        assert features.has_code_blocks is True
        assert features.num_functions == 1
        assert features.confidence > 0.5
    
    def test_classify_code_generation(self):
        """Test classification of code generation task"""
        classifier = TaskClassifier()
        
        prompt = "Generate a class for a User with name and email"
        features = classifier.classify_task(prompt)
        
        assert features.task_type == TaskType.CODE_GENERATION
        assert features.num_classes == 1
        assert features.confidence > 0.5
    
    def test_classify_code_explanation(self):
        """Test classification of code explanation task"""
        classifier = TaskClassifier()
        
        prompt = "Explain what this Python code does: def fibonacci(n): return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)"
        features = classifier.classify_task(prompt)
        
        assert features.task_type == TaskType.CODE_EXPLANATION
        assert features.language == Language.PYTHON
        assert features.has_code_blocks is True
        assert features.num_functions == 1
    
    def test_classify_debugging(self):
        """Test classification of debugging task"""
        classifier = TaskClassifier()
        
        prompt = "Fix this error in my Python code: TypeError: can't multiply sequence by non-int of type 'str'"
        features = classifier.classify_task(prompt)
        
        assert features.task_type == TaskType.DEBUGGING
        assert features.language == Language.PYTHON
        assert "error" in features.keywords or "fix" in features.keywords
    
    def test_detect_language_python(self):
        """Test Python language detection"""
        classifier = TaskClassifier()
        
        prompt = "def hello_world(): print('Hello, World!')"
        features = classifier.classify_task(prompt)
        
        assert features.language == Language.PYTHON
    
    def test_detect_language_javascript(self):
        """Test JavaScript language detection"""
        classifier = TaskClassifier()
        
        prompt = "function helloWorld() { console.log('Hello, World!'); }"
        features = classifier.classify_task(prompt)
        
        assert features.language == Language.JAVASCRIPT
    
    def test_detect_complexity_simple(self):
        """Test simple complexity detection"""
        classifier = TaskClassifier()
        
        prompt = "Print hello world"
        features = classifier.classify_task(prompt)
        
        assert features.complexity == ComplexityLevel.SIMPLE
    
    def test_detect_complexity_complex(self):
        """Test complex complexity detection"""
        classifier = TaskClassifier()
        
        prompt = "Create a decorator that measures function execution time and logs it"
        features = classifier.classify_task(prompt)
        
        assert features.complexity in [ComplexityLevel.COMPLEX, ComplexityLevel.MODERATE]
    
    def test_extract_keywords(self):
        """Test keyword extraction"""
        classifier = TaskClassifier()
        
        prompt = "Create a Python function to calculate factorial with recursion"
        features = classifier.classify_task(prompt)
        
        assert "python" in features.keywords or "function" in features.keywords
        assert len(features.keywords) > 0

class TestModelRouter:
    
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for testing"""
        with tempfile.TemporaryDirectory() as temp_dir:
            yield Path(temp_dir)
    
    @pytest.fixture
    def router(self, temp_dir):
        """Create a model router with test configuration"""
        # Create test models config
        config_path = temp_dir / "models_config.json"
        config = {
            "models": {
                "base_model": {
                    "name": "Base Model",
                    "path": "meta-llama/Llama-2-7b-hf",
                    "model_type": "base",
                    "supported_languages": ["python", "javascript"],
                    "supported_tasks": ["code_completion", "code_generation"],
                    "max_context": 4096,
                    "speed": 50.0,
                    "quality_score": 0.8,
                    "memory_usage": 14.0
                },
                "python_fine_tuned": {
                    "name": "Python Fine-Tuned",
                    "path": "./fine_tuned_models/python_qlora",
                    "model_type": "fine_tuned",
                    "supported_languages": ["python"],
                    "supported_tasks": ["code_completion", "code_generation", "debugging"],
                    "max_context": 2048,
                    "speed": 45.0,
                    "quality_score": 0.9,
                    "memory_usage": 8.0
                }
            }
        }
        config_path.write_text(json.dumps(config))
        
        return ModelRouter(str(config_path))
    
    def test_initialization(self, router):
        """Test router initialization"""
        assert len(router.models) == 2
        assert "base_model" in router.models
        assert "python_fine_tuned" in router.models
        assert router.classifier is not None
    
    def test_route_python_task_to_fine_tuned(self, router):
        """Test routing Python task to fine-tuned model"""
        prompt = "Complete this Python function: def calculate_sum(a, b):"
        
        model, score = router.route_task(prompt)
        
        # Should prefer fine-tuned model for Python
        assert model.name == "Python Fine-Tuned"
        assert score > 0.5
    
    def test_route_javascript_task_to_base(self, router):
        """Test routing JavaScript task to base model"""
        prompt = "Create a JavaScript function for array sorting"
        
        model, score = router.route_task(prompt)
        
        # Should use base model for JavaScript (no JS fine-tuned in config)
        assert model.name == "Base Model"
        assert score > 0.5
    
    def test_route_with_preferred_model(self, router):
        """Test routing with preferred model specified"""
        prompt = "Create a Python function"
        preferred = "base_model"
        
        model, score = router.route_task(prompt, preferred_model=preferred)
        
        assert model.name == "Base Model"
        assert score == 1.0  # Preferred model gets perfect score
    
    def test_route_complex_task(self, router):
        """Test routing complex task"""
        prompt = "Create a Python decorator with context manager for database transactions"
        
        model, score = router.route_task(prompt)
        
        # Should route to appropriate model
        assert model is not None
        assert score > 0.5
    
    def test_list_available_models(self, router):
        """Test listing available models"""
        models = router.list_available_models()
        
        assert len(models) == 2
        assert all(model.is_available for model in models)
    
    def test_get_model_info(self, router):
        """Test getting specific model info"""
        model = router.get_model_info("python_fine_tuned")
        
        assert model is not None
        assert model.name == "Python Fine-Tuned"
        assert model.model_type == "fine_tuned"
    
    def test_get_nonexistent_model(self, router):
        """Test getting info for non-existent model"""
        model = router.get_model_info("nonexistent")
        
        assert model is None
    
    def test_update_model_status(self, router):
        """Test updating model availability"""
        # Update model to unavailable
        router.update_model_status("base_model", False)
        
        model = router.get_model_info("base_model")
        assert model.is_available is False
        
        # Update back to available
        router.update_model_status("base_model", True)
        
        model = router.get_model_info("base_model")
        assert model.is_available is True
    
    def test_route_with_unavailable_model(self, router):
        """Test routing when preferred model is unavailable"""
        # Make fine-tuned model unavailable
        router.update_model_status("python_fine_tuned", False)
        
        prompt = "Complete this Python function: def hello():"
        
        model, score = router.route_task(prompt)
        
        # Should fall back to base model
        assert model.name == "Base Model"
        assert score > 0.5
    
    def test_route_no_available_models(self, temp_dir):
        """Test routing when no models are available"""
        # Create router with no available models
        config_path = temp_dir / "empty_config.json"
        config = {"models": {}}
        config_path.write_text(json.dumps(config))
        
        router = ModelRouter(str(config_path))
        
        # Manually clear all models to test the error case
        router.models = {}
        
        with pytest.raises(ValueError, match="No suitable models available"):
            router.route_task("Complete this function")

class TestModelInfo:
    
    def test_model_info_creation(self):
        """Test ModelInfo dataclass creation"""
        model = ModelInfo(
            name="Test Model",
            path="test/path",
            model_type="base",
            supported_languages=[Language.PYTHON],
            supported_tasks=[TaskType.CODE_COMPLETION],
            max_context=2048,
            speed=50.0,
            quality_score=0.8,
            memory_usage=10.0
        )
        
        assert model.name == "Test Model"
        assert model.path == "test/path"
        assert model.model_type == "base"
        assert Language.PYTHON in model.supported_languages
        assert TaskType.CODE_COMPLETION in model.supported_tasks
        assert model.max_context == 2048
        assert model.speed == 50.0
        assert model.quality_score == 0.8
        assert model.memory_usage == 10.0
        assert model.is_available is True
        assert model.last_used is None

class TestTaskFeatures:
    
    def test_task_features_creation(self):
        """Test TaskFeatures dataclass creation"""
        features = TaskFeatures(
            task_type=TaskType.CODE_COMPLETION,
            complexity=ComplexityLevel.MODERATE,
            language=Language.PYTHON,
            context_length=100,
            has_code_blocks=True,
            num_functions=2,
            num_classes=1,
            num_imports=3,
            keywords=["python", "function"],
            confidence=0.8
        )
        
        assert features.task_type == TaskType.CODE_COMPLETION
        assert features.complexity == ComplexityLevel.MODERATE
        assert features.language == Language.PYTHON
        assert features.context_length == 100
        assert features.has_code_blocks is True
        assert features.num_functions == 2
        assert features.num_classes == 1
        assert features.num_imports == 3
        assert "python" in features.keywords
        assert "function" in features.keywords
        assert features.confidence == 0.8

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
