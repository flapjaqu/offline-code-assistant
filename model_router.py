"""
Model routing system for the offline code assistant.
Routes different coding tasks to appropriate models based on task type, complexity, and language.
"""

import enum
import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import structlog
from pathlib import Path

logger = structlog.get_logger()

class TaskType(enum.Enum):
    """Types of coding tasks"""
    CODE_COMPLETION = "code_completion"
    CODE_GENERATION = "code_generation"
    CODE_EXPLANATION = "code_explanation"
    CODE_REFACTORING = "code_refactoring"
    DEBUGGING = "debugging"
    TESTING = "testing"
    DOCUMENTATION = "documentation"
    OPTIMIZATION = "optimization"
    ARCHITECTURE = "architecture"
    GENERAL_CHAT = "general_chat"

class ComplexityLevel(enum.Enum):
    """Complexity levels for tasks"""
    SIMPLE = "simple"      # Single line, basic operations
    MODERATE = "moderate"  # Multi-line, standard functions
    COMPLEX = "complex"    # Complex logic, multiple components
    EXPERT = "expert"      # Advanced patterns, architecture

class Language(enum.Enum):
    """Programming languages"""
    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    JAVA = "java"
    CPP = "cpp"
    C = "c"
    GO = "go"
    RUST = "rust"
    SQL = "sql"
    HTML = "html"
    CSS = "css"
    BASH = "bash"
    JSON = "json"
    YAML = "yaml"
    MARKDOWN = "markdown"
    UNKNOWN = "unknown"

@dataclass
class TaskFeatures:
    """Features extracted from a task"""
    task_type: TaskType
    complexity: ComplexityLevel
    language: Language
    context_length: int
    has_code_blocks: bool
    num_functions: int
    num_classes: int
    num_imports: int
    keywords: List[str] = field(default_factory=list)
    confidence: float = 0.0

@dataclass
class ModelInfo:
    """Information about an available model"""
    name: str
    path: str
    model_type: str  # "base", "fine_tuned", "specialized"
    supported_languages: List[Language]
    supported_tasks: List[TaskType]
    max_context: int
    speed: float  # tokens/second
    quality_score: float  # 0-1
    memory_usage: float  # GB
    is_available: bool = True
    last_used: Optional[datetime] = None

class TaskClassifier:
    """Classifies incoming tasks based on their content"""
    
    def __init__(self):
        self.task_keywords = {
            TaskType.CODE_COMPLETION: [
                "complete", "finish", "fill in", "continue", "add", "implement", "write"
            ],
            TaskType.CODE_GENERATION: [
                "generate", "create", "build", "make", "write", "implement", "develop"
            ],
            TaskType.CODE_EXPLANATION: [
                "explain", "what does", "how does", "why", "describe", "clarify"
            ],
            TaskType.CODE_REFACTORING: [
                "refactor", "improve", "optimize", "clean up", "reorganize", "rewrite"
            ],
            TaskType.DEBUGGING: [
                "debug", "fix", "error", "bug", "issue", "problem", "broken"
            ],
            TaskType.TESTING: [
                "test", "unit test", "test case", "coverage", "verify", "validate"
            ],
            TaskType.DOCUMENTATION: [
                "document", "docstring", "comment", "readme", "describe", "explain"
            ],
            TaskType.OPTIMIZATION: [
                "optimize", "performance", "speed", "memory", "efficient", "fast"
            ],
            TaskType.ARCHITECTURE: [
                "architecture", "design", "structure", "pattern", "framework", "system"
            ]
        }
        
        self.complexity_indicators = {
            ComplexityLevel.SIMPLE: [
                "print", "return", "pass", "break", "continue", "single", "basic"
            ],
            ComplexityLevel.MODERATE: [
                "function", "class", "loop", "if", "else", "try", "except", "with"
            ],
            ComplexityLevel.COMPLEX: [
                "decorator", "generator", "async", "await", "context", "manager", "metaclass"
            ],
            ComplexityLevel.EXPERT: [
                "metaclass", "decorator", "generator", "coroutine", "concurrency", "parallel"
            ]
        }
        
        self.language_patterns = {
            Language.PYTHON: ["def ", "class ", "import ", "from ", "print(", "self.", "__init__", "python"],
            Language.JAVASCRIPT: ["function ", "const ", "let ", "var ", "=>", "console.log", "this.", "javascript"],
            Language.TYPESCRIPT: ["interface ", "type ", "as ", ":", "<T>", "private ", "public ", "typescript"],
            Language.JAVA: ["public class", "private ", "public ", "static ", "void ", "String ", "java"],
            Language.CPP: ["#include", "std::", "cout", "cin", "int main", "::", "cpp"],
            Language.C: ["#include", "printf", "scanf", "int main", "malloc", "free", " c "],
            Language.GO: ["func ", "package ", "import ", "go ", "chan ", "defer ", "go "],
            Language.RUST: ["fn ", "let ", "mut ", "impl ", "trait ", "pub ", "rust"],
            Language.SQL: ["SELECT", "FROM", "WHERE", "INSERT", "UPDATE", "DELETE", "sql"],
            Language.HTML: ["<div", "<span", "<p>", "<h", "<script", "<style", "html"],
            Language.CSS: [".class", "#id", "{", "}", "margin:", "padding:", "display:", "css"],
            Language.BASH: ["#!/bin/bash", "echo", "if [", "for ", "done", "fi", "bash"],
            Language.JSON: ["{", "}", "[", "]", "\"", ":", "json"],
            Language.YAML: ["- ", "key:", "value:", "---", "...", "yaml"],
            Language.MARKDOWN: ["#", "##", "###", "*", "**", "```", "[", "]", "markdown"]
        }
    
    def classify_task(self, prompt: str, context: Optional[str] = None) -> TaskFeatures:
        """Classify a task based on prompt and context"""
        # Combine prompt and context for analysis
        full_text = f"{prompt} {context or ''}".lower()
        
        # Detect task type
        task_type = self._detect_task_type(full_text)
        
        # Detect complexity
        complexity = self._detect_complexity(full_text)
        
        # Detect language
        language = self._detect_language(full_text)
        
        # Extract features
        has_code_blocks = "```" in full_text or "def " in full_text or "function " in full_text
        num_functions = full_text.count("def ") + full_text.count("function ")
        # Count class keyword but exclude language mentions
        class_count = full_text.count(" class ")
        # Only subtract if it's actually a language mention followed by "class"
        for lang in Language:
            if f"{lang.value} class" in full_text:
                class_count -= full_text.count(f"{lang.value} class")
        num_classes = max(0, class_count)
        num_imports = full_text.count("import ") + full_text.count("from ") + full_text.count("include")
        
        # Extract keywords
        keywords = self._extract_keywords(full_text)
        
        # Calculate confidence
        confidence = self._calculate_confidence(task_type, complexity, language, full_text)
        
        return TaskFeatures(
            task_type=task_type,
            complexity=complexity,
            language=language,
            context_length=len(full_text),
            has_code_blocks=has_code_blocks,
            num_functions=num_functions,
            num_classes=num_classes,
            num_imports=num_imports,
            keywords=keywords,
            confidence=confidence
        )
    
    def _detect_task_type(self, text: str) -> TaskType:
        """Detect the type of task from text"""
        scores = {}
        
        for task_type, keywords in self.task_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text)
            scores[task_type] = score
        
        # Return task type with highest score, default to GENERAL_CHAT
        if max(scores.values()) == 0:
            return TaskType.GENERAL_CHAT
        
        return max(scores, key=scores.get)
    
    def _detect_complexity(self, text: str) -> ComplexityLevel:
        """Detect complexity level from text"""
        scores = {}
        
        for complexity, indicators in self.complexity_indicators.items():
            score = sum(1 for indicator in indicators if indicator in text)
            scores[complexity] = score
        
        # Return complexity with highest score
        return max(scores, key=scores.get)
    
    def _detect_language(self, text: str) -> Language:
        """Detect programming language from text"""
        # Check for explicit language mentions first (more specific patterns)
        explicit_checks = [
            (Language.JAVASCRIPT, ["javascript"]),
            (Language.TYPESCRIPT, ["typescript"]),
            (Language.PYTHON, ["python"]),
            (Language.JAVA, ["java"]),
            (Language.CPP, ["c++", "cpp"]),
            (Language.GO, ["golang", "go "]),
            (Language.RUST, ["rust"]),
            (Language.SQL, ["sql"]),
            (Language.HTML, ["html"]),
            (Language.CSS, ["css"]),
            (Language.BASH, ["bash"]),
            (Language.JSON, ["json"]),
            (Language.YAML, ["yaml"]),
            (Language.MARKDOWN, ["markdown"])
        ]
        
        for language, patterns in explicit_checks:
            for pattern in patterns:
                if pattern in text:
                    return language
        
        scores = {}
        
        for language, patterns in self.language_patterns.items():
            score = sum(1 for pattern in patterns if pattern in text)
            scores[language] = score
        
        # Return language with highest score, default to UNKNOWN
        if max(scores.values()) == 0:
            return Language.UNKNOWN
        
        return max(scores, key=scores.get)
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract relevant keywords from text"""
        # Simple keyword extraction - can be enhanced with NLP
        import re
        words = re.findall(r'\b\w+\b', text)
        
        # Filter out common words and return important ones
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        keywords = [word for word in words if len(word) > 3 and word not in stop_words]
        
        return keywords[:10]  # Return top 10 keywords
    
    def _calculate_confidence(self, task_type: TaskType, complexity: ComplexityLevel, 
                            language: Language, text: str) -> float:
        """Calculate confidence in the classification"""
        confidence = 0.5  # Base confidence
        
        # Increase confidence if we have clear indicators
        if task_type != TaskType.GENERAL_CHAT:
            confidence += 0.2
        
        if language != Language.UNKNOWN:
            confidence += 0.2
        
        if complexity != ComplexityLevel.SIMPLE:
            confidence += 0.1
        
        # Cap at 1.0
        return min(confidence, 1.0)

class ModelRouter:
    """Routes tasks to appropriate models"""
    
    def __init__(self, models_config_path: str = "./models_config.json"):
        self.models_config_path = Path(models_config_path)
        self.models: Dict[str, ModelInfo] = {}
        self.classifier = TaskClassifier()
        self.routing_rules = self._load_routing_rules()
        self._load_models()
    
    def _load_routing_rules(self) -> Dict[str, Any]:
        """Load routing rules configuration"""
        default_rules = {
            "task_type_priority": {
                TaskType.CODE_COMPLETION: ["fine_tuned", "base"],
                TaskType.CODE_GENERATION: ["fine_tuned", "base"],
                TaskType.CODE_EXPLANATION: ["base", "fine_tuned"],
                TaskType.CODE_REFACTORING: ["fine_tuned", "base"],
                TaskType.DEBUGGING: ["fine_tuned", "base"],
                TaskType.TESTING: ["fine_tuned", "base"],
                TaskType.DOCUMENTATION: ["base", "fine_tuned"],
                TaskType.OPTIMIZATION: ["fine_tuned", "base"],
                TaskType.ARCHITECTURE: ["fine_tuned", "base"],
                TaskType.GENERAL_CHAT: ["base"]
            },
            "complexity_thresholds": {
                ComplexityLevel.SIMPLE: {"max_context": 512, "min_quality": 0.6},
                ComplexityLevel.MODERATE: {"max_context": 1024, "min_quality": 0.7},
                ComplexityLevel.COMPLEX: {"max_context": 2048, "min_quality": 0.8},
                ComplexityLevel.EXPERT: {"max_context": 4096, "min_quality": 0.9}
            },
            "language_specialization": {
                Language.PYTHON: ["python_fine_tuned", "base"],
                Language.JAVASCRIPT: ["javascript_fine_tuned", "base"],
                Language.TYPESCRIPT: ["typescript_fine_tuned", "base"],
                Language.JAVA: ["java_fine_tuned", "base"],
                Language.CPP: ["cpp_fine_tuned", "base"],
                Language.GO: ["go_fine_tuned", "base"],
                Language.RUST: ["rust_fine_tuned", "base"]
            }
        }
        
        if self.models_config_path.exists():
            try:
                with open(self.models_config_path, 'r') as f:
                    config = json.load(f)
                    return config.get("routing_rules", default_rules)
            except Exception as e:
                logger.warning("Failed to load routing rules", error=str(e))
        
        return default_rules
    
    def _load_models(self):
        """Load available models from configuration"""
        # Default models configuration
        default_models = {
            "base_llama_7b": ModelInfo(
                name="Llama-2-7B",
                path="meta-llama/Llama-2-7b-hf",
                model_type="base",
                supported_languages=list(Language),
                supported_tasks=list(TaskType),
                max_context=4096,
                speed=50.0,
                quality_score=0.8,
                memory_usage=14.0
            ),
            "python_fine_tuned": ModelInfo(
                name="Python Fine-Tuned",
                path="./fine_tuned_models/python_qlora",
                model_type="fine_tuned",
                supported_languages=[Language.PYTHON],
                supported_tasks=[TaskType.CODE_COMPLETION, TaskType.CODE_GENERATION, TaskType.DEBUGGING],
                max_context=2048,
                speed=45.0,
                quality_score=0.9,
                memory_usage=8.0
            ),
            "javascript_fine_tuned": ModelInfo(
                name="JavaScript Fine-Tuned",
                path="./fine_tuned_models/javascript_qlora",
                model_type="fine_tuned",
                supported_languages=[Language.JAVASCRIPT, Language.TYPESCRIPT],
                supported_tasks=[TaskType.CODE_COMPLETION, TaskType.CODE_GENERATION],
                max_context=2048,
                speed=45.0,
                quality_score=0.9,
                memory_usage=8.0
            )
        }
        
        # Load from config file if exists
        if self.models_config_path.exists():
            try:
                with open(self.models_config_path, 'r') as f:
                    config = json.load(f)
                    for model_id, model_data in config.get("models", {}).items():
                        # Convert string lists back to enums
                        model_data["supported_languages"] = [Language(lang) for lang in model_data["supported_languages"]]
                        model_data["supported_tasks"] = [TaskType(task) for task in model_data["supported_tasks"]]
                        self.models[model_id] = ModelInfo(**model_data)
            except Exception as e:
                logger.warning("Failed to load models config", error=str(e))
        
        # Use defaults if no config or failed to load
        if not self.models:
            self.models = default_models
        
        logger.info("Models loaded", count=len(self.models))
    
    def route_task(self, prompt: str, context: Optional[str] = None, 
                   preferred_model: Optional[str] = None) -> Tuple[ModelInfo, float]:
        """Route a task to the best available model"""
        # Classify the task
        features = self.classifier.classify_task(prompt, context)
        
        logger.info("Task classified",
                   task_type=features.task_type.value,
                   complexity=features.complexity.value,
                   language=features.language.value,
                   confidence=features.confidence)
        
        # If preferred model is specified and available, use it
        if preferred_model and preferred_model in self.models:
            model = self.models[preferred_model]
            if model.is_available and self._is_model_suitable(model, features):
                return model, 1.0
        
        # Find best model based on routing rules
        candidates = self._find_candidate_models(features)
        
        if not candidates:
            # Fallback to base model
            base_models = [m for m in self.models.values() if m.model_type == "base"]
            if base_models:
                return base_models[0], 0.5
            else:
                raise ValueError("No suitable models available")
        
        # Score candidates
        scored_candidates = self._score_candidates(candidates, features)
        
        # Return best candidate
        best_model, score = max(scored_candidates, key=lambda x: x[1])
        
        # Update model usage
        best_model.last_used = datetime.now()
        
        logger.info("Task routed",
                   model=best_model.name,
                   score=score,
                   reasoning=self._get_routing_reasoning(best_model, features))
        
        return best_model, score
    
    def _find_candidate_models(self, features: TaskFeatures) -> List[ModelInfo]:
        """Find candidate models for the task"""
        candidates = []
        
        # Check task type priority
        task_priorities = self.routing_rules["task_type_priority"].get(
            features.task_type, ["base", "fine_tuned"]
        )
        
        # Check language specialization
        lang_specialization = self.routing_rules["language_specialization"].get(
            features.language, []
        )
        
        # Combine priorities
        model_types = task_priorities + lang_specialization
        
        for model in self.models.values():
            if not model.is_available:
                continue
            
            # Check if model supports the task type
            if features.task_type not in model.supported_tasks:
                continue
            
            # Check if model supports the language
            if features.language not in model.supported_languages:
                continue
            
            # Check complexity requirements
            complexity_req = self.routing_rules["complexity_thresholds"][features.complexity]
            if model.quality_score < complexity_req["min_quality"]:
                continue
            
            candidates.append(model)
        
        return candidates
    
    def _score_candidates(self, candidates: List[ModelInfo], 
                         features: TaskFeatures) -> List[Tuple[ModelInfo, float]]:
        """Score candidate models for the task"""
        scored = []
        
        for model in candidates:
            score = 0.3  # Base score
            
            # Quality score
            score += model.quality_score * 0.3
            
            # Speed score
            score += (model.speed / 100.0) * 0.2
            
            # Task type match
            if features.task_type in model.supported_tasks:
                score += 0.15
            
            # Language match
            if features.language in model.supported_languages:
                score += 0.15
            
            # Context length suitability
            if features.context_length <= model.max_context:
                score += 0.1
            
            # Bonus for fine-tuned models
            if model.model_type == "fine_tuned":
                score += 0.1
            
            scored.append((model, score))
        
        return scored
    
    def _is_model_suitable(self, model: ModelInfo, features: TaskFeatures) -> bool:
        """Check if a model is suitable for the task"""
        if not model.is_available:
            return False
        
        if features.task_type not in model.supported_tasks:
            return False
        
        if features.language not in model.supported_languages:
            return False
        
        if features.context_length > model.max_context:
            return False
        
        return True
    
    def _get_routing_reasoning(self, model: ModelInfo, features: TaskFeatures) -> str:
        """Get reasoning for model selection"""
        reasons = []
        
        if model.model_type == "fine_tuned":
            reasons.append(f"Fine-tuned for {features.language.value}")
        
        if features.task_type in model.supported_tasks:
            reasons.append(f"Supports {features.task_type.value}")
        
        if model.quality_score >= 0.9:
            reasons.append("High quality score")
        
        if features.complexity == ComplexityLevel.EXPERT:
            reasons.append("Handles complex tasks")
        
        return ", ".join(reasons) if reasons else "Best available model"
    
    def get_model_info(self, model_id: str) -> Optional[ModelInfo]:
        """Get information about a specific model"""
        return self.models.get(model_id)
    
    def list_available_models(self) -> List[ModelInfo]:
        """List all available models"""
        return [m for m in self.models.values() if m.is_available]
    
    def update_model_status(self, model_id: str, is_available: bool):
        """Update model availability status"""
        if model_id in self.models:
            self.models[model_id].is_available = is_available
            logger.info("Model status updated", model_id=model_id, available=is_available)
