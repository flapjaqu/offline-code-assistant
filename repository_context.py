#!/usr/bin/env python3
"""
Repository context injection for code assistant.
Provides file tree awareness, language detection, and code context.
"""

import os
import json
import hashlib
from typing import Dict, List, Any, Optional, Set
from pathlib import Path
import logging
from dataclasses import dataclass
from collections import defaultdict

logger = logging.getLogger(__name__)

@dataclass
class FileInfo:
    """Information about a file in the repository"""
    path: str
    name: str
    extension: str
    size: int
    language: str
    content: Optional[str] = None
    imports: List[str] = None
    exports: List[str] = None
    functions: List[str] = None
    classes: List[str] = None
    variables: List[str] = None
    constants: List[str] = None
    interfaces: List[str] = None
    types: List[str] = None

@dataclass
class RepositoryContext:
    """Context information about a repository"""
    root_path: str
    files: List[FileInfo]
    languages: Set[str]
    dependencies: Dict[str, List[str]]
    structure: Dict[str, Any]

class RepositoryAnalyzer:
    """Analyzes repository structure and extracts context"""
    
    def __init__(self, repo_path: str = "."):
        self.repo_path = Path(repo_path).resolve()
        self.file_extensions = {
            '.py': 'Python',
            '.js': 'JavaScript',
            '.ts': 'TypeScript',
            '.jsx': 'React',
            '.tsx': 'React',
            '.java': 'Java',
            '.cpp': 'C++',
            '.c': 'C',
            '.cs': 'C#',
            '.go': 'Go',
            '.rs': 'Rust',
            '.php': 'PHP',
            '.rb': 'Ruby',
            '.swift': 'Swift',
            '.kt': 'Kotlin',
            '.scala': 'Scala',
            '.html': 'HTML',
            '.css': 'CSS',
            '.scss': 'SCSS',
            '.less': 'Less',
            '.json': 'JSON',
            '.xml': 'XML',
            '.yaml': 'YAML',
            '.yml': 'YAML',
            '.md': 'Markdown',
            '.txt': 'Text',
            '.sql': 'SQL',
            '.sh': 'Shell',
            '.dockerfile': 'Docker',
            '.gitignore': 'Git',
            '.env': 'Environment',
        }
        
        # Common ignore patterns
        self.ignore_patterns = {
            '__pycache__', 'node_modules', '.git', '.vscode', '.idea',
            'venv', 'env', '.env', 'dist', 'build', 'target', 'bin',
            '.pytest_cache', '.mypy_cache', 'coverage', '.coverage'
        }
    
    def should_ignore_file(self, path: Path) -> bool:
        """Check if file should be ignored"""
        # Check ignore patterns
        for part in path.parts:
            if part in self.ignore_patterns:
                return True
        
        # Check hidden files
        if path.name.startswith('.') and path.name not in {'.gitignore', '.env', '.dockerfile'}:
            return True
        
        # Check file size (ignore very large files)
        if path.is_file() and path.stat().st_size > 1024 * 1024:  # 1MB
            return True
        
        return False
    
    def detect_language(self, file_path: Path) -> str:
        """Detect programming language from file extension"""
        extension = file_path.suffix.lower()
        return self.file_extensions.get(extension, 'Unknown')
    
    def extract_code_structure(self, file_path: Path, content: str) -> Dict[str, List[str]]:
        """Extract functions, classes, imports from code content"""
        language = self.detect_language(file_path)
        structure = {
            'functions': [],
            'classes': [],
            'imports': [],
            'exports': [],
            'variables': [],
            'constants': [],
            'interfaces': [],
            'types': []
        }
        
        if language == 'Python':
            structure.update(self._extract_python_structure(content))
        elif language in ['JavaScript', 'TypeScript']:
            structure.update(self._extract_js_structure(content))
        elif language == 'Java':
            structure.update(self._extract_java_structure(content))
        elif language == 'Go':
            structure.update(self._extract_go_structure(content))
        elif language in ['C', 'C++']:
            structure.update(self._extract_cpp_structure(content))
        elif language == 'Rust':
            structure.update(self._extract_rust_structure(content))
        
        return structure
    
    def _extract_python_structure(self, content: str) -> Dict[str, List[str]]:
        """Extract Python code structure"""
        import re
        
        functions = re.findall(r'def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', content)
        classes = re.findall(r'class\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*:', content)
        constants = re.findall(r'^([A-Z_][A-Z0-9_]*)\s*=', content, re.MULTILINE)
        variables = re.findall(r'^([a-z_][a-zA-Z0-9_]*)\s*=', content, re.MULTILINE)
        
        # Process imports line by line to avoid multi-line matches
        imports = []
        lines = content.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('import ') or line.startswith('from '):
                match = re.match(r'^(?:from\s+\S+\s+)?import\s+([a-zA-Z_][a-zA-Z0-9_*,\s]+)$', line)
                if match:
                    import_list = match.group(1)
                    # Split by commas and strip whitespace
                    imports.extend([i.strip() for i in import_list.split(',') if i.strip()])
        
        return {
            'functions': functions,
            'classes': classes,
            'imports': imports,
            'exports': [],
            'constants': constants,
            'variables': variables,
            'interfaces': [],
            'types': []
        }
    
    def _extract_js_structure(self, content: str) -> Dict[str, List[str]]:
        """Extract JavaScript/TypeScript code structure with support for modern syntax."""
        import re
        
        # Match function declarations (including async/arrow functions)
        functions = re.findall(
            r'(?:async\s+)?(?:function\s+([a-zA-Z_$][\w$]*)\s*\(|const\s+([a-zA-Z_$][\w$]*)\s*=\s*(?:async\s*)?\s*\([^)]*\)\s*=>)',
            content
        )
        # Flatten and filter the matches
        functions = [f[0] or f[1] for f in functions if any(f)]
        
        # Match class declarations and methods
        classes = re.findall(r'class\s+([a-zA-Z_$][\w$]*)', content)
        
        # Match imports (ES modules)
        imports = re.findall(
            r'import\s+(?:(?:\*\s+as\s+([\w$]+))|{([^}]+)}|([\w$]+))\s+from\s+[\'"]([^\'"]+)[\'"]|import\s*[\'"]([^\'"]+)[\'"]',
            content
        )
        
        # Process imports to extract package names
        clean_imports = []
        for imp in imports:
            # Handle different import styles
            if imp[0]:  # import * as name from 'module'
                clean_imports.append(imp[0])
            elif imp[1]:  # import { name1, name2 } from 'module'
                clean_imports.extend([n.strip() for n in imp[1].split(',') if n.strip()])
            elif imp[2]:  # import name from 'module'
                clean_imports.append(imp[2])
            elif imp[4]:  # import 'module'
                clean_imports.append(imp[4].split('/')[-1])  # Get the main module name
        
        # Match exports (ES modules)
        exports = re.findall(
            r'export\s+(?:const|let|var|function|class|default\s+)?\s*([a-zA-Z_$][\w$]*)',
            content
        )
        
        # Match variables and constants
        variables = re.findall(
            r'(?:const|let|var)\s+([a-zA-Z_$][\w$]*)(?:\s*[:=])',
            content
        )
        
        # Match TypeScript interfaces and types
        interfaces = re.findall(r'interface\s+([a-zA-Z_$][\w$]*)', content)
        types = re.findall(r'type\s+([a-zA-Z_$][\w$]*)', content)
        
        # Match class properties and methods
        class_members = re.findall(
            r'(?:public|private|protected|static|readonly)?\s*'
            r'(?:async\s+)?'  # async methods
            r'(?:get\s+|set\s+|constructor\s*\(|([a-zA-Z_$][\w$]*)\s*\([^)]*\)\s*(?::\s*[^{]*)?\{)',
            content
        )
        # Add class methods to functions
        functions.extend([m for m in class_members if m and m not in functions])
        
        return {
            'functions': functions,
            'classes': classes,
            'imports': clean_imports,
            'exports': exports,
            'variables': variables,
            'constants': [v for v in variables if v.isupper()],  # UPPER_CASE variables as constants
            'interfaces': interfaces,
            'types': types
        }
    
    def _extract_java_structure(self, content: str) -> Dict[str, List[str]]:
        """Extract Java code structure"""
        import re
        
        functions = re.findall(r'(?:public|private|protected)?\s*(?:static)?\s*\w+\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', content)
        classes = re.findall(r'(?:public\s+)?class\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*{', content)
        interfaces = re.findall(r'(?:public\s+)?interface\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*{', content)
        imports = re.findall(r'^import\s+([a-zA-Z_][a-zA-Z0-9_.*]+);', content, re.MULTILINE)
        
        return {
            'functions': functions,
            'classes': classes,
            'imports': imports,
            'exports': [],
            'constants': [],
            'variables': [],
            'interfaces': interfaces,
            'types': []
        }
    
    def _extract_go_structure(self, content: str) -> Dict[str, List[str]]:
        """Extract Go code structure"""
        import re
        
        functions = re.findall(r'func\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', content)
        imports = re.findall(r'import\s*\(\s*"([^"]+)"\s*\)', content, re.MULTILINE)
        types = re.findall(r'type\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+(?:struct|interface)', content)
        
        return {
            'functions': functions,
            'classes': [],  # Go doesn't have classes
            'imports': imports,
            'exports': [],
            'constants': [],
            'variables': [],
            'interfaces': [],
            'types': types
        }
    
    def _extract_cpp_structure(self, content: str) -> Dict[str, List[str]]:
        """Extract C/C++ code structure"""
        import re
        
        functions = re.findall(r'(?:\w+\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\([^)]*\)\s*(?:const)?\s*{', content)
        classes = re.findall(r'class\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*{', content)
        structs = re.findall(r'struct\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*{', content)
        includes = re.findall(r'#include\s*[<"]([^>"]+)[>"]', content)
        
        return {
            'functions': functions,
            'classes': classes,
            'imports': includes,
            'exports': [],
            'constants': [],
            'variables': [],
            'interfaces': structs,  # Treat structs as interfaces
            'types': []
        }
    
    def _extract_rust_structure(self, content: str) -> Dict[str, List[str]]:
        """Extract Rust code structure"""
        import re
        
        functions = re.findall(r'fn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', content)
        structs = re.findall(r'struct\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*{', content)
        enums = re.findall(r'enum\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*{', content)
        traits = re.findall(r'trait\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*{', content)
        imports = re.findall(r'use\s+([^;]+);', content)
        
        return {
            'functions': functions,
            'classes': structs,  # Treat structs as classes
            'imports': imports,
            'exports': [],
            'constants': [],
            'variables': [],
            'interfaces': traits,  # Treat traits as interfaces
            'types': enums
        }
    
    def analyze_file(self, file_path: Path) -> Optional[FileInfo]:
        """Analyze a single file and extract information"""
        if self.should_ignore_file(file_path):
            return None
        
        try:
            stat = file_path.stat()
            language = self.detect_language(file_path)
            
            # Read file content for code files
            content = None
            structure = {'functions': [], 'classes': [], 'imports': [], 'exports': []}
            
            if language != 'Unknown' and stat.st_size < 100 * 1024:  # 100KB limit
                try:
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                    structure = self.extract_code_structure(file_path, content)
                except Exception as e:
                    logger.warning(f"Failed to read file {file_path}: {e}")
            
            return FileInfo(
                path=str(file_path.relative_to(self.repo_path)),
                name=file_path.name,
                extension=file_path.suffix,
                size=stat.st_size,
                language=language,
                content=content[:5000] if content else None,  # Store first 5KB for context
                imports=structure['imports'],
                exports=structure['exports'],
                functions=structure['functions'],
                classes=structure['classes'],
                variables=structure['variables'],
                constants=structure['constants'],
                interfaces=structure['interfaces'],
                types=structure['types']
            )
        
        except Exception as e:
            logger.error(f"Error analyzing file {file_path}: {e}")
            return None
    
    def analyze_repository(self) -> RepositoryContext:
        """Analyze entire repository and build context"""
        logger.info(f"Analyzing repository: {self.repo_path}")
        
        files = []
        languages = set()
        dependencies = defaultdict(list)
        
        # Walk through repository
        for root, dirs, filenames in os.walk(self.repo_path):
            root_path = Path(root)
            
            # Skip ignored directories
            dirs[:] = [d for d in dirs if d not in self.ignore_patterns]
            
            for filename in filenames:
                file_path = root_path / filename
                file_info = self.analyze_file(file_path)
                
                if file_info:
                    files.append(file_info)
                    languages.add(file_info.language)
                    
                    # Track dependencies
                    for imp in file_info.imports or []:
                        dependencies[file_info.path].append(imp)
        
        # Build repository structure
        structure = self._build_file_tree(files)
        
        logger.info(f"Analysis complete: {len(files)} files, {len(languages)} languages")
        
        return RepositoryContext(
            root_path=str(self.repo_path),
            files=files,
            languages=languages,
            dependencies=dict(dependencies),
            structure=structure
        )
    
    def _build_file_tree(self, files: List[FileInfo]) -> Dict[str, Any]:
        """Build hierarchical file tree structure"""
        tree = {}
        
        for file_info in files:
            parts = file_info.path.split('/')
            current = tree
            
            for part in parts[:-1]:  # Navigate to parent directory
                if part not in current:
                    current[part] = {'_type': 'directory', '_children': {}}
                current = current[part]['_children']
            
            # Add file
            file_name = parts[-1]
            current[file_name] = {
                '_type': 'file',
                'language': file_info.language,
                'size': file_info.size,
                'functions': file_info.functions or [],
                'classes': file_info.classes or [],
                'imports': file_info.imports or [],
                'exports': file_info.exports or [],
                'variables': file_info.variables or [],
                'constants': file_info.constants or [],
                'interfaces': file_info.interfaces or [],
                'types': file_info.types or []
            }
        
        return tree
    
    def get_context_for_query(self, query: str, max_files: int = 10) -> Dict[str, Any]:
        """Get relevant repository context for a specific query"""
        context = self.analyze_repository()
        
        # Simple relevance scoring based on query terms
        relevant_files = []
        query_lower = query.lower()
        
        for file_info in context.files:
            score = 0
            
            # Check if query mentions file name
            if any(term in file_info.name.lower() for term in query_lower.split()):
                score += 10
            
            # Check if query mentions language
            if file_info.language.lower() in query_lower:
                score += 5
            
            # Check if query mentions functions/classes
            if file_info.functions:
                if any(func.lower() in query_lower for func in file_info.functions):
                    score += 8
            
            if file_info.classes:
                if any(cls.lower() in query_lower for cls in file_info.classes):
                    score += 8
            
            # Check content relevance (if available)
            if file_info.content:
                if any(term in file_info.content.lower() for term in query_lower.split()):
                    score += 3
            
            if score > 0:
                relevant_files.append((file_info, score))
        
        # Sort by relevance and take top files
        relevant_files.sort(key=lambda x: x[1], reverse=True)
        top_files = [file_info for file_info, _ in relevant_files[:max_files]]
        
        return {
            'repository_root': context.root_path,
            'total_files': len(context.files),
            'languages': list(context.languages),
            'relevant_files': [
                {
                    'path': file_info.path,
                    'language': file_info.language,
                    'functions': file_info.functions or [],
                    'classes': file_info.classes or [],
                    'imports': file_info.imports or [],
                    'exports': file_info.exports or [],
                    'variables': file_info.variables or [],
                    'constants': file_info.constants or [],
                    'interfaces': file_info.interfaces or [],
                    'types': file_info.types or [],
                    'content_preview': file_info.content[:500] if file_info.content else None
                }
                for file_info in top_files
            ],
            'file_tree': context.structure
        }

class ContextInjector:
    """Injects repository context into chat messages"""
    
    def __init__(self, repo_path: str = "."):
        self.analyzer = RepositoryAnalyzer(repo_path)
        self._context_cache = {}
    
    def inject_context(self, messages: List[Dict[str, str]], max_context_length: int = 4000) -> List[Dict[str, str]]:
        """Inject repository context into messages"""
        # Get the last user message
        last_message = None
        for msg in reversed(messages):
            if msg['role'] == 'user':
                last_message = msg['content']
                break
        
        if not last_message:
            return messages
        
        # Get repository context
        try:
            context = self.analyzer.get_context_for_query(last_message)
        except Exception as e:
            logger.error(f"Failed to get repository context: {e}")
            return messages
        
        # Build context string
        context_parts = []
        
        if context['relevant_files']:
            context_parts.append("## Repository Context")
            context_parts.append(f"Repository: {context['repository_root']}")
            context_parts.append(f"Languages: {', '.join(context['languages'])}")
            context_parts.append(f"Relevant files ({len(context['relevant_files'])}):")
            
            for file_info in context['relevant_files']:
                context_parts.append(f"- {file_info['path']} ({file_info['language']})")
                
                if file_info['functions']:
                    context_parts.append(f"  Functions: {', '.join(file_info['functions'][:5])}")
                
                if file_info['classes']:
                    context_parts.append(f"  Classes: {', '.join(file_info['classes'][:5])}")
                
                if file_info['content_preview']:
                    preview = file_info['content_preview'][:200]
                    context_parts.append(f"  Preview: {preview}...")
        
        context_str = '\n'.join(context_parts)
        
        # Check context length and truncate if needed
        if len(context_str) > max_context_length:
            context_str = context_str[:max_context_length] + "\n... [truncated]"
        
        # Create new message with context
        if context_str:
            context_message = {
                'role': 'system',
                'content': f"""You are an AI coding assistant with knowledge of the current repository. Use this context to provide better, more relevant answers.

{context_str}

When providing code suggestions, consider the existing codebase structure and follow the patterns used in this repository."""
            }
            
            # Insert context message before the last user message
            new_messages = []
            for msg in messages:
                if msg['role'] == 'user' and msg == messages[-1]:
                    new_messages.append(context_message)
                new_messages.append(msg)
            
            return new_messages
        
        return messages

# Demo usage
if __name__ == "__main__":
    injector = ContextInjector(".")
    
    # Test messages
    test_messages = [
        {"role": "user", "content": "Create a Python function for data processing"}
    ]
    
    enhanced_messages = injector.inject_context(test_messages)
    
    print("Enhanced messages with repository context:")
    for i, msg in enumerate(enhanced_messages):
        print(f"\n--- Message {i+1} ({msg['role']}) ---")
        print(msg['content'][:500] + "..." if len(msg['content']) > 500 else msg['content'])
