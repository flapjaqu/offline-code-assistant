#!/usr/bin/env python3
"""
Tests for repository context injection functionality.
"""

import pytest
import tempfile
import os
from pathlib import Path
from repository_context import RepositoryAnalyzer, ContextInjector

class TestRepositoryContext:
    
    @pytest.fixture
    def temp_repo(self):
        """Create a temporary repository with sample files"""
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_path = Path(temp_dir)
            
            # Create Python file
            python_file = repo_path / "main.py"
            python_file.write_text("""
import os
import sys
from typing import List

API_KEY = "secret"
MAX_RETRIES = 3

def process_data(data: List[str]) -> str:
    return ",".join(data)

class DataProcessor:
    def __init__(self):
        self.data = []
    
    def add_item(self, item: str):
        self.data.append(item)
""")
            
            # Create JavaScript file
            js_file = repo_path / "app.js" 
            js_file.write_text("""
const express = require('express');
const API_URL = 'https://api.example.com';

function fetchData() {
    return fetch(API_URL);
}

class UserService {
    constructor() {
        this.users = [];
    }
    
    addUser(user) {
        this.users.push(user);
    }
}

export default UserService;
""")
            
            # Create README
            readme = repo_path / "README.md"
            readme.write_text("# Test Repository\n\nThis is a test repository.")
            
            # Create subdirectory
            subdir = repo_path / "utils"
            subdir.mkdir()
            
            util_file = subdir / "helper.py"
            util_file.write_text("""
def helper_function():
    return "helper"
""")
            
            yield repo_path
    
    def test_analyze_repository(self, temp_repo):
        """Test repository analysis"""
        analyzer = RepositoryAnalyzer(str(temp_repo))
        context = analyzer.analyze_repository()
        
        # Should find 4 files (main.py, app.js, README.md, helper.py)
        assert len(context.files) == 4  
        assert 'Python' in context.languages
        assert 'JavaScript' in context.languages
        assert 'Markdown' in context.languages
        
        # Check Python file analysis
        python_file = next(f for f in context.files if f.name == 'main.py')
        assert 'process_data' in python_file.functions
        assert 'DataProcessor' in python_file.classes
        assert 'os' in python_file.imports
        assert 'API_KEY' in python_file.constants
        
        # Check JavaScript file analysis
        js_file = next(f for f in context.files if f.name == 'app.js')
        assert 'fetchData' in js_file.functions
        assert 'addUser' in js_file.functions  # Class method
        assert 'UserService' in js_file.classes
        assert 'express' in js_file.variables
        assert 'API_URL' in js_file.variables
        assert 'API_URL' in js_file.constants  # UPPER_CASE variables as constants
        assert 'UserService' in js_file.exports
    
    def test_context_for_query(self, temp_repo):
        """Test context retrieval for specific queries"""
        analyzer = RepositoryAnalyzer(str(temp_repo))
        
        # Query about Python function
        context = analyzer.get_context_for_query("process_data function")
        assert len(context['relevant_files']) > 0
        python_file = next(f for f in context['relevant_files'] if f['path'] == 'main.py')
        assert 'process_data' in python_file['functions']
        
        # Query about JavaScript class
        context = analyzer.get_context_for_query("UserService class")
        assert len(context['relevant_files']) > 0
        js_file = next(f for f in context['relevant_files'] if f['path'] == 'app.js')
        assert 'UserService' in js_file['classes']
    
    def test_context_injection(self, temp_repo):
        """Test context injection into messages"""
        injector = ContextInjector(str(temp_repo))
        
        messages = [
            {"role": "user", "content": "How do I use the process_data function?"}
        ]
        
        enhanced = injector.inject_context(messages)
        
        # Should have context message added
        assert len(enhanced) > len(messages)
        
        # Check context message contains repository info
        context_msg = enhanced[0]  # Context message should be first
        assert context_msg['role'] == 'system'
        assert 'Repository Context' in context_msg['content']
        assert 'process_data' in context_msg['content']
    
    def test_ignore_patterns(self, temp_repo):
        """Test that ignore patterns work correctly"""
        # Create files that should be ignored
        (temp_repo / "node_modules").mkdir()
        (temp_repo / "node_modules" / "package.json").write_text("{}")
        
        (temp_repo / "__pycache__").mkdir()
        (temp_repo / "__pycache__" / "main.pyc").write_text("compiled")
        
        (temp_repo / ".git").mkdir()
        (temp_repo / ".git" / "config").write_text("config")
        
        analyzer = RepositoryAnalyzer(str(temp_repo))
        context = analyzer.analyze_repository()
        
        # Should not include ignored files
        file_names = [f.name for f in context.files]
        assert 'package.json' not in file_names
        assert 'main.pyc' not in file_names
        assert 'config' not in file_names
    
    def test_language_detection(self, temp_repo):
        """Test language detection for various file types"""
        analyzer = RepositoryAnalyzer(str(temp_repo))
        
        # Test various extensions
        assert analyzer.detect_language(Path("test.py")) == 'Python'
        assert analyzer.detect_language(Path("test.js")) == 'JavaScript'
        assert analyzer.detect_language(Path("test.ts")) == 'TypeScript'
        assert analyzer.detect_language(Path("test.cpp")) == 'C++'
        assert analyzer.detect_language(Path("test.rs")) == 'Rust'
        assert analyzer.detect_language(Path("test.go")) == 'Go'
        assert analyzer.detect_language(Path("test.java")) == 'Java'
        assert analyzer.detect_language(Path("test.md")) == 'Markdown'
        assert analyzer.detect_language(Path("test.unknown")) == 'Unknown'

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
