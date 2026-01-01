#!/usr/bin/env python3
"""
Tests for multi-file generation functionality.
"""

import pytest
import tempfile
import os
from pathlib import Path
from multi_file_generator import MultiFileGenerator, GenerationType, GenerationRequest, FileTemplate

class TestMultiFileGenerator:
    
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for testing"""
        with tempfile.TemporaryDirectory() as temp_dir:
            yield Path(temp_dir)
    
    def test_generate_component(self, temp_dir):
        """Test generating a React component"""
        generator = MultiFileGenerator(str(temp_dir))
        
        request = GenerationRequest(
            type=GenerationType.COMPONENT,
            name="UserProfile",
            description="A user profile component",
            files=[
                FileTemplate(
                    path="components/UserProfile.jsx",
                    content="import React from 'react';\n\nexport const {{Name}} = () => {\n  return <div>{{description}}</div>;\n};",
                    language="javascript",
                    description="Main component"
                ),
                FileTemplate(
                    path="components/UserProfile.module.css",
                    content=".{{name}} {\n  color: blue;\n}",
                    language="css",
                    description="Component styles"
                )
            ],
            dependencies=["react"],
            output_dir="src"
        )
        
        result = generator.generate(request)
        
        assert result.success
        assert len(result.generated_files) >= 2  # Should generate requested files + test file
        
        # Check component file
        component_file = temp_dir / "src" / "components" / "UserProfile.jsx"
        assert component_file.exists()
        content = component_file.read_text()
        assert "UserProfile" in content
        assert "A user profile component" in content
        
        # Check styles file
        styles_file = temp_dir / "src" / "components" / "UserProfile.module.css"
        assert styles_file.exists()
        content = styles_file.read_text()
        assert ".userProfile" in content or ".UserProfile" in content  # Accept either format
        
        # Check test file (auto-generated)
        test_file = temp_dir / "src" / "UserProfile.test.js"
        assert test_file.exists()
    
    def test_generate_api(self, temp_dir):
        """Test generating an API endpoint"""
        generator = MultiFileGenerator(str(temp_dir))
        
        request = GenerationRequest(
            type=GenerationType.API,
            name="UserAPI",
            description="User management API",
            files=[
                FileTemplate(
                    path="routes/users.js",
                    content="const express = require('express');\nconst router = express.Router();\n\nrouter.get('/', (req, res) => {\n  res.json({ message: '{{description}}' });\n});\n\nmodule.exports = router;",
                    language="javascript",
                    description="User routes"
                )
            ],
            dependencies=["express"],
            output_dir="api"
        )
        
        result = generator.generate(request)
        
        assert result.success
        assert len(result.generated_files) >= 2  # Should generate requested files + OpenAPI spec
        
        # Check routes file
        routes_file = temp_dir / "api" / "routes" / "users.js"
        assert routes_file.exists()
        content = routes_file.read_text()
        assert "User management API" in content
        
        # Check OpenAPI spec (auto-generated)
        spec_file = temp_dir / "api" / "openapi.yaml"
        assert spec_file.exists()
    
    def test_generate_service(self, temp_dir):
        """Test generating a microservice"""
        generator = MultiFileGenerator(str(temp_dir))
        
        request = GenerationRequest(
            type=GenerationType.SERVICE,
            name="UserService",
            description="User microservice",
            files=[
                FileTemplate(
                    path="index.js",
                    content="const express = require('express');\nconst app = express();\n\napp.listen(3000, () => {\n  console.log('{{Name}} running on port 3000');\n});",
                    language="javascript",
                    description="Main service file"
                )
            ],
            dependencies=["express"],
            output_dir="services/user-service"
        )
        
        result = generator.generate(request)
        
        assert result.success
        assert len(result.generated_files) >= 2  # Should generate requested files + Dockerfile
        
        # Check main service file
        service_file = temp_dir / "services" / "user-service" / "index.js"
        assert service_file.exists()
        content = service_file.read_text()
        assert "UserService" in content
        
        # Check Dockerfile (auto-generated)
        dockerfile = temp_dir / "services" / "user-service" / "Dockerfile"
        assert dockerfile.exists()
    
    def test_generate_library(self, temp_dir):
        """Test generating a library"""
        generator = MultiFileGenerator(str(temp_dir))
        
        request = GenerationRequest(
            type=GenerationType.LIBRARY,
            name="StringUtils",
            description="String utility functions",
            files=[
                FileTemplate(
                    path="src/index.js",
                    content="export const {{name}}CamelCase = (str) => {\n  return str.replace(/(?:^|\\s)[a-z]/g, (match) => match.toUpperCase());\n};",
                    language="javascript",
                    description="Main library file"
                )
            ],
            dependencies=[],
            output_dir="packages/string-utils"
        )
        
        result = generator.generate(request)
        
        assert result.success
        assert len(result.generated_files) >= 2  # Should generate requested files + README
        
        # Check library file
        lib_file = temp_dir / "packages" / "string-utils" / "src" / "index.js"
        assert lib_file.exists()
        content = lib_file.read_text()
        assert "StringUtilsCamelCase" in content  # Keep original capitalization
        
        # Check README (auto-generated)
        readme = temp_dir / "packages" / "string-utils" / "README.md"
        assert readme.exists()
        content = readme.read_text()
        assert "# StringUtils" in content
    
    def test_generate_config(self, temp_dir):
        """Test generating configuration files"""
        generator = MultiFileGenerator(str(temp_dir))
        
        request = GenerationRequest(
            type=GenerationType.CONFIG,
            name="AppConfig",
            description="Application configuration",
            files=[
                FileTemplate(
                    path="config.json",
                    content="{\n  \"name\": \"{{name}}\",\n  \"description\": \"{{description}}\",\n  \"version\": \"1.0.0\"\n}",
                    language="json",
                    description="App configuration"
                )
            ],
            dependencies=[],
            output_dir="config"
        )
        
        result = generator.generate(request)
        
        assert result.success
        assert len(result.generated_files) >= 2  # Should generate requested files + .env.example
        
        # Check config file
        config_file = temp_dir / "config" / "config.json"
        assert config_file.exists()
        content = config_file.read_text()
        assert "AppConfig" in content
        
        # Check .env.example (auto-generated)
        env_file = temp_dir / "config" / ".env.example"
        assert env_file.exists()
    
    def test_overwrite_protection(self, temp_dir):
        """Test that existing files are not overwritten by default"""
        generator = MultiFileGenerator(str(temp_dir))
        
        # Create an existing file
        existing_file = temp_dir / "test.js"
        existing_file.write_text("existing content")
        
        request = GenerationRequest(
            type=GenerationType.LIBRARY,
            name="TestLib",
            description="Test library",
            files=[
                FileTemplate(
                    path="test.js",
                    content="new content",
                    language="javascript",
                    description="Test file"
                )
            ],
            output_dir="."
        )
        
        result = generator.generate(request)
        
        assert result.success
        assert len(result.generated_files) == 1  # Only README should be generated
        assert len(result.skipped_files) == 1
        assert "test.js" in result.skipped_files
        
        # File should still have original content
        assert existing_file.read_text() == "existing content"
    
    def test_overwrite_enabled(self, temp_dir):
        """Test that files can be overwritten when enabled"""
        generator = MultiFileGenerator(str(temp_dir))
        
        # Create an existing file
        existing_file = temp_dir / "test.js"
        existing_file.write_text("existing content")
        
        request = GenerationRequest(
            type=GenerationType.LIBRARY,
            name="TestLib",
            description="Test library",
            files=[
                FileTemplate(
                    path="test.js",
                    content="new content",
                    language="javascript",
                    description="Test file"
                )
            ],
            output_dir=".",
            overwrite=True
        )
        
        result = generator.generate(request)
        
        assert result.success
        assert len(result.generated_files) == 2  # File + README should be generated
        assert len(result.skipped_files) == 0
        
        # File should have new content
        assert existing_file.read_text() == "new content"
    
    def test_validation_errors(self, temp_dir):
        """Test request validation"""
        generator = MultiFileGenerator(str(temp_dir))
        
        # Test missing name
        request = GenerationRequest(
            type=GenerationType.LIBRARY,
            name="",  # Empty name
            description="Test",
            files=[],
            output_dir="."
        )
        
        result = generator.generate(request)
        assert not result.success
        assert "Name is required" in result.errors
        
        # Test invalid file path
        request2 = GenerationRequest(
            type=GenerationType.LIBRARY,
            name="Test",
            description="Test",
            files=[
                FileTemplate(
                    path="../outside.txt",  # Invalid path
                    content="content",
                    language="text",
                    description="Invalid file"
                )
            ],
            output_dir="."
        )
        
        result2 = generator.generate(request2)
        assert not result2.success
        assert "cannot contain '..'" in str(result2.errors)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
