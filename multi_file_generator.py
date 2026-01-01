"""
Multi-file generation workflows for the offline code assistant.
Supports generating multiple related files with context awareness.
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import structlog
from enum import Enum

logger = structlog.get_logger()

class GenerationType(Enum):
    """Types of multi-file generation"""
    COMPONENT = "component"  # React/Vue component with styles, tests, stories
    API = "api"  # API endpoints with models, routes, tests
    SERVICE = "service"  # Microservice with Docker, config, tests
    LIBRARY = "library"  # Library with source, tests, docs
    CONFIG = "config"  # Configuration files (docker, k8s, ci)

@dataclass
class FileTemplate:
    """Template for a file to be generated"""
    path: str  # Relative path from project root
    content: str  # Template content with placeholders
    language: str  # Programming language
    description: str  # Brief description of the file purpose

@dataclass
class GenerationRequest:
    """Request for multi-file generation"""
    type: GenerationType
    name: str  # Name of the component/service/library
    description: str  # Description of what to generate
    files: List[FileTemplate] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)  # Required dependencies
    output_dir: str = "."  # Where to generate files
    overwrite: bool = False  # Whether to overwrite existing files

@dataclass
class GenerationResult:
    """Result of multi-file generation"""
    success: bool
    generated_files: List[str] = field(default_factory=list)
    skipped_files: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

class MultiFileGenerator:
    """Generates multiple related files based on templates and context"""
    
    def __init__(self, repo_path: str = "."):
        self.repo_path = Path(repo_path).resolve()
        self.templates_dir = Path(__file__).parent / "templates"
        logger.info("Initialized MultiFileGenerator", repo_path=str(self.repo_path))
    
    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Generate multiple files based on the request"""
        result = GenerationResult(success=False)
        
        try:
            # Validate request
            validation_errors = self._validate_request(request)
            if validation_errors:
                result.errors.extend(validation_errors)
                return result
            
            # Create output directory if needed
            output_path = self.repo_path / request.output_dir
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Generate each file
            for file_template in request.files:
                try:
                    file_result = self._generate_file(file_template, request, output_path)
                    if file_result:
                        result.generated_files.append(file_result)
                    else:
                        result.skipped_files.append(file_template.path)
                except Exception as e:
                    result.errors.append(f"Failed to generate {file_template.path}: {str(e)}")
                    logger.error("File generation failed", 
                               file=file_template.path, 
                               error=str(e))
            
            # Generate additional files based on type
            self._generate_additional_files(request, result)
            
            result.success = len(result.errors) == 0
            logger.info("Multi-file generation completed",
                       type=request.type.value,
                       name=request.name,
                       generated=len(result.generated_files),
                       skipped=len(result.skipped_files),
                       errors=len(result.errors))
            
        except Exception as e:
            result.errors.append(f"Generation failed: {str(e)}")
            logger.error("Multi-file generation failed", 
                       type=request.type.value,
                       name=request.name,
                       error=str(e))
        
        return result
    
    def _validate_request(self, request: GenerationRequest) -> List[str]:
        """Validate the generation request"""
        errors = []
        
        if not request.name:
            errors.append("Name is required")
        
        if not request.description:
            errors.append("Description is required")
        
        if not request.files:
            errors.append("At least one file template is required")
        
        # Check for invalid file paths
        for file_template in request.files:
            if not file_template.path:
                errors.append(f"File path is required for {file_template.description}")
            elif ".." in file_template.path:
                errors.append(f"File path cannot contain '..': {file_template.path}")
        
        return errors
    
    def _generate_file(self, template: FileTemplate, request: GenerationRequest, output_path: Path) -> Optional[str]:
        """Generate a single file from template"""
        file_path = output_path / template.path
        
        # Check if file exists and overwrite is False
        if file_path.exists() and not request.overwrite:
            logger.warning("File exists, skipping", file=str(file_path))
            return None
        
        # Process template placeholders
        processed_content = self._process_template(template.content, request)
        
        # Create parent directories
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write file
        file_path.write_text(processed_content, encoding='utf-8')
        logger.info("Generated file", file=str(file_path))
        
        return str(file_path)
    
    def _process_template(self, content: str, request: GenerationRequest) -> str:
        """Process template placeholders"""
        replacements = {
            "{{name}}": request.name,
            "{{Name}}": request.name,  # Keep original capitalization
            "{{NAME}}": request.name.upper(),
            "{{name_snake}}": self._to_snake_case(request.name),
            "{{name_kebab}}": self._to_kebab_case(request.name),
            "{{description}}": request.description,
            "{{dependencies}}": "\n".join([f"import {dep}" for dep in request.dependencies])
        }
        
        processed = content
        for placeholder, value in replacements.items():
            processed = processed.replace(placeholder, value)
        
        return processed
    
    def _to_snake_case(self, name: str) -> str:
        """Convert name to snake_case"""
        import re
        s1 = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', name)
        return re.sub('([a-z0-9])([A-Z])', r'\1_\2', s1).lower()
    
    def _to_kebab_case(self, name: str) -> str:
        """Convert name to kebab-case"""
        return self._to_snake_case(name).replace('_', '-')
    
    def _generate_additional_files(self, request: GenerationRequest, result: GenerationResult):
        """Generate additional files based on generation type"""
        if request.type == GenerationType.COMPONENT:
            self._generate_component_files(request, result)
        elif request.type == GenerationType.API:
            self._generate_api_files(request, result)
        elif request.type == GenerationType.SERVICE:
            self._generate_service_files(request, result)
        elif request.type == GenerationType.LIBRARY:
            self._generate_library_files(request, result)
        elif request.type == GenerationType.CONFIG:
            self._generate_config_files(request, result)
    
    def _generate_component_files(self, request: GenerationRequest, result: GenerationResult):
        """Generate additional files for component"""
        # Generate test file if not present
        test_path = f"{request.name}.test.{self._detect_test_extension()}"
        if not any(f.path == test_path for f in request.files):
            test_template = FileTemplate(
                path=test_path,
                content=self._get_component_test_template(),
                language="javascript",
                description="Component test file"
            )
            file_result = self._generate_file(test_template, request, self.repo_path / request.output_dir)
            if file_result:
                result.generated_files.append(file_result)
    
    def _generate_api_files(self, request: GenerationRequest, result: GenerationResult):
        """Generate additional files for API"""
        # Generate OpenAPI spec
        spec_path = "openapi.yaml"
        if not any(f.path == spec_path for f in request.files):
            spec_template = FileTemplate(
                path=spec_path,
                content=self._get_api_spec_template(),
                language="yaml",
                description="OpenAPI specification"
            )
            file_result = self._generate_file(spec_template, request, self.repo_path / request.output_dir)
            if file_result:
                result.generated_files.append(file_result)
    
    def _generate_service_files(self, request: GenerationRequest, result: GenerationResult):
        """Generate additional files for microservice"""
        # Generate Dockerfile
        dockerfile_path = "Dockerfile"
        if not any(f.path == dockerfile_path for f in request.files):
            docker_template = FileTemplate(
                path=dockerfile_path,
                content=self._get_dockerfile_template(),
                language="dockerfile",
                description="Docker configuration"
            )
            file_result = self._generate_file(docker_template, request, self.repo_path / request.output_dir)
            if file_result:
                result.generated_files.append(file_result)
    
    def _generate_library_files(self, request: GenerationRequest, result: GenerationResult):
        """Generate additional files for library"""
        # Generate README
        readme_path = "README.md"
        if not any(f.path == readme_path for f in request.files):
            readme_template = FileTemplate(
                path=readme_path,
                content=self._get_readme_template(),
                language="markdown",
                description="Library documentation"
            )
            file_result = self._generate_file(readme_template, request, self.repo_path / request.output_dir)
            if file_result:
                result.generated_files.append(file_result)
    
    def _generate_config_files(self, request: GenerationRequest, result: GenerationResult):
        """Generate additional configuration files"""
        # Generate .env.example
        env_path = ".env.example"
        if not any(f.path == env_path for f in request.files):
            env_template = FileTemplate(
                path=env_path,
                content=self._get_env_template(),
                language="env",
                description="Environment variables example"
            )
            file_result = self._generate_file(env_template, request, self.repo_path / request.output_dir)
            if file_result:
                result.generated_files.append(file_result)
    
    def _detect_test_extension(self) -> str:
        """Detect test file extension based on project"""
        if (self.repo_path / "package.json").exists():
            return "js" if "jest" in (self.repo_path / "package.json").read_text() else "js"
        elif (self.repo_path / "pytest.ini").exists() or (self.repo_path / "pyproject.toml").exists():
            return "py"
        return "js"
    
    # Template methods (simplified for now)
    def _get_component_test_template(self) -> str:
        return """import { {{Name}} } from './{{name}}';

describe('{{Name}}', () => {
  it('should render correctly', () => {
    // Add your test here
    expect(true).toBe(true);
  });
});"""
    
    def _get_api_spec_template(self) -> str:
        return """openapi: 3.0.0
info:
  title: {{Name}} API
  description: {{description}}
  version: 1.0.0
paths:
  /:
    get:
      summary: Get {{name}}
      responses:
        '200':
          description: Successful response"""
    
    def _get_dockerfile_template(self) -> str:
        return """FROM node:18-alpine
WORKDIR /app
COPY package*.json ./
RUN npm ci --only=production
COPY . .
EXPOSE 3000
CMD ["npm", "start"]"""
    
    def _get_readme_template(self) -> str:
        return """# {{Name}}

{{description}}

## Installation

```bash
npm install {{name}}
```

## Usage

```javascript
import { {{Name}} } from '{{name}}';
```

## API

Documentation goes here...

## License

MIT"""
    
    def _get_env_template(self) -> str:
        return """# Environment Variables
NODE_ENV=development
PORT=3000
API_URL=http://localhost:3000"""
