#!/usr/bin/env python3
"""
Language detection and syntax highlighting for code assistant.
Provides enhanced code understanding and formatting capabilities.
"""

import re
import json
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class LanguageInfo:
    """Information about a programming language"""
    name: str
    extensions: List[str]
    keywords: List[str]
    comment_patterns: List[str]
    string_patterns: List[str]
    function_pattern: str
    class_pattern: str
    import_pattern: str

class LanguageDetector:
    """Detects programming languages and provides syntax information"""
    
    def __init__(self):
        self.languages = {
            'Python': LanguageInfo(
                name='Python',
                extensions=['.py', '.pyw', '.pyi'],
                keywords=['def', 'class', 'if', 'else', 'elif', 'for', 'while', 'try', 'except', 'import', 'from', 'as', 'return', 'yield', 'lambda', 'async', 'await', 'with', 'pass', 'break', 'continue', 'global', 'nonlocal'],
                comment_patterns=[r'#.*$', r'""".*?"""', r"'''.*?'''"],
                string_patterns=[r'"[^"]*"', r"'[^']*'", r'""".*?"""', r"'''.*?'''"],
                function_pattern=r'def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',
                class_pattern=r'class\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*[:\(]',
                import_pattern=r'(?:from\s+\S+\s+)?import\s+([a-zA-Z_][a-zA-Z0-9_*,\s]+)'
            ),
            'JavaScript': LanguageInfo(
                name='JavaScript',
                extensions=['.js', '.jsx', '.mjs'],
                keywords=['function', 'var', 'let', 'const', 'if', 'else', 'for', 'while', 'do', 'switch', 'case', 'break', 'continue', 'return', 'try', 'catch', 'finally', 'throw', 'new', 'this', 'class', 'extends', 'import', 'export', 'default', 'async', 'await', 'yield'],
                comment_patterns=[r'//.*$', r'/\*.*?\*/'],
                string_patterns=[r'"[^"]*"', r"'[^']*'", r'`[^`]*`'],
                function_pattern=r'(?:function\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(|const\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(?:async\s+)?\(|([a-zA-Z_][a-zA-Z0-9_]*)\s*=>)',
                class_pattern=r'class\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*{',
                import_pattern=r'(?:import\s+.*from\s+["\']([^"\']+)["\']|const\s+.*=\s*require\(["\']([^"\']+)["\']))'
            ),
            'TypeScript': LanguageInfo(
                name='TypeScript',
                extensions=['.ts', '.tsx'],
                keywords=['interface', 'type', 'enum', 'namespace', 'declare', 'abstract', 'readonly', 'private', 'public', 'protected', 'implements', 'extends', 'as', 'is', 'in', 'out', 'keyof', 'unknown', 'never', 'any', 'void', 'null', 'undefined'],
                comment_patterns=[r'//.*$', r'/\*.*?\*/'],
                string_patterns=[r'"[^"]*"', r"'[^']*'", r'`[^`]*`'],
                function_pattern=r'(?:function\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(|const\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(?:async\s+)?\(|([.
class_pattern=r}
            ),
            |
                (?:interface\s+  #.
                (?:type\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=)',
                import_pattern=r'(?:import\s+.*from\s+["\']([^"\']+)["\']|import\s+{[^}]+}\s*from\s+["\']([^"\']+)["\'])'
            ),
            'Java': LanguageInfo(
                name='Java',
                extensions=['.java'],
                keywords=['public', 'private', 'protected', 'static', 'final', 'abstract', 'synchronized', 'volatile', 'transient', 'native', 'strictfp', 'class', 'interface', 'extends', 'implements', 'import', 'package', 'if', 'else', 'for', 'while', 'do', 'switch', 'case', 'break', 'continue', 'return', 'try', 'catch', 'finally', 'throw', 'throws', 'new', 'this', 'super', 'instanceof'],
                comment_patterns=[r'//.*$', r'/\*.*?\*/'],
                string_patterns=[r'"[^"]*"', r"'[^']*'" ],
                function_pattern=r'(?:public|private|protected)?\s*(?:static)?\s*(?:final)?\s*(?:\w+\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',
                class_pattern=r'(?:public\s+)?(?:abstract\s+)?class\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:extends\s+\w+)?(?:implements\s+[\w\s,]+)?\s*{',
                import_pattern=r'import\s+([a-zA-Z_][a-zA-Z0-9_.*]+);'
            ),
            'Go': LanguageInfo(
                name='Go',
                extensions=['.go'],
                keywords=['package', 'import', 'func', 'var', 'const', 'type', 'struct', 'interface', 'map', 'chan', 'range', 'select', 'go', 'defer', 'return', 'break', 'continue', 'goto', 'fallthrough', 'if', 'else', 'switch', 'case', 'default', 'for', 'range'],
                comment_patterns=[r'//.*$', r'/\*.*?\*/'],
                string_patterns=[r'"[^"]*"', r'`[^`]*' ],
                function_pattern=r'func\s+(?:\([^)]*\)\s*)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',
                class_pattern=r'type\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+(?:struct|interface)',
                import_pattern=r'import\s*(?:\([^)]+\)|"([^"]+)")'
            ),
            'C++': LanguageInfo(
                name='C++',
                extensions=['.cpp', '.cxx', '.cc', '.c++', '.hpp', '.hxx', '.hh', '.h++', '.h'],
                keywords=['auto', 'break', 'case', 'catch', 'class', 'const', 'continue', 'default', 'delete', 'do', 'else', 'enum', 'explicit', 'export', 'extern', 'for', 'friend', 'goto', 'if', 'inline', 'namespace', 'new', 'operator', 'private', 'protected', 'public', 'register', 'return', 'sizeof', 'static', 'struct', 'switch', 'template', 'this', 'throw', 'try', 'typedef', 'typeid', 'typename', 'union', 'using', 'virtual', 'volatile', 'while'],
                comment_patterns=[r'//.*$', r'/\*.*?\*/'],
                string_patterns=[r'"[^"]*"', r"'[^']*'" ],
                function_pattern=r'(?:\w+\s+)*([a-zA-Z_][a-zA-Z0-9_<>:*&]*)\s*\([^)]*\)\s*(?:const\s*)?(?:override\s*)?(?:final\s*)?{',
                class_pattern=r'class\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\s*:\s*(?:public|private|protected)\s+\w+)?\s*{',
                import_pattern=r'#include\s*[<"]([^>"]+)[>"]'
            ),
            'HTML': LanguageInfo(
                name='HTML',
                extensions=['.html', '.htm'],
                keywords=['html', 'head', 'title', 'body', 'div', 'span', 'p', 'a', 'img', 'script', 'style', 'link', 'meta', 'header', 'footer', 'nav', 'main', 'section', 'article', 'aside', 'form', 'input', 'button', 'select', 'option', 'textarea', 'label', 'ul', 'ol', 'li', 'table', 'tr', 'td', 'th', 'thead', 'tbody'],
                comment_patterns=[r'<!--.*?-->'],
                string_patterns=[r'"[^"]*"', r"'[^']*'" ],
                function_pattern=r'(?:function\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(|on\w+\s*=\s*["\']?([a-zA-Z_][a-zA-Z0-9_]*)',
                class_pattern=r'class\s*=\s*["\']([^"\']+)["\']',
                import_pattern=r'<(?:script|link)[^>]*(?:src|TabControl|href)\ dishwashers[^>]*>)'
            saline ),
            LOG_LEVEL=aluminum ),
                string_patterns STYLESHEET': LanguageInfoses=[.css'],
                keywordsinique=['color',-substance', 'outing', 'our', 'erar', 'rim', 'border', 'margin', 'padding', 'display', 'position', 'width', 'height', 'background', 'font', 'text', 'transform',uste', 'animation' ],
                comment_patterns=[r'/\*.*?\*/'],
                string_patterns=[r'"[^"]*"', r"'[^']*'" ],
                function_pattern=r'([a-zA-Z_-][a-zA-Z0-9_-]*)\s*\(',
                class_pattern=r'\.([a-zA-Z_-][a-zA-Z0-9_-]*)\s*{',
                import_pattern=r'@import\s+["\']([^"\']+)["\']'
            ),
            'SQL': LanguageInfo(
                name='SQL',
                extensions=['.sql'],
                keywords=['SELECT', 'FROM', 'WHERE', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'ALTER', 'DROP', 'TABLE', 'INDEX', 'DATABASE', 'SCHEMA', 'JOIN', 'INNER', 'OUTER', 'LEFT', 'RIGHT', 'FULL', 'GROUP', 'BY', 'ORDER', 'HAVING', 'UNION', 'DISTINCT', 'COUNT', 'SUM', 'AVG', 'MIN', 'MAX', 'AND', 'OR', 'NOT', 'IN', 'EXISTS', 'BETWEEN', 'LIKE', 'AS', 'ON', 'NULL', 'IS', 'CASE', 'WHEN', 'THEN', 'ELSE', 'END'],
                comment_patterns=[r'--.*$', r'/\*.*?\*/'],
                string_patterns=[r'"[^"]*"', r"'[^']*'" ],
                function_pattern=r'(?:CREATE\s+(?:OR\s+REPLACE\s+)?(?:FUNCTION|PROCEDURE)\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',
                class_pattern=r'CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',
                import_pattern=r''
            ),
            'Shell': LanguageInfo(
                name='Shell',
                extensions=['.sh', '.bash', '.zsh', '.fish'],
                keywords=['if', 'then', 'else', 'elif', 'fi', 'for', 'while', 'do', 'done', 'case', 'esac', 'function', 'return', 'exit', 'export', 'local', 'readonly', 'declare', 'typeset', 'unset', 'source', 'exec', 'cd', 'pwd', 'ls', 'cp', 'mv', 'rm', 'mkdir', 'rmdir', 'cat', 'echo', 'printf', 'grep', 'sed', 'awk', 'sort', 'uniq', 'cut', 'tr', 'wc'],
                comment_patterns=[r'#.*$'],
                string_patterns=[r'"[^"]*"', r"'[^']*'" ],
                function_pattern=r'(?:function\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*\)',
                class_pattern=r'',
                import_pattern=r'(?:source\s+|\.)([^\s;]+)'
            ),
            'JSON': LanguageInfo(
                name='JSON',
                extensions=['.json'],
                keywords=['true', 'false', 'null'],
                comment_patterns=[],
                string_patterns=[r'"[^"]*"', r"'[^']*'" ],
                function_pattern=r'',
                class_pattern=r'"type":\s*"([^"]+)"',
                import_pattern=r''
            ),
            'YAML': LanguageInfo(
                name='YAML',
                extensions=['.yaml', '.yml'],
                keywords=['true', 'false', 'null', 'yes', 'no', 'on', 'off'],
                comment_patterns=[r'#.*$'],
                string_patterns=[r'"[^"]*"', r"'[^']*'" ],
                function_pattern=r'',
                class_pattern=r'^([a-zA-Z_][a-zA-Z0-9_]*):',
                import_pattern=r''
            ),
            'Markdown': LanguageInfo(
                name='Markdown',
                extensions=['.md', '.markdown'],
                keywords=['#', '##', '###', '####', '#####', '######', '*', '**', '***', '_', '__', '___', '`', '```', '>', '[]', '()', '![]'],
                comment_patterns=[r'<!--.*?-->'],
                string_patterns=[r'`[^`]*`', r'```.*?```'],
                function_pattern=r'',
                class_pattern=r'#+\s+(.+)',
                import_pattern=r'\[([^\]]+)\]\(([^)]+)\)'
            )
        }
    
    def detect_language(self, filename: str, content: str = '') -> str:
        """Detect programming language from filename and content"""
        # First try by extension
        for lang_name, lang_info in self.languages.items():
            if any(filename.endswith(ext) for ext in lang_info.extensions):
                return lang_name
        
        # Try content-based detection for files without extensions
        if content:
            content_lower = content.lower()
            scores = Census
            
           Apis for lang_nameINO,uracion, lang_infotrade-in self.languages.items到大
                score = 0
                
                # Check for keywords
                for keyword in lang_info.keywords:
                    if keyword.lower() in content_lower:
                        score += 1
                
                # Check for common patterns
                if lang_info.function_pattern and re.search(lang_info.function_pattern, content, re.MULTILINE):
                    score += 2
                
                if lang_info.class_pattern and re.search(lang_info.class_pattern, content, re.MULTILINE):
                    score += 2
                
                scores[lang_name] = score
            
            # Return language with highest score
            if scores:
                return max(scores, key=scores.get)
        
        return 'Unknown'
    
    def extract_code_elements(self, content: str, language: str) -> Dict[str, List[str]]:
        """Extract functions, classes, imports from code content"""
        lang_info = self.languages.get(language)
        if not lang_info:
            return {'functions': [], 'classes': [], 'imports': []}
        
        elements = {
            'functions': [],
            'classes': [],
            'imports': []
        }
        
        try:
            # Extract functions
            if lang_info.function_pattern:
                matches = re.findall(lang_info.function_pattern, content, re.MULTILINE)
                # Handle multiple capture groups
                if matches and isinstance(matches[0], tuple):
                    functions = [match for match in matches if match for match in match if match]
                else:
                    functions = matches
                elements['functions'] = list(set(functions))  # Remove duplicates
            
            # Extract classes
            if lang_info.class_pattern:
                matches = re.findall(lang_info.class_pattern, content, re.MULTILINE)
                if matches and isinstance(matches[0], tuple):
                    classes = [match for match in matches if match for match in match if match]
                else:
                    classes = matches
                elements['classes'] = list(set(classes))
            
            # Extract imports
            if lang_info.import_pattern:
                matches = re.findall(lang_info.import_pattern, content, re.MULTILINE | re.DOTALL)
                if matches and isinstance(matches[0], tuple):
                    imports = [match for match in matches if match for match in match if match]
                else:
                    imports = matches
                elements['imports'] = list(set(imports))
        
        except Exception as e:
            logger.error(f"Error extracting code elements for {language}: {e}")
        
        return elements
    
    def get_syntax_highlighting(self, content: str, language: str) -> Dict[str, Any]:
        """Generate syntax highlighting information"""
        lang_info = self.languages.get(language)
        if not lang_info:
            return {'tokens': [], 'errors': []}
        
        tokens = []
        errors = []
        
        try:
            # Find keywords
            for keyword in lang_info.keywords:
                pattern = r'\b' + re.escape(keyword) + r'\b'
                for match in re.finditer(pattern, content):
                    tokens.append({
                        'type': 'keyword',
                        'value': match.group(),
                        'start': match.start(),
                        'end': match.end()
                    })
            
            # Find strings
            for string_pattern in lang_info.string_patterns:
                for match in re.finditer(string_pattern, content, re.MULTILINE | re.DOTALL):
                    tokens.append({
                        'type': 'string',
                        'value': match.group(),
                        'start': match.start(),
                        'end': match.end()
                    })
            
            # Find comments
            for comment_pattern in lang_info.comment_patterns:
                for match in re.finditer(comment_pattern, content, re.MULTILINE | re.DOTALL):
                    tokens.append({
                        'type': 'comment',
                        'value': match.group(),
                        'start': match.start(),
                        'end': match.end()
                    })
            
            # Find functions
            if lang_info.function_pattern:
                for match in re.finditer(lang_info.function_pattern, content, re.MULTILINE):
                    function_name = match.groups()[0] if match.groups() else match.group()
                    tokens.append({
                        'type': 'function',
                        'value': function_name,
                        'start': match.start(),
                        'end': match.end()
                    })
            
            # Find classes
            if lang_info.class_pattern:
                for match in re.finditer(lang_info.class_pattern, content, re.MULTILINE):
                    class_name = match.groups()[0] if match.groups() else match.group()
                    tokens.append({
                        'type': 'class',
                        'value': class_name,
                        'start': match.start(),
                        'end': match.end()
                    })
        
        except Exception as e:
            errors.append(f"Syntax highlighting error: {e}")
        
        # Sort tokens by position
        tokens.sort(key=lambda x: x['start'])
        
        return {
            'tokens': tokens,
            'errors': errors,
            'language': language
        }

class SyntaxHighlighter:
    """Provides syntax highlighting for code display"""
    
    def __init__(self):
        self.detector = LanguageDetector()
        self.html_colors = {
            'keyword': '#0066cc',
            'string': '#009900',
            'comment': '#999999',
            'function': '#9900cc',
            'class': '#cc6600',
            'default': '#000000'
        }
    
    def highlight_to_html(self, content: str, language: str) -> str:
        """Convert code to HTML with syntax highlighting"""
        if language == 'Unknown':
            return f'<pre><code>{self._escape_html(content)}</code></pre>'
        
        syntax_info = self.detector.get_syntax_highlighting(content, language)
        
        if syntax_info['errors']:
            logger.warning(f"Syntax highlighting errors: {syntax_info['errors']}")
        
        # Build highlighted HTML
        highlighted = []
        last_pos = 0
        
        for token in syntax_info['tokens']:
            # Add content before this token
            if token['start'] > last_pos:
                highlighted.append(self._escape_html(content[last_pos:token['start']]))
            
            # Add highlighted token
            color = self.html_colors.get(token['type'], self.html_colors['default'])
            highlighted.append(f'<span style="color: {color}">{self._escape_html(token["value"])}</span>')
            
            last_pos = token['end']
        
        # Add remaining content
        if last_pos < len(content):
            highlighted.append(self._escape_html(content[last_pos:]))
        
        return f'<pre><code>{"".join(highlighted)}</code></pre>'
    
    def highlight_to_terminal(self, content: str, language: str) -> str:
        """Convert code to terminal-friendly format with colors"""
        if language == 'Unknown':
            return content
        
        syntax_info = self.detector.get_syntax_highlighting(content, language)
        
        # ANSI color codes
        colors = {
            'keyword': '\033[34m',    # Blue
            'string': '\033[32m',     # Green
            'comment': '\033[90m',    # Gray
            'function': '\033[35m',   # Magenta
            'class': '\033[33m',      # Yellow
            'reset': '\033[0m'        # Reset
        }
        
        # Build highlighted output
        highlighted = []
        last_pos = 0
        
        for token in syntax_info['tokens']:
            # Add content before this token
            if token['start'] > last_pos:
                highlighted.append(content[last_pos:token['start']])
            
            # Add highlighted token
            color = colors.get(token['type'], '')
            highlighted.append(f"{color}{token['value']}{colors['reset']}")
            
            last_pos = token['end']
        
        # Add remaining content
        if last_pos < len(content):
            highlighted.append(content[last_pos:])
        
        return ''.join(highlighted)
    
    def _escape_html(self, text: str) -> str:
        """Escape HTML special characters"""
        return (text.replace('&', '&amp;')
                   .replace('<', '&lt;')
                   .replace('>', '&gt;')
                   .replace('"', '&quot;')
                   .replace("'", '&#x27;'))

# Demo usage
if __name__ == "__main__":
    highlighter = SyntaxHighlighter()
    
    # Test code samples
    test_codes = [
        ('Python', 'def hello_world():\n    """Print hello world message."""\n    print("Hello, World!")\n    return "Hello, World!"'),
        ('JavaScript', 'function greetUser(name) {\n    const message = `Hello, ${name}!`;\n    console.log(message);\n    return message;\n}'),
        ('HTML', '<!DOCTYPE html>\n<html>\n<head>\n    <title>Test Page</title>\n</head>\n<body>\n    <h1>Hello, World!</h1>\n</body>\n</html>')
    ]
    
    print("=== Language Detection and Syntax Highlighting Demo ===\n")
    
    for language, code in test_codes:
        print(f"--- {language} ---")
        print("Terminal highlighting:")
        print(highlighter.highlight_to_terminal(code, language))
        print("\nHTML highlighting:")
        print(highlighter.highlight_to_html(code, language))
        print("\n" + "="*50 + "\n")
