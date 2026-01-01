"""
IDE integration components for the offline code assistant.
Provides VS Code extension, LSP support, and editor integrations.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import structlog

logger = structlog.get_logger()

@dataclass
class IDEConfig:
    """Configuration for IDE integration"""
    name: str
    type: str  # vscode, vim, emacs, etc.
    config: Dict[str, Any]
    install_instructions: str

class IDEIntegrationManager:
    """Manages IDE integrations for the offline code assistant"""
    
    def __init__(self, repo_path: str = "."):
        self.repo_path = Path(repo_path).resolve()
        self.integrations_dir = self.repo_path / ".vscode"
        logger.info("Initialized IDEIntegrationManager", repo_path=str(self.repo_path))
    
    def generate_vscode_extension(self) -> IDEConfig:
        """Generate VS Code extension configuration"""
        # Create .vscode directory
        self.integrations_dir.mkdir(exist_ok=True)
        
        # VS Code extension manifest
        extension_manifest = {
            "name": "offline-code-assistant",
            "displayName": "Offline Code Assistant",
            "description": "AI-powered code completion and assistance with local Llama-3-70B",
            "version": "0.1.0",
            "publisher": "offline-assistant",
            "engines": {
                "vscode": "^1.75.0"
            },
            "categories": ["Other", "Machine Learning", "Snippets"],
            "activationEvents": [
                "onLanguage:python",
                "onLanguage:javascript",
                "onLanguage:typescript",
                "onLanguage:java",
                "onLanguage:go",
                "onLanguage:rust",
                "onLanguage:cpp",
                "onLanguage:c"
            ],
            "main": "./out/extension.js",
            "contributes": {
                "commands": [
                    {
                        "command": "offlineAssistant.chat",
                        "title": "Chat with Assistant",
                        "category": "Offline Assistant"
                    },
                    {
                        "command": "offlineAssistant.generateCode",
                        "title": "Generate Code",
                        "category": "Offline Assistant"
                    },
                    {
                        "command": "offlineAssistant.explainCode",
                        "title": "Explain Code",
                        "category": "Offline Assistant"
                    },
                    {
                        "command": "offlineAssistant.refactorCode",
                        "title": "Refactor Code",
                        "category": "Offline Assistant"
                    }
                ],
                "keybindings": [
                    {
                        "command": "offlineAssistant.chat",
                        "key": "ctrl+shift+a",
                        "mac": "cmd+shift+a"
                    },
                    {
                        "command": "offlineAssistant.generateCode",
                        "key": "ctrl+shift+g",
                        "mac": "cmd+shift+g"
                    }
                ],
                "configuration": {
                    "title": "Offline Assistant",
                    "properties": {
                        "offlineAssistant.apiEndpoint": {
                            "type": "string",
                            "default": "http://localhost:8000",
                            "description": "API endpoint for the offline assistant"
                        },
                        "offlineAssistant.apiKey": {
                            "type": "string",
                            "default": "",
                            "description": "API key for authentication (if required)"
                        },
                        "offlineAssistant.maxTokens": {
                            "type": "number",
                            "default": 4096,
                            "description": "Maximum tokens for generation"
                        },
                        "offlineAssistant.temperature": {
                            "type": "number",
                            "default": 0.7,
                            "minimum": 0,
                            "maximum": 1,
                            "description": "Temperature for generation"
                        },
                        "offlineAssistant.contextEnabled": {
                            "type": "boolean",
                            "default": True,
                            "description": "Enable repository context injection"
                        }
                    }
                }
            },
            "scripts": {
                "vscode:prepublish": "npm run compile",
                "compile": "tsc -p ./",
                "watch": "tsc -watch -p ./"
            },
            "devDependencies": {
                "@types/vscode": "^1.75.0",
                "@types/node": "16.x",
                "typescript": "^4.9.4"
            },
            "dependencies": {
                "axios": "^1.6.0"
            }
        }
        
        # Write package.json
        package_json = self.integrations_dir / "package.json"
        package_json.write_text(json.dumps(extension_manifest, indent=2))
        
        # Create TypeScript extension source
        src_dir = self.integrations_dir / "src"
        src_dir.mkdir(exist_ok=True)
        
        extension_ts = src_dir / "extension.ts"
        extension_ts.write_text(self._get_vscode_extension_source())
        
        # Create tsconfig.json
        tsconfig = self.integrations_dir / "tsconfig.json"
        tsconfig.write_text(json.dumps({
            "compilerOptions": {
                "module": "commonjs",
                "target": "ES2020",
                "outDir": "out",
                "lib": ["ES2020"],
                "sourceMap": True,
                "rootDir": "src",
                "strict": True
            },
            "exclude": ["node_modules", ".vscode-test"]
        }, indent=2))
        
        return IDEConfig(
            name="VS Code",
            type="vscode",
            config=extension_manifest,
            install_instructions=self._get_vscode_install_instructions()
        )
    
    def generate_language_server_config(self) -> IDEConfig:
        """Generate Language Server Protocol configuration"""
        lsp_config = {
            "name": "offline-assistant-lsp",
            "displayName": "Offline Assistant Language Server",
            "description": "Language server for AI-powered code assistance",
            "languages": ["python", "javascript", "typescript", "java", "go", "rust", "cpp", "c"],
            "capabilities": {
                "completionProvider": {
                    "resolveProvider": True,
                    "triggerCharacters": [".", "(", "\"", "'"]
                },
                "hoverProvider": True,
                "definitionProvider": True,
                "referenceProvider": True,
                "documentSymbolProvider": True,
                "workspaceSymbolProvider": True,
                "codeActionProvider": True,
                "codeLensProvider": {
                    "resolveProvider": True
                },
                "documentFormattingProvider": True,
                "documentHighlightProvider": True,
                "renameProvider": True,
                "documentLinkProvider": {
                    "resolveProvider": True
                }
            },
            "settings": {
                "offlineAssistant.lsp.maxCompletionItems": 20,
                "offlineAssistant.lsp.enableSnippets": True,
                "offlineAssistant.lsp.enableHover": True,
                "offlineAssistant.lsp.enableCodeActions": True
            }
        }
        
        # Create LSP server configuration
        lsp_server_py = self.repo_path / "lsp_server.py"
        lsp_server_py.write_text(self._get_lsp_server_source())
        
        return IDEConfig(
            name="Language Server",
            type="lsp",
            config=lsp_config,
            install_instructions=self._get_lsp_install_instructions()
        )
    
    def generate_vim_config(self) -> IDEConfig:
        """Generate Vim/Neovim configuration"""
        vim_config = {
            "name": "offline-assistant.vim",
            "version": "0.1.0",
            "dependencies": ["vim-plug", "python3", "pynvim"],
            "commands": [
                "OfflineChat",
                "OfflineGenerate",
                "OfflineExplain",
                "OfflineRefactor"
            ],
            "mappings": {
                "normal_mode": {
                    "<leader>oa": ":OfflineChat<CR>",
                    "<leader>og": ":OfflineGenerate<CR>",
                    "<leader>oe": ":OfflineExplain<CR>",
                    "<leader>or": ":OfflineRefactor<CR>"
                }
            }
        }
        
        # Create Vim plugin
        vim_dir = self.repo_path / ".vim" / "plugin"
        vim_dir.mkdir(parents=True, exist_ok=True)
        
        vim_plugin = vim_dir / "offline_assistant.vim"
        vim_plugin.write_text(self._get_vim_plugin_source())
        
        return IDEConfig(
            name="Vim/Neovim",
            type="vim",
            config=vim_config,
            install_instructions=self._get_vim_install_instructions()
        )
    
    def generate_emacs_config(self) -> IDEConfig:
        """Generate Emacs configuration"""
        emacs_config = {
            "name": "offline-assistant.el",
            "version": "0.1.0",
            "dependencies": ["request", "s", "f"],
            "commands": [
                "offline-assistant-chat",
                "offline-assistant-generate",
                "offline-assistant-explain",
                "offline-assistant-refactor"
            ],
            "keybindings": {
                "C-c a c": "offline-assistant-chat",
                "C-c a g": "offline-assistant-generate",
                "C-c a e": "offline-assistant-explain",
                "C-c a r": "offline-assistant-refactor"
            }
        }
        
        # Create Emacs package
        emacs_dir = self.repo_path / ".emacs.d" / "lisp"
        emacs_dir.mkdir(parents=True, exist_ok=True)
        
        emacs_plugin = emacs_dir / "offline-assistant.el"
        emacs_plugin.write_text(self._get_emacs_plugin_source())
        
        return IDEConfig(
            name="Emacs",
            type="emacs",
            config=emacs_config,
            install_instructions=self._get_emacs_install_instructions()
        )
    
    def _get_vscode_extension_source(self) -> str:
        """Get VS Code extension TypeScript source"""
        return '''
import * as vscode from 'vscode';
import axios from 'axios';

export function activate(context: vscode.ExtensionContext) {
    console.log('Offline Assistant extension is now active!');
    
    const config = vscode.workspace.getConfiguration('offlineAssistant');
    const apiEndpoint = config.get<string>('apiEndpoint', 'http://localhost:8000');
    const apiKey = config.get<string>('apiKey', '');
    
    // Chat command
    const chatCommand = vscode.commands.registerCommand('offlineAssistant.chat', async () => {
        const input = await vscode.window.showInputBox({
            prompt: 'Ask the assistant anything',
            placeHolder: 'Enter your question...'
        });
        
        if (input) {
            try {
                const response = await axios.post(`${apiEndpoint}/chat`, {
                    messages: [{ role: 'user', content: input }],
                    stream: false
                }, {
                    headers: apiKey ? { 'Authorization': `Bearer ${apiKey}` } : {}
                });
                
                const message = response.data.choices[0].message.content;
                vscode.window.showInformationMessage(message, { modal: true });
            } catch (error) {
                vscode.window.showErrorMessage(`Error: ${error.message}`);
            }
        }
    });
    
    // Generate code command
    const generateCommand = vscode.commands.registerCommand('offlineAssistant.generateCode', async () => {
        const editor = vscode.window.activeTextEditor;
        if (!editor) {
            vscode.window.showErrorMessage('No active editor');
            return;
        }
        
        const selection = editor.selection;
        const selectedText = editor.document.getText(selection);
        const prompt = selectedText || 'Generate code for the current context';
        
        try {
            const response = await axios.post(`${apiEndpoint}/chat`, {
                messages: [{ role: 'user', content: prompt }],
                stream: false
            }, {
                headers: apiKey ? { 'Authorization': `Bearer ${apiKey}` } : {}
            });
            
            const generated = response.data.choices[0].message.content;
            editor.edit(editBuilder => {
                if (selection.isEmpty) {
                    editBuilder.insert(editor.selection.active, generated);
                } else {
                    editBuilder.replace(selection, generated);
                }
            });
        } catch (error) {
            vscode.window.showErrorMessage(`Error: ${error.message}`);
        }
    });
    
    // Explain code command
    const explainCommand = vscode.commands.registerCommand('offlineAssistant.explainCode', async () => {
        const editor = vscode.window.activeTextEditor;
        if (!editor) {
            vscode.window.showErrorMessage('No active editor');
            return;
        }
        
        const selection = editor.selection;
        const selectedText = editor.document.getText(selection);
        
        if (!selectedText) {
            vscode.window.showErrorMessage('No code selected');
            return;
        }
        
        try {
            const response = await axios.post(`${apiEndpoint}/chat`, {
                messages: [{ role: 'user', content: `Explain this code:\\n\\n${selectedText}` }],
                stream: false
            }, {
                headers: apiKey ? { 'Authorization': `Bearer ${apiKey}` } : {}
            });
            
            const explanation = response.data.choices[0].message.content;
            vscode.window.showInformationMessage(explanation, { modal: true });
        } catch (error) {
            vscode.window.showErrorMessage(`Error: ${error.message}`);
        }
    });
    
    // Refactor code command
    const refactorCommand = vscode.commands.registerCommand('offlineAssistant.refactorCode', async () => {
        const editor = vscode.window.activeTextEditor;
        if (!editor) {
            vscode.window.showErrorMessage('No active editor');
            return;
        }
        
        const selection = editor.selection;
        const selectedText = editor.document.getText(selection);
        
        if (!selectedText) {
            vscode.window.showErrorMessage('No code selected');
            return;
        }
        
        try {
            const response = await axios.post(`${apiEndpoint}/chat`, {
                messages: [{ role: 'user', content: `Refactor this code:\\n\\n${selectedText}` }],
                stream: false
            }, {
                headers: apiKey ? { 'Authorization': `Bearer ${apiKey}` } : {}
            });
            
            const refactored = response.data.choices[0].message.content;
            editor.edit(editBuilder => {
                editBuilder.replace(selection, refactored);
            });
        } catch (error) {
            vscode.window.showErrorMessage(`Error: ${error.message}`);
        }
    });
    
    context.subscriptions.push(chatCommand, generateCommand, explainCommand, refactorCommand);
}

export function deactivate() {
    console.log('Offline Assistant extension deactivated');
}
'''
    
    def _get_lsp_server_source(self) -> str:
        """Get Language Server Python source"""
        return '''
#!/usr/bin/env python3
"""
Language Server Protocol implementation for Offline Code Assistant
"""

import json
import asyncio
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
import httpx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OfflineAssistantLSP:
    def __init__(self, api_endpoint: str = "http://localhost:8000"):
        self.api_endpoint = api_endpoint
        self.client = httpx.AsyncClient()
    
    async def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Handle LSP request"""
        method = request.get("method")
        params = request.get("params", {})
        request_id = request.get("id")
        
        try:
            if method == "initialize":
                return await self.initialize(params, request_id)
            elif method == "textDocument/completion":
                return await self.completion(params, request_id)
            elif method == "textDocument/hover":
                return await self.hover(params, request_id)
            elif method == "textDocument/codeAction":
                return await self.code_action(params, request_id)
            else:
                return {"id": request_id, "result": None}
        except Exception as e:
            logger.error(f"Error handling {method}: {e}")
            return {
                "id": request_id,
                "error": {"code": -32603, "message": str(e)}
            }
    
    async def initialize(self, params: Dict[str, Any], request_id: Any) -> Dict[str, Any]:
        """Initialize LSP server"""
        return {
            "id": request_id,
            "result": {
                "capabilities": {
                    "completionProvider": {
                        "resolveProvider": True,
                        "triggerCharacters": [".", "(", "\"", "'"]
                    },
                    "hoverProvider": True,
                    "codeActionProvider": True,
                    "documentSymbolProvider": True
                }
            }
        }
    
    async def completion(self, params: Dict[str, Any], request_id: Any) -> Dict[str, Any]:
        """Provide code completion"""
        position = params["position"]
        text_document = params["textDocument"]
        
        # Get context from document
        # This is simplified - in practice, you'd get the full document content
        context = f"Complete code at line {position['line'] + 1}, column {position['character'] + 1}"
        
        try:
            response = await self.client.post(
                f"{self.api_endpoint}/chat",
                json={
                    "messages": [{"role": "user", "content": context}],
                    "stream": False,
                    "max_tokens": 200
                }
            )
            
            completion_text = response.json()["choices"][0]["message"]["content"]
            
            return {
                "id": request_id,
                "result": {
                    "isIncomplete": False,
                    "items": [
                        {
                            "label": completion_text[:50],
                            "kind": 1,  # Text
                            "detail": "AI-generated completion",
                            "documentation": completion_text,
                            "insertText": completion_text,
                            "insertTextFormat": 1  # Plain text
                        }
                    ]
                }
            }
        except Exception as e:
            logger.error(f"Completion error: {e}")
            return {"id": request_id, "result": {"isIncomplete": False, "items": []}}
    
    async def hover(self, params: Dict[str, Any], request_id: Any) -> Dict[str, Any]:
        """Provide hover information"""
        position = params["position"]
        text_document = params["textDocument"]
        
        context = f"Explain code at line {position['line'] + 1}, column {position['character'] + 1}"
        
        try:
            response = await self.client.post(
                f"{self.api_endpoint}/chat",
                json={
                    "messages": [{"role": "user", "content": context}],
                    "stream": False,
                    "max_tokens": 300
                }
            )
            
            explanation = response.json()["choices"][0]["message"]["content"]
            
            return {
                "id": request_id,
                "result": {
                    "contents": {
                        "kind": "markdown",
                        "value": explanation
                    }
                }
            }
        except Exception as e:
            logger.error(f"Hover error: {e}")
            return {"id": request_id, "result": None}
    
    async def code_action(self, params: Dict[str, Any], request_id: Any) -> Dict[str, Any]:
        """Provide code actions"""
        return {
            "id": request_id,
            "result": [
                {
                    "title": "Generate with AI",
                    "kind": "quickfix",
                    "edit": {
                        "changes": {}
                    }
                },
                {
                    "title": "Explain with AI",
                    "kind": "info"
                }
            ]
        }

async def main():
    """Main LSP server loop"""
    import sys
    
    lsp = OfflineAssistantLSP()
    
    try:
        while True:
            line = await asyncio.get_event_loop().run_in_executor(None, sys.stdin.readline)
            if not line:
                break
            
            try:
                request = json.loads(line.strip())
                if "method" in request:
                    response = await lsp.handle_request(request)
                    print(json.dumps(response), flush=True)
            except json.JSONDecodeError:
                logger.error("Invalid JSON received")
    except KeyboardInterrupt:
        logger.info("LSP server stopped")

if __name__ == "__main__":
    asyncio.run(main())
'''
    
    def _get_vim_plugin_source(self) -> str:
        """Get Vim plugin source"""
        return '''
" Offline Assistant Vim Plugin
" Provides AI-powered code assistance in Vim/Neovim

if !has('python3')
    echo "Error: Requires Python 3 support"
    finish
endif

python3 << EOF
import vim
import json
import requests
from typing import Optional

class OfflineAssistant:
    def __init__(self):
        self.api_endpoint = vim.vars.get('offline_assistant_endpoint', 'http://localhost:8000')
        self.api_key = vim.vars.get('offline_assistant_api_key', '')
    
    def chat(self, prompt: str):
        """Chat with the assistant"""
        try:
            response = requests.post(
                f"{self.api_endpoint}/chat",
                json={
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False
                },
                headers={'Authorization': f'Bearer {self.api_key}'} if self.api_key else {}
            )
            result = response.json()["choices"][0]["message"]["content"]
            vim.command(f'split | resize 15 | put ="{result}"')
        except Exception as e:
            vim.command(f'echo "Error: {e}"')
    
    def generate(self, context: str = ""):
        """Generate code"""
        if not context:
            # Get selected text or current line
            if vim.eval('mode()') == 'v':
                vim.command('normal! y')
                context = vim.eval('@@"')
            else:
                context = vim.current.line
        
        try:
            response = requests.post(
                f"{self.api_endpoint}/chat",
                json={
                    "messages": [{"role": "user", "content": f"Generate code:\\n\\n{context}"}],
                    "stream": False
                },
                headers={'Authorization': f'Bearer {self.api_key}'} if self.api_key else {}
            )
            result = response.json()["choices"][0]["message"]["content"]
            
            # Insert at cursor position
            row, col = vim.current.window.cursor
            lines = result.split('\\n')
            vim.current.buffer[row-1:row-1] = lines
        except Exception as e:
            vim.command(f'echo "Error: {e}"')
    
    def explain(self):
        """Explain selected code"""
        if vim.eval('mode()') != 'v':
            vim.command('echo "Visual mode required"')
            return
        
        vim.command('normal! y')
        code = vim.eval('@@"')
        
        try:
            response = requests.post(
                f"{self.api_endpoint}/chat",
                json={
                    "messages": [{"role": "user", "content": f"Explain this code:\\n\\n{code}"}],
                    "stream": False
                },
                headers={'Authorization': f'Bearer {self.api_key}'} if self.api_key else {}
            )
            result = response.json()["choices"][0]["message"]["content"]
            vim.command(f'split | resize 20 | put ="{result}"')
        except Exception as e:
            vim.command(f'echo "Error: {e}"')

assistant = OfflineAssistant()
EOF

" Commands
command! -nargs=1 OfflineChat python3 assistant.chat(<q-args>)
command! -nargs=? OfflineGenerate python3 assistant.generate(<q-args>)
command! OfflineExplain python3 assistant.explain()

" Key mappings
if !exists('g:offline_assistant_no_mappings')
    nnoremap <leader>oa :OfflineChat 
    vnoremap <leader>og :OfflineGenerate<CR>
    vnoremap <leader>oe :OfflineExplain<CR>
endif

" Configuration
if !exists('g:offline_assistant_endpoint')
    let g:offline_assistant_endpoint = 'http://localhost:8000'
endif

if !exists('g:offline_assistant_api_key')
    let g:offline_assistant_api_key = ''
endif
'''
    
    def _get_emacs_plugin_source(self) -> str:
        """Get Emacs plugin source"""
        return '''
;;; offline-assistant.el --- AI-powered code assistant  -*- lexical-binding:t -*-

;; Author: Offline Assistant
;; Version: 0.1.0
;; Package-Requires: ((request "0.3.0") (s "1.12.0") (f "0.20.0"))
;; Keywords: tools, ai, assistant

;;; Commentary:
;; This package provides integration with the offline code assistant,
;; allowing you to chat with the AI and generate code directly from Emacs.

;;; Code:

(require 'request)
(require 's)
(require 'f)

(defcustom offline-assistant-api-endpoint "http://localhost:8000"
  "API endpoint for the offline assistant."
  :type 'string
  :group 'offline-assistant)

(defcustom offline-assistant-api-key ""
  "API key for authentication."
  :type 'string
  :group 'offline-assistant)

(defun offline-assistant--make-request (prompt &optional callback)
  "Make a request to the assistant with PROMPT.
If CALLBACK is provided, call it with the response."
  (request
    (concat offline-assistant-api-endpoint "/chat")
    :type "POST"
    :data (json-encode
           `((messages . [((role . "user") (content . ,prompt))])
             (stream . :json-false)))
    :headers (if (not (string-empty-p offline-assistant-api-key))
                `(("Authorization" . ,(concat "Bearer " offline-assistant-api-key)))
              nil)
    :parser 'json-read
    :success (if callback
                (lambda (response)
                  (funcall callback
                           (let ((choice (aref (aref response :data 'choices) 0)))
                             (aref choice 'message 'content))))
              (lambda (response)
                (let ((choice (aref (aref response :data 'choices) 0)))
                  (message "%s" (aref choice 'message 'content)))))
    :error (lambda (response)
             (message "Error: %s" (request-response-status-message response)))))

;;;###autoload
(defun offline-assistant-chat (prompt)
  "Chat with the assistant using PROMPT."
  (interactive "sAsk the assistant: ")
  (offline-assistant--make-request prompt))

;;;###autoload
(defun offline-assistant-generate (&optional context)
  "Generate code based on CONTEXT or selected region."
  (interactive)
  (let ((prompt (if (use-region-p)
                    (buffer-substring-no-properties (region-beginning) (region-end))
                  (buffer-substring-no-properties (point-at-bol) (point-at-eol)))))
    (offline-assistant--make-request
     (concat "Generate code:\\n\\n" prompt)
     (lambda (response)
       (if (use-region-p)
           (progn
             (delete-region (region-beginning) (region-end))
             (insert response))
         (progn
           (end-of-line)
           (insert "\\n" response)))))))

;;;###autoload
(defun offline-assistant-explain ()
  "Explain the selected code."
  (interactive)
  (if (not (use-region-p))
      (message "No region selected")
    (let ((code (buffer-substring-no-properties (region-beginning) (region-end))))
      (offline-assistant--make-request
       (concat "Explain this code:\\n\\n" code)
       (lambda (response)
         (let ((buf (get-buffer-create "*Offline Assistant Explanation*")))
           (with-current-buffer buf
             (erase-buffer)
             (insert response)
             (goto-char (point-min)))
           (display-buffer buf)))))))

;;;###autoload
(defun offline-assistant-refactor ()
  "Refactor the selected code."
  (interactive)
  (if (not (use-region-p))
      (message "No region selected")
    (let ((code (buffer-substring-no-properties (region-beginning) (region-end))))
      (offline-assistant--make-request
       (concat "Refactor this code:\\n\\n" code)
       (lambda (response)
         (delete-region (region-beginning) (region-end))
         (insert response))))))

;; Key bindings
(define-key global-map (kbd "C-c a c") 'offline-assistant-chat)
(define-key global-map (kbd "C-c a g") 'offline-assistant-generate)
(define-key global-map (kbd "C-c a e") 'offline-assistant-explain)
(define-key global-map (kbd "C-c a r") 'offline-assistant-refactor)

(provide 'offline-assistant)
;;; offline-assistant.el ends here
'''
    
    def _get_vscode_install_instructions(self) -> str:
        """Get VS Code extension installation instructions"""
        return '''To install the VS Code extension:

1. Open VS Code
2. Press Ctrl+Shift+P (or Cmd+Shift+P on Mac)
3. Type "Extensions: Install from VSIX..."
4. Navigate to the .vscode directory and select the generated .vsix file
5. Or run: code --install-extension .vscode/offline-code-assistant-0.1.0.vsix

Configuration:
- Set your API endpoint in settings: "offlineAssistant.apiEndpoint"
- Set API key if required: "offlineAssistant.apiKey"
- Enable/disable repository context: "offlineAssistant.contextEnabled"

Commands:
- Ctrl+Shift+A: Chat with Assistant
- Ctrl+Shift+G: Generate Code
- Use Command Palette for more options'''
    
    def _get_lsp_install_instructions(self) -> str:
        """Get LSP installation instructions"""
        return '''To install the Language Server:

1. Install dependencies:
   pip install httpx pygls

2. Start the LSP server:
   python lsp_server.py

3. Configure your editor to use the LSP:

For VS Code:
Add to settings.json:
{
  "lsp.server.commands": {
    "offline-assistant": {
      "command": "python",
      "args": ["lsp_server.py"],
      "filetypes": ["python", "javascript", "typescript"]
    }
  }
}

For Neovim:
Add to init.lua:
require'lspconfig'.offline_assistant.setup{
  cmd = {"python", "lsp_server.py"},
  filetypes = {"python", "javascript", "typescript"},
}

For Emacs:
Add to init.el:
(require 'lsp-mode)
(add-hook 'python-mode-hook (lambda () (lsp)))
(setq lsp-clients-offline-assistant-command '("python" "lsp_server.py"))'''
    
    def _get_vim_install_instructions(self) -> str:
        """Get Vim/Neovim installation instructions"""
        return '''To install the Vim/Neovim plugin:

1. Install dependencies:
   pip install requests pynvim (for Neovim)

2. Add to your .vimrc:
   source /path/to/.vim/plugin/offline_assistant.vim

3. Or using vim-plug:
   Plug '/path/to/offline-code-assistant', { 'rtp': '.vim' }

4. Configure (optional):
   let g:offline_assistant_endpoint = 'http://localhost:8000'
   let g:offline_assistant_api_key = 'your-api-key'

5. Key mappings:
   <leader>oa: Chat with Assistant
   <leader>og: Generate Code (in visual mode)
   <leader>oe: Explain Code (in visual mode)

Commands:
   :OfflineChat "your question"
   :OfflineGenerate
   :OfflineExplain'''
    
    def _get_emacs_install_instructions(self) -> str:
        """Get Emacs installation instructions"""
        return '''To install the Emacs package:

1. Install dependencies:
   M-x package-install RET request RET
   M-x package-install RET s RET
   M-x package-install RET f RET

2. Add to your init.el:
   (add-to-list 'load-path "/path/to/.emacs.d/lisp")
   (require 'offline-assistant)

3. Configure (optional):
   (setq offline-assistant-api-endpoint "http://localhost:8000")
   (setq offline-assistant-api-key "your-api-key")

4. Key bindings:
   C-c a c: Chat with Assistant
   C-c a g: Generate Code
   C-c a e: Explain Code
   C-c a r: Refactor Code

Commands:
   M-x offline-assistant-chat
   M-x offline-assistant-generate
   M-x offline-assistant-explain
   M-x offline-assistant-refactor'''
