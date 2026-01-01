#!/usr/bin/env python3
"""
Tests for IDE integration functionality.
"""

import pytest
import tempfile
import os
import json
from pathlib import Path
from ide_integration import IDEIntegrationManager

class TestIDEIntegration:
    
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for testing"""
        with tempfile.TemporaryDirectory() as temp_dir:
            yield Path(temp_dir)
    
    def test_generate_vscode_extension(self, temp_dir):
        """Test VS Code extension generation"""
        manager = IDEIntegrationManager(str(temp_dir))
        
        config = manager.generate_vscode_extension()
        
        assert config.name == "VS Code"
        assert config.type == "vscode"
        assert "offline-code-assistant" in config.config["name"]
        assert "commands" in config.config["contributes"]
        assert len(config.config["contributes"]["commands"]) == 4
        
        # Check files were created
        assert (temp_dir / ".vscode" / "package.json").exists()
        assert (temp_dir / ".vscode" / "src" / "extension.ts").exists()
        assert (temp_dir / ".vscode" / "tsconfig.json").exists()
        
        # Check package.json content
        package_json = json.loads((temp_dir / ".vscode" / "package.json").read_text())
        assert package_json["name"] == "offline-code-assistant"
        assert "offlineAssistant.chat" in [cmd["command"] for cmd in package_json["contributes"]["commands"]]
        
        # Check TypeScript extension
        extension_ts = (temp_dir / ".vscode" / "src" / "extension.ts").read_text()
        assert "activate" in extension_ts
        assert "offlineAssistant.chat" in extension_ts
        
        # Check install instructions
        assert "VS Code" in config.install_instructions
        assert "Ctrl+Shift+A" in config.install_instructions
    
    def test_generate_lsp_config(self, temp_dir):
        """Test Language Server configuration generation"""
        manager = IDEIntegrationManager(str(temp_dir))
        
        config = manager.generate_language_server_config()
        
        assert config.name == "Language Server"
        assert config.type == "lsp"
        assert "capabilities" in config.config
        assert "completionProvider" in config.config["capabilities"]
        
        # Check LSP server file was created
        assert (temp_dir / "lsp_server.py").exists()
        
        # Check LSP server content
        lsp_server = (temp_dir / "lsp_server.py").read_text()
        assert "class OfflineAssistantLSP" in lsp_server
        assert "handle_request" in lsp_server
        assert "completion" in lsp_server
        assert "hover" in lsp_server
        
        # Check install instructions
        assert "Language Server" in config.install_instructions
        assert "pygls" in config.install_instructions
    
    def test_generate_vim_config(self, temp_dir):
        """Test Vim/Neovim configuration generation"""
        manager = IDEIntegrationManager(str(temp_dir))
        
        config = manager.generate_vim_config()
        
        assert config.name == "Vim/Neovim"
        assert config.type == "vim"
        assert "commands" in config.config
        assert "OfflineChat" in config.config["commands"]
        
        # Check Vim plugin file was created
        assert (temp_dir / ".vim" / "plugin" / "offline_assistant.vim").exists()
        
        # Check Vim plugin content
        vim_plugin = (temp_dir / ".vim" / "plugin" / "offline_assistant.vim").read_text()
        assert "OfflineChat" in vim_plugin
        assert "python3" in vim_plugin
        assert "<leader>oa" in vim_plugin
        
        # Check install instructions
        assert "Vim" in config.install_instructions
        assert "vim-plug" in config.install_instructions
    
    def test_generate_emacs_config(self, temp_dir):
        """Test Emacs configuration generation"""
        manager = IDEIntegrationManager(str(temp_dir))
        
        config = manager.generate_emacs_config()
        
        assert config.name == "Emacs"
        assert config.type == "emacs"
        assert "commands" in config.config
        assert "offline-assistant-chat" in config.config["commands"]
        
        # Check Emacs package file was created
        assert (temp_dir / ".emacs.d" / "lisp" / "offline-assistant.el").exists()
        
        # Check Emacs package content
        emacs_plugin = (temp_dir / ".emacs.d" / "lisp" / "offline-assistant.el").read_text()
        assert "offline-assistant-chat" in emacs_plugin
        assert "request" in emacs_plugin
        assert "C-c a c" in emacs_plugin
        
        # Check install instructions
        assert "Emacs" in config.install_instructions
        assert "package-install" in config.install_instructions
    
    def test_vscode_extension_structure(self, temp_dir):
        """Test VS Code extension has proper structure"""
        manager = IDEIntegrationManager(str(temp_dir))
        
        config = manager.generate_vscode_extension()
        
        # Check activation events
        activation_events = config.config["activationEvents"]
        assert "onLanguage:python" in activation_events
        assert "onLanguage:javascript" in activation_events
        assert "onLanguage:typescript" in activation_events
        
        # Check commands
        commands = config.config["contributes"]["commands"]
        command_names = [cmd["command"] for cmd in commands]
        assert "offlineAssistant.chat" in command_names
        assert "offlineAssistant.generateCode" in command_names
        assert "offlineAssistant.explainCode" in command_names
        assert "offlineAssistant.refactorCode" in command_names
        
        # Check keybindings
        keybindings = config.config["contributes"].get("keybindings", [])
        assert any(kb["command"] == "offlineAssistant.chat" for kb in keybindings)
        
        # Check configuration
        configuration = config.config["contributes"]["configuration"]
        assert "properties" in configuration
        assert "offlineAssistant.apiEndpoint" in configuration["properties"]
        assert "offlineAssistant.maxTokens" in configuration["properties"]
    
    def test_lsp_capabilities(self, temp_dir):
        """Test LSP server capabilities"""
        manager = IDEIntegrationManager(str(temp_dir))
        
        config = manager.generate_language_server_config()
        
        capabilities = config.config["capabilities"]
        
        # Check completion provider
        assert "completionProvider" in capabilities
        assert capabilities["completionProvider"]["resolveProvider"] is True
        assert "." in capabilities["completionProvider"]["triggerCharacters"]
        
        # Check other capabilities
        assert "hoverProvider" in capabilities
        assert "definitionProvider" in capabilities
        assert "codeActionProvider" in capabilities
        assert "documentSymbolProvider" in capabilities
    
    def test_vim_key_mappings(self, temp_dir):
        """Test Vim key mappings"""
        manager = IDEIntegrationManager(str(temp_dir))
        
        config = manager.generate_vim_config()
        
        mappings = config.config["mappings"]["normal_mode"]
        assert "<leader>oa" in mappings
        assert "<leader>og" in mappings
        assert "<leader>oe" in mappings
        assert "<leader>or" in mappings
    
    def test_emacs_key_bindings(self, temp_dir):
        """Test Emacs key bindings"""
        manager = IDEIntegrationManager(str(temp_dir))
        
        config = manager.generate_emacs_config()
        
        keybindings = config.config["keybindings"]
        assert "C-c a c" in keybindings
        assert "C-c a g" in keybindings
        assert "C-c a e" in keybindings
        assert "C-c a r" in keybindings
        
        # Check they map to correct commands
        assert keybindings["C-c a c"] == "offline-assistant-chat"
        assert keybindings["C-c a g"] == "offline-assistant-generate"
    
    def test_all_integrations_created(self, temp_dir):
        """Test that all integrations can be created without errors"""
        manager = IDEIntegrationManager(str(temp_dir))
        
        # Generate all integrations
        vscode_config = manager.generate_vscode_extension()
        lsp_config = manager.generate_language_server_config()
        vim_config = manager.generate_vim_config()
        emacs_config = manager.generate_emacs_config()
        
        # All should succeed
        assert vscode_config.name == "VS Code"
        assert lsp_config.name == "Language Server"
        assert vim_config.name == "Vim/Neovim"
        assert emacs_config.name == "Emacs"
        
        # All should have install instructions
        assert vscode_config.install_instructions
        assert lsp_config.install_instructions
        assert vim_config.install_instructions
        assert emacs_config.install_instructions
        
        # Check files were created for each
        assert (temp_dir / ".vscode").exists()
        assert (temp_dir / "lsp_server.py").exists()
        assert (temp_dir / ".vim").exists()
        assert (temp_dir / ".emacs.d").exists()

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
