"""Unit tests for the AGB tools."""

from unittest.mock import Mock, MagicMock
import pytest

from langchain_agb_integration.tools import WriteFileTool, ExecuteCommandTool, ReadFileTool, RunCodeTool


class TestWriteFileTool:
    """Unit tests for the WriteFileTool."""

    def test_write_file_tool_success(self) -> None:
        """Test successful file write."""
        # Create a mock session
        mock_session = Mock()
        mock_file_system = Mock()
        mock_session.file_system = mock_file_system
        
        # Create a mock result
        mock_result = Mock()
        mock_result.success = True
        mock_result.error_message = None
        mock_file_system.write_file.return_value = mock_result
        
        # Create the tool
        tool = WriteFileTool(session=mock_session)
        
        # Invoke the tool
        result = tool.invoke({"path": "/tmp/test.txt", "content": "Hello World", "mode": "overwrite"})
        
        # Assertions
        assert "File written successfully" in result
        mock_file_system.write_file.assert_called_once_with("/tmp/test.txt", "Hello World", "overwrite")

    def test_write_file_tool_failure(self) -> None:
        """Test failed file write."""
        # Create a mock session
        mock_session = Mock()
        mock_file_system = Mock()
        mock_session.file_system = mock_file_system
        
        # Create a mock result
        mock_result = Mock()
        mock_result.success = False
        mock_result.error_message = "File not found"
        mock_file_system.write_file.return_value = mock_result
        
        # Create the tool
        tool = WriteFileTool(session=mock_session)
        
        # Invoke the tool
        result = tool.invoke({"path": "/tmp/test.txt", "content": "Hello World", "mode": "overwrite"})
        
        # Assertions
        assert "Failed to write file" in result
        assert "File not found" in result
        mock_file_system.write_file.assert_called_once_with("/tmp/test.txt", "Hello World", "overwrite")


class TestReadFileTool:
    """Unit tests for the ReadFileTool."""

    def test_read_file_tool_success(self) -> None:
        """Test successful file read."""
        # Create a mock session
        mock_session = Mock()
        mock_file_system = Mock()
        mock_session.file_system = mock_file_system
        
        # Create a mock result
        mock_result = Mock()
        mock_result.success = True
        mock_result.content = "Hello World\nThis is a test file."
        mock_result.error_message = None
        mock_file_system.read_file.return_value = mock_result
        
        # Create the tool
        tool = ReadFileTool(session=mock_session)
        
        # Invoke the tool
        result = tool.invoke({"path": "/tmp/test.txt"})
        
        # Assertions
        assert "File content:" in result
        assert "Hello World" in result
        assert "This is a test file." in result
        mock_file_system.read_file.assert_called_once_with("/tmp/test.txt")

    def test_read_file_tool_failure(self) -> None:
        """Test failed file read."""
        # Create a mock session
        mock_session = Mock()
        mock_file_system = Mock()
        mock_session.file_system = mock_file_system
        
        # Create a mock result
        mock_result = Mock()
        mock_result.success = False
        mock_result.error_message = "File not found"
        mock_result.content = None
        mock_file_system.read_file.return_value = mock_result
        
        # Create the tool
        tool = ReadFileTool(session=mock_session)
        
        # Invoke the tool
        result = tool.invoke({"path": "/tmp/test.txt"})
        
        # Assertions
        assert "Failed to read file" in result
        assert "File not found" in result
        mock_file_system.read_file.assert_called_once_with("/tmp/test.txt")


class TestRunCodeTool:
    """Unit tests for the RunCodeTool."""

    def test_run_code_tool_success(self) -> None:
        """Test successful code execution."""
        # Create a mock session
        mock_session = Mock()
        mock_code = Mock()
        mock_session.code = mock_code
        
        # Create a mock result
        mock_result = Mock()
        mock_result.success = True
        mock_result.result = "Hello World\nExecution completed."
        mock_result.error_message = None
        mock_code.run_code.return_value = mock_result
        
        # Create the tool
        tool = RunCodeTool(session=mock_session)
        
        # Invoke the tool
        result = tool.invoke({"code": "print('Hello World')", "language": "python", "timeout_s": 300})
        
        # Assertions
        assert "Code execution result:" in result
        assert "Hello World" in result
        assert "Execution completed." in result
        mock_code.run_code.assert_called_once_with("print('Hello World')", "python", 300)

    def test_run_code_tool_failure(self) -> None:
        """Test failed code execution."""
        # Create a mock session
        mock_session = Mock()
        mock_code = Mock()
        mock_session.code = mock_code
        
        # Create a mock result
        mock_result = Mock()
        mock_result.success = False
        mock_result.result = None
        mock_result.error_message = "Syntax error"
        mock_code.run_code.return_value = mock_result
        
        # Create the tool
        tool = RunCodeTool(session=mock_session)
        
        # Invoke the tool
        result = tool.invoke({"code": "invalid code", "language": "python", "timeout_s": 300})
        
        # Assertions
        assert "Code execution failed" in result
        assert "Syntax error" in result
        mock_code.run_code.assert_called_once_with("invalid code", "python", 300)


class TestExecuteCommandTool:
    """Unit tests for the ExecuteCommandTool."""

    def test_execute_command_tool_success(self) -> None:
        """Test successful command execution."""
        # Create a mock session
        mock_session = Mock()
        mock_command = Mock()
        mock_session.command = mock_command
        
        # Create a mock result
        mock_result = Mock()
        mock_result.success = True
        mock_result.output = "Hello World"
        mock_result.error_message = None
        mock_command.execute_command.return_value = mock_result
        
        # Create the tool
        tool = ExecuteCommandTool(session=mock_session)
        
        # Invoke the tool
        result = tool.invoke({"command": "echo 'Hello World'", "timeout_ms": 1000})
        
        # Assertions
        assert "Command output:" in result
        assert "Hello World" in result
        mock_command.execute_command.assert_called_once_with("echo 'Hello World'", 1000)

    def test_execute_command_tool_failure(self) -> None:
        """Test failed command execution."""
        # Create a mock session
        mock_session = Mock()
        mock_command = Mock()
        mock_session.command = mock_command
        
        # Create a mock result
        mock_result = Mock()
        mock_result.success = False
        mock_result.output = None
        mock_result.error_message = "Command not found"
        mock_command.execute_command.return_value = mock_result
        
        # Create the tool
        tool = ExecuteCommandTool(session=mock_session)
        
        # Invoke the tool
        result = tool.invoke({"command": "invalid_command", "timeout_ms": 1000})
        
        # Assertions
        assert "Command failed" in result
        assert "Command not found" in result
        mock_command.execute_command.assert_called_once_with("invalid_command", 1000)