from typing import Type
import pytest

from langchain_agb_integration.tools import WriteFileTool, ExecuteCommandTool, ReadFileTool, RunCodeTool
from langchain_tests.integration_tests.tools import ToolsIntegrationTests

from agb import AGB
from agb.session_params import CreateSessionParams

class TestWriteFileToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> Type[WriteFileTool]:
        return WriteFileTool

    @property
    def tool_constructor_params(self) -> dict:
        # Create real AGB session for integration testing
        agb = AGB()
        params = CreateSessionParams(image_id="agb-code-space-1")
        result = agb.create(params)
        if not result.success:
            raise Exception(f"Failed to create AGB session: {result.error_message}")
        
        self.session = result.session
        self.agb = agb
        return {"session": self.session}

    def teardown_method(self) -> None:
        """Clean up AGB session after tests."""
        if hasattr(self, 'agb') and hasattr(self, 'session'):
            self.agb.delete(self.session)

    @property
    def tool_invoke_params_example(self) -> dict:
        """
        Returns a dictionary representing the "args" of an example tool call.

        This should NOT be a ToolCall dict - i.e. it should not
        have {"name", "id", "args"} keys.
        """
        return {"path": "/tmp/test.txt", "content": "Hello World", "mode": "overwrite"}


class TestReadFileToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> Type[ReadFileTool]:
        return ReadFileTool

    @property
    def tool_constructor_params(self) -> dict:
        # Create real AGB session for integration testing
        agb = AGB()
        params = CreateSessionParams(image_id="agb-code-space-1")
        result = agb.create(params)
        if not result.success:
            raise Exception(f"Failed to create AGB session: {result.error_message}")
        
        self.session = result.session
        self.agb = agb
        return {"session": self.session}

    def teardown_method(self) -> None:
        """Clean up AGB session after tests."""
        if hasattr(self, 'agb') and hasattr(self, 'session'):
            self.agb.delete(self.session)

    @property
    def tool_invoke_params_example(self) -> dict:
        """
        Returns a dictionary representing the "args" of an example tool call.

        This should NOT be a ToolCall dict - i.e. it should not
        have {"name", "id", "args"} keys.
        """
        return {"path": "/tmp/test.txt"}


class TestRunCodeToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> Type[RunCodeTool]:
        return RunCodeTool

    @property
    def tool_constructor_params(self) -> dict:
        # Create real AGB session for integration testing
        agb = AGB()
        params = CreateSessionParams(image_id="agb-code-space-1")
        result = agb.create(params)
        if not result.success:
            raise Exception(f"Failed to create AGB session: {result.error_message}")
        
        self.session = result.session
        self.agb = agb
        return {"session": self.session}

    def teardown_method(self) -> None:
        """Clean up AGB session after tests."""
        if hasattr(self, 'agb') and hasattr(self, 'session'):
            self.agb.delete(self.session)

    @property
    def tool_invoke_params_example(self) -> dict:
        """
        Returns a dictionary representing the "args" of an example tool call.

        This should NOT be a ToolCall dict - i.e. it should not
        have {"name", "id", "args"} keys.
        """
        return {"code": "print('Hello World')", "language": "python", "timeout_s": 300}


class TestExecuteCommandToolIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> Type[ExecuteCommandTool]:
        return ExecuteCommandTool

    @property
    def tool_constructor_params(self) -> dict:
        # Create real AGB session for integration testing
        agb = AGB()
        params = CreateSessionParams(image_id="agb-code-space-1")
        result = agb.create(params)
        if not result.success:
            raise Exception(f"Failed to create AGB session: {result.error_message}")
        
        self.session = result.session
        self.agb = agb
        return {"session": self.session}

    def teardown_method(self) -> None:
        """Clean up AGB session after tests."""
        if hasattr(self, 'agb') and hasattr(self, 'session'):
            self.agb.delete(self.session)

    @property
    def tool_invoke_params_example(self) -> dict:
        """
        Returns a dictionary representing the "args" of an example tool call.

        This should NOT be a ToolCall dict - i.e. it should not
        have {"name", "id", "args"} keys.
        """
        return {"command": "echo 'Hello AGB!'", "timeout_ms": 1000}