import re
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch, sentinel

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from agent.tools import get_setup_guide


class PersistenceGuideTests(unittest.TestCase):
    def setUp(self):
        self.guide = get_setup_guide.invoke({"topic": " Persistence "})
        self.examples = re.findall(r"```python\n(.*?)```", self.guide, re.DOTALL)
        self.assertEqual(len(self.examples), 2)

    def test_preferred_example_checkpoints_graph_state(self):
        builder = StateGraph(MessagesState)
        builder.add_node("respond", lambda state: {"messages": [("ai", "Hi")]})
        builder.add_edge(START, "respond")
        builder.add_edge("respond", END)
        checkpointer = InMemorySaver()
        checkpointer.setup = Mock()
        saver = Mock()
        saver.from_conn_string.return_value.__enter__ = Mock(return_value=checkpointer)
        saver.from_conn_string.return_value.__exit__ = Mock(return_value=False)
        namespace = {"builder": builder, "DB_URI": "postgresql://example/test"}

        with patch.dict("sys.modules", {
            "langgraph.checkpoint.postgres": SimpleNamespace(PostgresSaver=saver),
        }):
            exec(self.examples[0], namespace)

        checkpointer.setup.assert_called_once_with()
        state = namespace["graph"].get_state(namespace["config"])
        self.assertEqual([m.content for m in state.values["messages"]], ["Hello", "Hi"])
        other_thread = {"configurable": {"thread_id": "other"}}
        self.assertEqual(namespace["graph"].get_state(other_thread).values, {})

    def test_manual_example_uses_committed_dictionary_rows(self):
        connection = MagicMock()
        connect = Mock(return_value=connection)
        saver = Mock()
        namespace = {"DB_URI": "postgresql://example/test"}

        with patch.dict("sys.modules", {
            "psycopg": SimpleNamespace(connect=connect),
            "psycopg.rows": SimpleNamespace(dict_row=sentinel.dict_row),
            "langgraph.checkpoint.postgres": SimpleNamespace(PostgresSaver=saver),
        }):
            exec(self.examples[1], namespace)

        connect.assert_called_once_with(
            namespace["DB_URI"], autocommit=True, row_factory=sentinel.dict_row,
        )
        saver.assert_called_once_with(connection.__enter__.return_value)
        saver.return_value.setup.assert_called_once_with()
        connection.__exit__.assert_called_once()

    def test_topic_is_discoverable(self):
        self.assertIn("persistence", get_setup_guide.description)
        self.assertIn("persistence", get_setup_guide.invoke({"topic": "unknown"}))
        self.assertTrue(self.guide.startswith("**Persistence guide:**"))


if __name__ == "__main__":
    unittest.main()
