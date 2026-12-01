import re
import unittest
from unittest.mock import patch

from agent.tools import get_setup_guide
from utils.context_hub import push_agents_md


class ContextHubSeedTests(unittest.TestCase):
    def test_seed_routes_persistence_to_available_guide(self):
        with (
            patch("utils.context_hub.requests.get") as get,
            patch("utils.context_hub.requests.post"),
            patch("utils.context_hub.Client") as client,
        ):
            get.return_value.json.return_value = {"tenant_handle": "test"}
            push_agents_md()

        files = client.return_value.push_agent.call_args.kwargs["files"]
        instructions = files["AGENTS.md"].content
        references = re.findall(r'`get_setup_guide\("([^"]+)"\)`', instructions)
        guides = [get_setup_guide.invoke({"topic": topic}) for topic in references]
        self.assertTrue(any(guide.startswith("**Persistence guide:**") for guide in guides))


if __name__ == "__main__":
    unittest.main()
