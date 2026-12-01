import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evals.dataset import create_or_update_dataset


class DatasetTests(unittest.TestCase):
    def test_upload_includes_persistence_success_criteria(self):
        with patch("evals.dataset.Client") as client:
            client.return_value.list_datasets.return_value = []
            client.return_value.create_dataset.return_value = SimpleNamespace(id="dataset-id")
            self.assertEqual(create_or_update_dataset(), "dataset-id")

        uploaded = client.return_value.create_examples.call_args.kwargs
        persistence = [
            (question, output)
            for question, output, metadata in zip(
                uploaded["inputs"], uploaded["outputs"], uploaded["metadata"],
            )
            if metadata.get("subcategory") == "persistence"
        ]
        self.assertEqual(len(persistence), 1)
        question, output = persistence[0]
        self.assertIn("Postgres", question["question"])
        self.assertEqual(
            {assertion["key"] for assertion in output["assertions"]},
            {
                "must_configure_postgres_connection",
                "must_initialize_and_attach_checkpointer",
                "must_cover_production_persistence",
            },
        )
        self.assertTrue(all(assertion["comment"] for assertion in output["assertions"]))


if __name__ == "__main__":
    unittest.main()
